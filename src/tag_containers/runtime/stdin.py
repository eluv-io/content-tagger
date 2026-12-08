import json
import os
import socket
import threading
import time
from collections import deque
from copy import copy
from urllib.parse import unquote

from podman import PodmanClient

from src.common.logging import logger
from src.common.model import SystemResources
from src.tag_containers.model import ContainerInfo
from src.tag_containers.runtime.abstract import SessionAPI
from src.tag_containers.runtime.model import MediaItem, MessagePage, ModelInfo, SessionSpec, SessionState

logger = logger.bind(name="StdinRuntime")

CONTAINER_MEDIA_ROOT = "/elv/media"

class StdinRuntime:
    """
    ContainerRuntime for legacy containers, which take media paths on stdin and write JSONL to an output file.
    """

    def __init__(
        self,
        pclient: PodmanClient,
        image: str,
        resources: SystemResources,
        # host directory containing all media sent to sessions, mounted read-only
        media_root: str,
        # host directory for the output file and logs
        run_dir: str,
        # model cache (e.g. weights), mounted at /root/.cache
        cache_dir: str,
        env: dict[str, str],
    ):
        self.pclient = pclient
        self.image = image
        self.resources = resources
        self.media_root = os.path.abspath(media_root)
        self.output_path = os.path.join(run_dir, "output.jsonl")
        self.logs_path = os.path.join(run_dir, "log.out")
        self.cache_dir = cache_dir
        self.env = env

        self._lock = threading.Lock()
        self._started = False
        self._stopped = False
        self._gpuidx: int | None = None
        self._container = None
        self._stdin: socket.socket | None = None
        self._session_id: str | None = None

        # output read state: message index and byte position of the next unread line
        self._next_offset = 0
        self._file_pos = 0
        self._failed_emitted = False
        # legacy containers exit non-zero without a reason, so the failure reports the model's last error
        self._last_error: str | None = None

    # --- lifecycle ---

    def start(self, gpuidx: int | None) -> None:
        """Reserves the gpu. The container process starts with the session."""
        with self._lock:
            if self._started:
                raise RuntimeError(f"Runtime for {self.image} already started")
            self._started = True
            self._gpuidx = gpuidx

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._stop_container()

    def is_running(self) -> bool:
        with self._lock:
            if not self._started or self._stopped:
                return False
            if self._container is None:
                return True
            return self._container_status() == "running"

    def exit_code(self) -> int | None:
        with self._lock:
            return self._exit_code()

    def required_resources(self) -> SystemResources:
        return copy(self.resources)

    def log_tail(self, n: int) -> list[str]:
        if not os.path.exists(self.logs_path):
            return []
        with open(self.logs_path, errors="replace") as f:
            return [line.rstrip("\n") for line in deque(f, maxlen=n)]

    def container_info(self) -> ContainerInfo:
        image = self.pclient.images.get(self.image)
        return ContainerInfo(image_name=self.image, annotations=image.attrs.get("Annotations", {}))

    # --- sessions ---

    def info(self) -> ModelInfo:
        return ModelInfo(api_version="0", max_sessions=1, params_schema=None)

    def create_session(self, spec: SessionSpec) -> SessionAPI:
        with self._lock:
            if not self._started or self._stopped:
                raise RuntimeError(f"Runtime for {self.image} is not running")
            if self._session_id is not None:
                raise RuntimeError(f"Runtime for {self.image} already served session {self._session_id}")
            self._session_id = spec.session_id
            try:
                self._start_container(spec)
            except Exception:
                self._stop_container()
                raise
            return StdinSessionAPI(spec.session_id, self)

    # --- session calls, made through StdinSessionAPI ---

    def _add_media(self, session_id: str, items: list[MediaItem]) -> None:
        with self._lock:
            self._check_session(session_id)
            if self._stdin is None:
                raise RuntimeError(f"Session {session_id} is finished")
            for item in items:
                self._write_sidecar(item)
            paths = [self._to_container_path(item.path) for item in items]
            logger.info(f"Sending {len(paths)} media files to container: {paths[:2]}...")
            self._stdin.sendall(("\n".join(paths) + "\n").encode())

    def _finish(self, session_id: str) -> None:
        with self._lock:
            self._check_session(session_id)
            self._close_stdin()

    def _delete(self, session_id: str) -> None:
        with self._lock:
            if session_id != self._session_id:
                return
            self._stop_container()

    def _messages(self, session_id: str, offset: int) -> MessagePage:
        with self._lock:
            self._check_session(session_id)
            if offset < self._next_offset:
                raise ValueError(f"offset {offset} is below already read offset {self._next_offset}")

            # check the exit code before reading, so all output is on disk if it has exited
            exit_code = self._exit_code()

            messages = self._read_output()
            for msg in messages:
                if msg["type"] == "error":
                    self._last_error = msg.get("message")
            if exit_code is not None and exit_code != 0 and not self._failed_emitted:
                reason = f"container exited with code {exit_code}"
                if self._last_error:
                    reason += f": {self._last_error}"
                messages.append({"type": "failed", "message": reason})
                self._failed_emitted = True

            start = self._next_offset
            self._next_offset += len(messages)
            # only needed if the caller skips an offset which they won't
            messages = messages[offset - start:]

            state: SessionState = "running"
            if exit_code is not None:
                state = "done" if exit_code == 0 else "failed"
            return MessagePage(messages=messages, next_offset=self._next_offset, state=state)

    # --- internal ---

    def _check_session(self, session_id: str) -> None:
        if session_id != self._session_id:
            raise KeyError(f"Unknown session {session_id} on runtime for {self.image}")

    def _start_container(self, spec: SessionSpec) -> None:
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        params = dict(spec.params)
        index_qid = params.pop("index_qid", None)

        env = {
            **self.env,
            "ELV_TOKEN": spec.q.token,
            "ELV_CONTENT": spec.q.qid,
        }
        if index_qid:
            env["ELV_INDEX_QID"] = index_qid

        kwargs = {
            "image": self.image,
            "command": [
                "--output-path", f"/elv/output/{os.path.basename(self.output_path)}",
                "--params", json.dumps(params),
            ],
            "mounts": [
                {"source": os.path.dirname(self.output_path), "target": "/elv/output", "type": "bind"},
                {"source": self.cache_dir, "target": "/root/.cache", "type": "bind", "read_only": False},
                {"source": self.media_root, "target": CONTAINER_MEDIA_ROOT, "type": "bind", "read_only": True},
            ],
            "remove": True,
            "network_mode": "host",
            "pids_limit": -1,
            "ulimits": [{"Name": "nproc", "Soft": 65535, "Hard": 65535}],
            "stdin_open": True,
            "tty": False,
            "environment": env,
            "log_config": {"Type": "k8s-file", "Config": {"path": self.logs_path}},
        }
        if self._gpuidx is not None:
            kwargs["devices"] = [f"nvidia.com/gpu={self._gpuidx}"]

        logger.info("starting container", image=self.image)
        container = self.pclient.containers.create(**kwargs)
        container.start()
        self._container = container

        deadline = time.time() + 10
        while self._container_status() != "running":
            if time.time() > deadline:
                raise RuntimeError(f"Container did not start in time: {self.image}")
            time.sleep(0.1)

        self._stdin = _open_container_stdin(container)

    def _stop_container(self) -> None:
        self._close_stdin()
        if self._container is None:
            return
        try:
            if self._container_status() == "running":
                self._container.stop(timeout=5)
            if self._container_status() == "running":
                logger.warning("Container did not stop in time, killing it")
                self._container.kill()
        except Exception as e:
            logger.opt(exception=e).warning("Error stopping container")

    def _close_stdin(self) -> None:
        if self._stdin is None:
            return
        try:
            self._stdin.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        finally:
            self._stdin.close()
            self._stdin = None

    def _container_status(self) -> str:
        assert self._container is not None
        self._container.reload()
        return self._container.status

    def _exit_code(self) -> int | None:
        if self._container is None:
            return None
        if self._container_status() != "exited":
            return None
        return self._container.attrs["State"]["ExitCode"]

    def _read_output(self) -> list[dict]:
        """Complete lines appended to the output file since the last read, as protocol messages."""
        if not os.path.exists(self.output_path):
            return []
        messages = []
        with open(self.output_path, "rb") as f:
            f.seek(self._file_pos)
            for line in f:
                # a line without a newline is still being written
                if not line.endswith(b"\n"):
                    break
                self._file_pos += len(line)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed output line", line=line[:200])
                    continue
                messages.append(self._to_protocol_message(msg))
        return messages

    def _to_protocol_message(self, msg: dict) -> dict:
        """Legacy {"type", "data": {..., "source_media"}} to a protocol message with a host "path"."""
        out = {k: v for k, v in msg["data"].items() if k != "source_media"}
        out["type"] = msg["type"]
        source_media = msg["data"].get("source_media")
        if source_media:
            out["path"] = self._to_host_path(source_media)
        return out

    def _write_sidecar(self, item: MediaItem) -> None:
        """Legacy containers read where a file sits in the content from <path>.meta.json."""
        path = item.path + ".meta.json"
        tmp = path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump({"offset_ms": item.offset_ms, "frame_offset": item.frame_offset, "abs_pts": item.abs_pts}, f)
            os.replace(tmp, path)
        except OSError as e:
            logger.opt(exception=e).warning("failed to write media sidecar", path=path)

    def _to_container_path(self, host_path: str) -> str:
        if not os.path.isabs(host_path):
            raise ValueError(f"{host_path} must be an absolute path")
        rel = os.path.relpath(host_path, self.media_root)
        if rel.startswith(".."):
            raise ValueError(f"{host_path} is not in media root {self.media_root}")
        if not os.path.isfile(host_path):
            raise FileNotFoundError(f"{host_path} is not a file")
        return os.path.join(CONTAINER_MEDIA_ROOT, rel)

    def _to_host_path(self, container_path: str) -> str:
        rel = os.path.relpath(container_path, CONTAINER_MEDIA_ROOT)
        if rel.startswith(".."):
            raise ValueError(f"{container_path} is not in {CONTAINER_MEDIA_ROOT}")
        return os.path.join(self.media_root, rel)


class StdinSessionAPI:
    """SessionAPI for a StdinRuntime's single session."""

    def __init__(self, session_id: str, runtime: StdinRuntime):
        self.session_id = session_id
        self._runtime = runtime

    def add_media(self, items: list[MediaItem]) -> None:
        self._runtime._add_media(self.session_id, items)

    def finish(self) -> None:
        self._runtime._finish(self.session_id)

    def messages(self, offset: int) -> MessagePage:
        return self._runtime._messages(self.session_id, offset)

    def delete(self) -> None:
        self._runtime._delete(self.session_id)


def _open_container_stdin(container) -> socket.socket:
    # assumes podman is on the same machine via unix socket
    consocket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    consocket.connect(unquote(container.client.base_url.netloc))

    # once podman accepts the attach POST, the socket becomes a raw stream to the container's stdin
    msg = f"POST /v5.4.0/libpod/containers/{container.id}/attach?stdin=1&stdout=0&stderr=0 HTTP/1.0\r\n\r\n".encode()
    consocket.sendall(msg)

    response = consocket.recv(4096)
    logger.debug(f"socket response: {response}")
    if response[0:15] not in (b"HTTP/1.1 200 OK", b"HTTP/1.0 200 OK"):
        raise Exception(f"Did not successfully open stdin for container: {response}")
    return consocket
