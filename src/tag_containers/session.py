import threading
from typing import Callable, Literal, TypeVar

from src.common.logging import logger
from src.tag_containers.model import Error, ModelTag, Progress
from src.tag_containers.runtime.abstract import SessionAPI
from src.tag_containers.runtime.model import MediaItem

logger = logger.bind(name="TagSession")

T = TypeVar("T")

# pending: not yet attached to a runtime
SessionStatus = Literal["pending", "running", "done", "failed", "stopped"]

class TagSession:
    """
    Represents the interface between the tagger worker and a single job running on a container: adding new media to the job and getting
    back tags and other messages. 
    """

    def __init__(self, session_id: str):
        self.session_id = session_id

        self._api: SessionAPI | None = None
        self._media_buffer: list[MediaItem] = []
        self._eof = False
        self._status: SessionStatus = "pending"
        self._failure: str | None = None
        self._ended = threading.Event()

        self._offset = 0
        self._tags: list[ModelTag] = []
        self._tags_read_cursor = 0
        self._progress: list[Progress] = []
        self._errors: list[Error] = []
        self._progress_ratio: float | None = None

        self._lock = threading.Lock()

    def add_media(self, items: list[MediaItem]) -> None:
        with self._lock:
            if self._eof:
                raise RuntimeError(f"Media added to session {self.session_id} after eof")
            if not items or self._is_terminal():
                return
            if self._api is None:
                self._media_buffer.extend(items)
            else:
                self._call(self._api.add_media, items)

    def send_eof(self) -> None:
        with self._lock:
            if self._eof:
                return
            self._eof = True
            if self._api is not None:
                self._call(self._api.finish)

    def stop(self, error: str | None = None) -> None:
        """
        Cancel the session. Messages read so far stay readable.

        With an error the session ends failed instead of stopped, e.g. when its runtime failed to start.
        """
        with self._lock:
            self._stop(error)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the session ends. Returns False on timeout."""
        return self._ended.wait(timeout)

    def new_tags(self) -> list[ModelTag]:
        """Tags since the last call."""
        with self._lock:
            self._refresh()
            start = self._tags_read_cursor
            self._tags_read_cursor = len(self._tags)
            return self._tags[start:]

    def progress(self) -> list[Progress]:
        with self._lock:
            self._refresh()
            return list(self._progress)

    def errors(self) -> list[Error]:
        with self._lock:
            self._refresh()
            return list(self._errors)

    def progress_ratio(self) -> float | None:
        with self._lock:
            self._refresh()
            return self._progress_ratio

    def status(self) -> SessionStatus:
        with self._lock:
            self._refresh()
            return self._status

    def failure(self) -> str | None:
        """Why the session failed, if it did."""
        with self._lock:
            return self._failure

    def attach(self, api: SessionAPI) -> None:
        """Called by the TagSessionManager once the session is created on a runtime. Sends buffered media."""
        with self._lock:
            if self._status != "pending":
                raise RuntimeError(f"Session {self.session_id} attached while {self._status}")
            self._api = api
            self._status = "running"
            buffered, self._media_buffer = self._media_buffer, []
            if buffered:
                self._call(api.add_media, buffered)
            if self._eof:
                self._call(api.finish)

    # --- internal ---

    def _is_terminal(self) -> bool:
        return self._status in ("done", "failed", "stopped")

    def _stop(self, error: str | None) -> None:
        """stop() with the lock held."""
        if self._is_terminal():
            return
        if error is None:
            self._end("stopped")
        else:
            self._end("failed", error)

    def _end(self, status: SessionStatus, failure: str | None = None) -> None:
        """End the session, deleting it on the runtime to free its slot."""
        self._delete_on_runtime()
        self._status = status
        if failure is not None:
            self._failure = failure
        self._api = None
        self._ended.set()

    def _call(self, fn: Callable[..., T], *args) -> T | None:
        """Call the runtime, failing the session if it errors."""
        try:
            return fn(*args)
        except Exception as e:
            logger.opt(exception=e).error("Session call to runtime failed", session=self.session_id)
            self._stop(f"runtime error: {e}")
            return None

    def _delete_on_runtime(self) -> None:
        """Best effort: free the session's slot on the runtime."""
        if self._api is None:
            return
        try:
            self._api.delete()
        except Exception as e:
            logger.opt(exception=e).warning("Failed to delete session on runtime", session=self.session_id)

    def _refresh(self) -> None:
        """Read new messages from the runtime into the cache."""
        if self._api is None or self._status != "running":
            return
        while True:
            page = self._call(self._api.messages, self._offset)
            if page is None:
                return
            for msg in page.messages:
                try:
                    self._parse(msg)
                except Exception as e:
                    logger.opt(exception=e).error("Invalid message from runtime", session=self.session_id, msg=msg)
                    self._stop(f"invalid message from runtime: {e!r}")
                    return
            self._offset = page.next_offset
            if page.state == "running":
                return
            # a terminal state with no messages is the end of the stream
            if not page.messages:
                self._end(page.state)
                return

    def _parse(self, msg: dict) -> None:
        msg_type = msg["type"]
        if msg_type == "tag":
            vector = msg.get("vector")
            self._tags.append(ModelTag(
                start_time=msg["start_time"],
                end_time=msg["end_time"],
                data=vector if vector is not None else msg["tag"],
                source_media=msg["path"],
                model_track=msg.get("track") or "",
                frame_info=msg.get("frame_info"),
                additional_info=msg.get("additional_info"),
            ))
        elif msg_type == "progress":
            self._progress.append(Progress(source_media=msg["path"]))
        elif msg_type == "progress_ratio":
            self._progress_ratio = msg["progress"]
        elif msg_type == "error":
            self._errors.append(Error(message=msg.get("message", ""), source_media=msg.get("path")))
        elif msg_type == "failed":
            self._failure = msg.get("message", "")
        else:
            logger.warning("Ignoring unknown message type", session=self.session_id, msg=msg)
