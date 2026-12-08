import threading
from dataclasses import dataclass

from src.common.logging import logger
from src.common.model import ModelConfigStore
from src.tag_containers.model import ContainerInfo
from src.tag_containers.runtime.abstract import ContainerRuntime
from src.tag_containers.runtime.factory import RuntimeFactory
from src.tag_containers.runtime.model import SessionSpec
from src.tag_containers.session import TagSession
from src.tagging.scheduling.model import SchedulerSummary
from src.tagging.scheduling.scheduler import ContainerScheduler

logger = logger.bind(name="TagSessionManager")

# (model_id, tenant): sessions only share runtimes with the same key
RuntimeKey = tuple[str, str]

@dataclass
class _Runtime:
    key: RuntimeKey
    runtime: ContainerRuntime
    # scheduler job running the runtime
    jobid: str
    # from info(), None until the runtime answers
    max_sessions: int | None
    sessions: list["_Session"]
    # no sessions left, being stopped; never given new sessions
    closing: bool

    def capacity(self) -> int:
        # assume one session until the runtime reports otherwise
        return self.max_sessions or 1

    def live_sessions(self) -> list["_Session"]:
        return [s for s in self.sessions if not s.done]

@dataclass
class _Session:
    spec: SessionSpec
    session: TagSession
    runtime: ContainerRuntime
    attached: bool
    # ended; kept so log_tail still works
    done: bool

class TagSessionManager:
    """
    Creates TagSessions and places them on runtimes, sharing a runtime between sessions with the same (model, tenant)
    up to its max_sessions.

    A session goes on a runtime for its key with a free slot, or else on a new runtime started by the
    ContainerScheduler. A background loop attaches sessions once their runtime is running, fails them if it can't
    start, and stops a runtime as soon as it has no sessions left.
    """

    def __init__(
        self,
        scheduler: ContainerScheduler,
        runtime_factory: RuntimeFactory,
        model_configs: ModelConfigStore,
        poll_interval: float,
    ):
        self.scheduler = scheduler
        self.runtime_factory = runtime_factory
        self.model_configs = model_configs
        self.poll_interval = poll_interval

        self._runtimes: list[_Runtime] = []
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._exit = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def create(self, model_id: str, tenant: str, spec: SessionSpec) -> TagSession:
        """A new session for the model, pending until it's attached to a running runtime."""
        model_config = self.model_configs.snapshot()[model_id]
        key = (model_id, tenant)
        session = TagSession(spec.session_id)
        with self._lock:
            rt = self._runtime_with_room(key)
            if rt is None:
                runtime = self.runtime_factory.create(model_config.image, model_config.resources)
                jobid = self.scheduler.start(runtime, log_context={"model": model_id})
                rt = _Runtime(key=key, runtime=runtime, jobid=jobid, max_sessions=None, sessions=[], closing=False)
                self._runtimes.append(rt)
            s = _Session(spec=spec, session=session, runtime=rt.runtime, attached=False, done=False)
            rt.sessions.append(s)
            self._sessions[spec.session_id] = s
        return session

    def has_room(self, model_id: str, tenant: str) -> bool:
        """
        Whether a session for the model would start now. False while a runtime for the key is starting, since it may
        have room once it reports max_sessions.
        """
        key = (model_id, tenant)
        with self._lock:
            runtimes = [rt for rt in self._runtimes if rt.key == key and not rt.closing]
            if any(rt.max_sessions is None for rt in runtimes):
                # if we don't know max sessions yet, return False so that we don't claim any new jobs for this model until we know
                return False
            if any(len(rt.live_sessions()) < rt.capacity() for rt in runtimes):
                return True
        # else check if we can start a fresh runtime for the model
        return self.scheduler.has_room(self.model_configs.snapshot()[model_id].resources)

    def log_tail(self, session: TagSession, n: int) -> list[str]:
        """Last n log lines of the session's runtime, shared with its other sessions."""
        with self._lock:
            s = self._sessions.get(session.session_id)
        if s is None:
            return []
        return s.runtime.log_tail(n)

    def container_info(self, session: TagSession) -> ContainerInfo:
        """Image info of the session's runtime."""
        with self._lock:
            s = self._sessions[session.session_id]
        return s.runtime.container_info()

    def summary(self) -> SchedulerSummary:
        return self.scheduler.summary()

    def shutdown(self) -> None:
        """Stop the loop and all runtimes. Later calls do nothing."""
        if self._exit.is_set():
            return
        self._exit.set()
        self._thread.join()
        self.scheduler.cleanup()

    def _runtime_with_room(self, key: RuntimeKey) -> _Runtime | None:
        for rt in self._runtimes:
            if rt.key == key and not rt.closing and len(rt.live_sessions()) < rt.capacity():
                return rt
        return None

    def _loop(self) -> None:
        while not self._exit.wait(self.poll_interval):
            with self._lock:
                runtimes = list(self._runtimes)
            for rt in runtimes:
                with logger.contextualize(model=rt.key[0], tenant=rt.key[1]):
                    try:
                        self._update(rt)
                    except Exception as e:
                        logger.opt(exception=e).error("Error updating runtime")

    def _update(self, rt: _Runtime) -> None:
        job = self.scheduler.status(rt.jobid)
        runtime_ended = job is None or job.time_ended is not None
        with self._lock:
            sessions = rt.live_sessions()
        for s in sessions:
            if s.session.status() in ("done", "failed", "stopped"):
                s.done = True
        sessions = [s for s in sessions if not s.done]

        if runtime_ended:
            reason = str(job.error) if job is not None and job.error else "runtime ended"
            for s in sessions:
                if not s.attached:
                    s.session.stop(error=f"runtime failed to start: {reason}")
        elif job is not None and job.status == "Running":
            if rt.max_sessions is None:
                info = rt.runtime.info()
                if info is not None:
                    rt.max_sessions = info.max_sessions
                    logger.info("runtime is running", max_sessions=info.max_sessions)
            for s in sessions:
                if not s.attached:
                    self._attach(s)

        with self._lock:
            # checked under the lock so create() can't add a session to a runtime being closed
            if not rt.live_sessions():
                rt.closing = True
                if runtime_ended:
                    self._runtimes.remove(rt)
        if rt.closing and not runtime_ended:
            logger.info("runtime has no sessions left, stopping it")
            self.scheduler.stop(rt.jobid)

    def _attach(self, s: _Session) -> None:
        try:
            api = s.runtime.create_session(s.spec)
        except Exception as e:
            logger.opt(exception=e).error("Failed to create session on runtime", session=s.spec.session_id)
            s.session.stop(error=f"failed to create session: {e}")
            return
        s.attached = True
        try:
            s.session.attach(api)
        except RuntimeError:
            # the session was stopped while its runtime was starting
            api.delete()
            return
        logger.info("session attached to runtime", session=s.spec.session_id)
