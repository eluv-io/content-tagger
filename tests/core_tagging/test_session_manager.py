import time

import pytest

from src.common.content import Content
from src.common.model import ModelConfig, ModelConfigStore, SystemResources
from src.tag_containers.model import ContainerInfo
from src.tag_containers.runtime.model import MediaItem, MessagePage, ModelInfo, SessionSpec, SessionState
from src.tagging.scheduling.model import SysConfig
from src.tagging.scheduling.scheduler import ContainerScheduler
from src.tagging.scheduling.session_manager import TagSessionManager


class FakeSessionAPI:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.added: list[MediaItem] = []
        self.finished = False
        self.deleted = False
        self.emitted: list[dict] = []
        self.state: SessionState = "running"

    def add_media(self, items: list[MediaItem]) -> None:
        self.added.extend(items)

    def finish(self) -> None:
        self.finished = True

    def messages(self, offset: int) -> MessagePage:
        page = self.emitted[offset:]
        return MessagePage(messages=page, next_offset=offset + len(page), state=self.state)

    def delete(self) -> None:
        self.deleted = True


class FakeRuntime:
    def __init__(self, resources: SystemResources, start_error: Exception | None, create_error: Exception | None, max_sessions: int, info_ready: bool):
        self.resources = resources
        self.start_error = start_error
        self.create_error = create_error
        self.max_sessions = max_sessions
        self.info_ready = info_ready
        self.started = False
        self.stopped = False
        self.apis: list[FakeSessionAPI] = []

    @property
    def api(self) -> FakeSessionAPI | None:
        return self.apis[0] if self.apis else None

    def start(self, gpuidx: int | None) -> None:
        if self.start_error:
            raise self.start_error
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def is_running(self) -> bool:
        return self.started and not self.stopped

    def exit_code(self) -> int | None:
        return 0 if self.stopped else None

    def required_resources(self) -> SystemResources:
        return self.resources

    def log_tail(self, n: int) -> list[str]:
        return ["fake log line"]

    def container_info(self) -> ContainerInfo:
        return ContainerInfo(image_name="img", annotations={})

    def info(self) -> ModelInfo | None:
        if not (self.started and self.info_ready):
            return None
        return ModelInfo(api_version="1", max_sessions=self.max_sessions, params_schema=None)

    def create_session(self, spec: SessionSpec) -> FakeSessionAPI:
        if self.create_error:
            raise self.create_error
        api = FakeSessionAPI(spec.session_id)
        self.apis.append(api)
        return api


class FakeRuntimeFactory:
    def __init__(self):
        self.runtimes: list[FakeRuntime] = []
        self.start_error: Exception | None = None
        self.create_error: Exception | None = None
        self.max_sessions = 1
        self.info_ready = True

    def create(self, image: str, resources: SystemResources) -> FakeRuntime:
        rt = FakeRuntime(resources, self.start_error, self.create_error, self.max_sessions, self.info_ready)
        self.runtimes.append(rt)
        return rt


@pytest.fixture
def factory():
    return FakeRuntimeFactory()


@pytest.fixture
def manager(factory):
    scheduler = ContainerScheduler(SysConfig(gpus=["A6000"], resources=SystemResources()))
    configs = ModelConfigStore({
        "caption": ModelConfig(image="img", description="", type="video", resources=SystemResources({"A6000": 1})),
    })
    m = TagSessionManager(scheduler, factory, configs, poll_interval=0.05)  # type: ignore[arg-type]
    yield m
    m.shutdown()


def spec(session_id: str) -> SessionSpec:
    return SessionSpec(session_id=session_id, q=Content(qid="iq__abc", token="t"), params={})


def item(path: str) -> MediaItem:
    return MediaItem(path=path, offset_ms=0, frame_offset=None, abs_pts=None)


def wait_for(cond, timeout: float = 5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.02)
    raise TimeoutError("condition not met")


def test_session_attaches_and_runtime_is_freed_when_done(manager, factory):
    session = manager.create("caption", "tenant1", spec("job1"))
    session.add_media([item("/m/a.mp4")])
    session.send_eof()

    wait_for(lambda: session.status() == "running")
    api = factory.runtimes[0].api
    assert api is not None
    assert api.added == [item("/m/a.mp4")]
    assert api.finished
    assert not manager.has_room("caption", "tenant1")

    api.emitted.append({"type": "progress", "path": "/m/a.mp4"})
    api.state = "done"
    assert session.wait(timeout=5)
    assert session.status() == "done"
    assert len(session.progress()) == 1
    wait_for(lambda: factory.runtimes[0].stopped)
    wait_for(lambda: manager.has_room("caption", "tenant1"))
    assert manager.log_tail(session, 10) == ["fake log line"]


def test_second_session_waits_for_resources(manager, factory):
    first = manager.create("caption", "tenant1", spec("job1"))
    wait_for(lambda: first.status() == "running")
    second = manager.create("caption", "tenant1", spec("job2"))
    time.sleep(0.2)
    assert second.status() == "pending"

    first.stop()
    wait_for(lambda: second.status() == "running")
    assert factory.runtimes[0].stopped


def test_runtime_start_failure_fails_session(manager, factory):
    factory.start_error = RuntimeError("no gpu driver")
    session = manager.create("caption", "tenant1", spec("job1"))
    assert session.wait(timeout=5)
    assert session.status() == "failed"
    assert "no gpu driver" in (session.failure() or "")


def test_create_session_failure_fails_session_and_frees_runtime(manager, factory):
    factory.create_error = RuntimeError("bad params")
    session = manager.create("caption", "tenant1", spec("job1"))
    assert session.wait(timeout=5)
    assert session.failure() == "failed to create session: bad params"
    wait_for(lambda: factory.runtimes[0].stopped)
    wait_for(lambda: manager.has_room("caption", "tenant1"))


def test_stop_before_attach_never_creates_session(manager, factory):
    first = manager.create("caption", "tenant1", spec("job1"))
    wait_for(lambda: first.status() == "running")
    queued = manager.create("caption", "tenant1", spec("job2"))
    queued.stop()

    first.stop()
    # the scheduler may start the runtime before the manager notices, but it's stopped without a session
    wait_for(lambda: factory.runtimes[1].stopped or not factory.runtimes[1].started)
    time.sleep(0.3)
    assert queued.status() == "stopped"
    assert factory.runtimes[1].api is None
    wait_for(lambda: manager.has_room("caption", "tenant1"))


def test_stop_after_attach_deletes_session_and_stops_runtime(manager, factory):
    session = manager.create("caption", "tenant1", spec("job1"))
    wait_for(lambda: session.status() == "running")
    session.stop()
    assert factory.runtimes[0].api is not None and factory.runtimes[0].api.deleted
    wait_for(lambda: factory.runtimes[0].stopped)


def test_unknown_model(manager):
    with pytest.raises(KeyError):
        manager.create("nope", "tenant1", spec("job1"))


def test_sessions_share_runtime_up_to_max_sessions(manager, factory):
    factory.max_sessions = 2
    a = manager.create("caption", "tenant1", spec("a"))
    wait_for(lambda: a.status() == "running")
    wait_for(lambda: manager.has_room("caption", "tenant1"))

    b = manager.create("caption", "tenant1", spec("b"))
    wait_for(lambda: b.status() == "running")
    assert len(factory.runtimes) == 1
    assert [api.session_id for api in factory.runtimes[0].apis] == ["a", "b"]
    # runtime full and the only gpu is taken
    assert not manager.has_room("caption", "tenant1")

    a.stop()
    time.sleep(0.2)
    assert not factory.runtimes[0].stopped
    wait_for(lambda: manager.has_room("caption", "tenant1"))

    b.stop()
    wait_for(lambda: factory.runtimes[0].stopped)


def test_no_room_while_runtime_starting(manager, factory):
    factory.max_sessions = 4
    factory.info_ready = False
    a = manager.create("caption", "tenant1", spec("a"))
    wait_for(lambda: a.status() == "running")
    time.sleep(0.2)
    assert not manager.has_room("caption", "tenant1")

    factory.runtimes[0].info_ready = True
    wait_for(lambda: manager.has_room("caption", "tenant1"))


def test_second_session_before_info_gets_its_own_runtime(manager, factory):
    factory.max_sessions = 4
    factory.info_ready = False
    manager.create("caption", "tenant1", spec("a"))
    manager.create("caption", "tenant1", spec("b"))
    assert len(factory.runtimes) == 2


def test_tenants_dont_share_runtimes(manager, factory):
    factory.max_sessions = 2
    a = manager.create("caption", "tenant1", spec("a"))
    wait_for(lambda: a.status() == "running")
    wait_for(lambda: manager.has_room("caption", "tenant1"))
    # other tenant needs its own runtime, and the only gpu is taken
    assert not manager.has_room("caption", "tenant2")
    manager.create("caption", "tenant2", spec("b"))
    assert len(factory.runtimes) == 2
