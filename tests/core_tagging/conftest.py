from concurrent.futures import Executor, Future
import os
import threading
import time
from unittest.mock import Mock
import pytest

from src.common.model import ModelConfigStore, SystemResources
from src.api.tagging.request_format import JobSpec, StartJobsRequest
from src.common.content import Content
from src.fetch.model import *
from src.service.dependency_resolver import DependencyResolver
from src.service.model import StatusArgs
from src.tag_containers.model import *
from src.tagging.fabric_tagging.model import TaggerWorkerConfig, TagArgs
from src.tagging.fabric_tagging.source_resolver import SourceResolver
from src.tagging.fabric_tagging.tagger import TaggerWorker
from src.tagging.fabric_tagging.queue.model import CreateQueueItem
from src.tagging.tag_runner import TagRunner, TagRunnerConfig
from src.service.impl.queue_based import QueueService
from src.tagging.scheduling.scheduler import ContainerScheduler
from src.tagging.scheduling.session_manager import TagSessionManager
from src.tag_containers.runtime.model import MediaItem, MessagePage, ModelInfo, SessionSpec, SessionState
from src.tagging.scheduling.model import SysConfig
from src.tags.track_resolver import TrackArgs, TrackResolver, LabelResolverConfig


class InlineExecutor(Executor):
    """Runs submitted work immediately so background releases are deterministic in tests."""
    def submit(self, fn, /, *args, **kwargs):
        f = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except Exception as e:
            f.set_exception(e)
        return f

def enqueue(queue_service: QueueService, q: Content, args: list[TagArgs]) -> list[str]:
    """Submit already resolved args through QueueService.tag, with the arg resolver stubbed to return them and the
    release run inline. Returns the job ids, "" for a job that wasn't started."""
    by_model = {arg.feature: arg for arg in args}
    queue_service.arg_resolver.resolve = Mock(side_effect=lambda req, q: [by_model[job.model] for job in req.jobs]) # type: ignore
    queue_service._executor = InlineExecutor() # type: ignore
    results = queue_service.tag(q, StartJobsRequest(jobs=[JobSpec(model=arg.feature) for arg in args]))
    return [r.job_id for r in results]

@pytest.fixture
def media_dir(temp_dir: str) -> str:
    """Create a media directory for testing"""
    media_path = os.path.join(temp_dir, "media")
    os.makedirs(media_path, exist_ok=True)
    return media_path

@pytest.fixture
def model_configs():
    return {
        "caption": Mock(image="caption", content_aligned=False, type="video", track_outputs=["object_detection"], track_dependencies=[], resources={"gpu": 1, "cpu_juice": 5}, tags=Mock(hidden=False)),
        "asr": Mock(image="asr", content_aligned=False, type="audio", track_outputs=["speech_to_text"], track_dependencies=[], resources={"gpu": 1, "cpu_juice": 5}, tags=Mock(hidden=True)),
        "ocr": Mock(image="ocr", content_aligned=False, type="video", track_outputs=["ocr"], track_dependencies=[], resources={"gpu": 1, "cpu_juice": 5}, tags=Mock(hidden=False)),
    }

@pytest.fixture
def model_config_store(model_configs) -> ModelConfigStore:
    return ModelConfigStore(model_configs)

@pytest.fixture
def track_resolver(model_config_store):
    """Create a simple track resolver for testing"""
    return TrackResolver(
        label_configs=LabelResolverConfig(mapping={
            "object_detection": "Object Detection",
            "speech_to_text": "Speech to Text",
            "pretty": "Pretty Speech"
        }),
        model_configs=model_config_store
    )
    
@pytest.fixture
def tagger_config(media_dir) -> TaggerWorkerConfig:
    return TaggerWorkerConfig(
        media_dir=media_dir,
        upload_retries=2,
        upload_retry_delay=0.1,
    )

class FakeModelSession:
    """
    Fake SessionAPI simulating a model: each file is tagged once the next one arrives, and the rest work_duration after
    finish. Subclass and override tag_messages, end_messages and end_state to change the output.
    """

    def __init__(self, session_id: str, feature: str, work_duration: float, output_vectors: bool):
        self.session_id = session_id
        self.feature = feature
        self.work_duration = work_duration
        self.output_vectors = output_vectors
        self.media: list[MediaItem] = []
        self.finished_at: float | None = None
        self.deleted = False

    # --- SessionAPI ---

    def add_media(self, items: list[MediaItem]) -> None:
        self.media.extend(items)

    def finish(self) -> None:
        if self.finished_at is None:
            self.finished_at = time.time()

    def delete(self) -> None:
        self.deleted = True

    def messages(self, offset: int) -> MessagePage:
        done = self.done_processing()
        tagged = self.media if done else self.media[:-1]
        msgs = []
        for i, item in enumerate(tagged):
            msgs += self.tag_messages(i, item.path)
            msgs.append({"type": "progress", "path": item.path})
            msgs.append({"type": "progress_ratio", "progress": (i + 1) / len(self.media)})
        if done:
            msgs += self.end_messages()
        page = msgs[offset:]
        return MessagePage(messages=page, next_offset=offset + len(page), state=self.end_state() if done else "running")

    # --- test hooks, not part of SessionAPI: override in tests to change the fake model's output ---

    def done_processing(self) -> bool:
        return self.finished_at is not None and time.time() - self.finished_at >= self.work_duration

    def tag_messages(self, i: int, path: str) -> list[dict]:
        if self.output_vectors:
            return [
                {"type": "tag", "path": path, "start_time": 0, "end_time": 5000, "vector": [i, i + 0.1, i + 0.2]},
                {"type": "tag", "path": path, "start_time": 5000, "end_time": 10000, "vector": [i + 0.3, i + 0.4, i + 0.5]},
                # a regular tag too
                {"type": "tag", "path": path, "start_time": 10000, "end_time": 15000, "tag": f"{self.feature}_tag_{i}_3"},
            ]
        return [
            {"type": "tag", "path": path, "start_time": 0, "end_time": 5000, "tag": f"{self.feature}_tag_{i}"},
            {"type": "tag", "path": path, "start_time": 5000, "end_time": 10000, "tag": f"{self.feature}_tag_{i}_2"},
        ]

    def end_messages(self) -> list[dict]:
        return []

    def end_state(self) -> SessionState:
        return "done"


class FakeRuntime:
    def __init__(self, image: str, resources: SystemResources, factory: "FakeRuntimeFactory"):
        self.image = image
        self.resources = resources
        self.factory = factory
        self.started = False
        self.stopped = False
        self.sessions: list[FakeModelSession] = []

    def start(self, gpuidx: int | None) -> None:
        if self.factory.start_error:
            raise self.factory.start_error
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
        return ContainerInfo(image_name=f"fake/{self.image}", annotations={"io.test.fake": "1"})

    def info(self) -> ModelInfo | None:
        return ModelInfo(api_version="1", max_sessions=1, params_schema=None)

    def create_session(self, spec: SessionSpec) -> FakeModelSession:
        session = self.factory.session_cls(spec.session_id, self.image, self.factory.work_duration, self.factory.output_vectors)
        self.sessions.append(session)
        return session


class FakeRuntimeFactory:
    """Set the attributes to change the runtimes and sessions it makes from then on."""

    def __init__(self):
        self.runtimes: list[FakeRuntime] = []
        self.session_cls: type[FakeModelSession] = FakeModelSession
        self.work_duration = 0.5
        self.output_vectors = False
        self.start_error: Exception | None = None

    def create(self, image: str, resources: SystemResources) -> FakeRuntime:
        runtime = FakeRuntime(image, resources, self)
        self.runtimes.append(runtime)
        return runtime

    def sessions(self) -> list[FakeModelSession]:
        return [s for r in self.runtimes for s in r.sessions]

class FakeWorker(FetchSession):
    """Fake DownloadWorker that creates test files"""
    def __init__(self, output_dir: str, timeout: float = 0.1):
        self.output_dir = output_dir
        self.timeout = timeout
        self._metadata = VideoMetadata(
            parts=["hash1", "hash2"],
            part_duration=10.0,
            fps=30.0,
            codec_type="video"
        )
        self._output_meta = MediaMetadata(
            sources=self._metadata.parts,
            fps=self._metadata.fps
        )

    def metadata(self) -> MediaMetadata:
        return self._output_meta

    def download(self) -> DownloadResult:
        """Create fake media files for testing"""
        os.makedirs(self.output_dir, exist_ok=True)
        
        video1 = os.path.join(self.output_dir, "video1.mp4")
        video2 = os.path.join(self.output_dir, "video2.mp4")
        
        # Create empty files
        with open(video1, 'w') as f:
            f.write("fake video content 1")
        with open(video2, 'w') as f:
            f.write("fake video content 2")

        # Simulate work
        time.sleep(self.timeout)

        # Simulate successful download
        sources = []
        for i, filepath in enumerate([video1, video2]):
            source = Source(
                filepath=filepath,
                name=f"hash{i+1}",
                offset=i * 10000,  # 10 second parts
                wall_clock=time.time_ns() // 1_000_000  # current time in ms
            )
            sources.append(source)
        
        return DownloadResult(
            sources=sources,
            failed=[],
            done=True
        )

    @property
    def path(self) -> str:
        return self.output_dir
    
class NoopWorker(FetchSession):
    def metadata(self) -> MediaMetadata:
        return MediaMetadata(sources=[], fps=None)
    
    def download(self) -> DownloadResult:
        return DownloadResult(sources=[], failed=[], done=True)
    
    @property
    def path(self) -> str:
        return ""

@pytest.fixture
def fake_fetcher(media_dir):
    """Create a fake fetcher that returns FakeWorker"""
    class FakeFetcher:
        def __init__(self):
            self.config = Mock(author="tagger", max_downloads=2)

        def get_session(self, q: Content, req: DownloadRequest, exit_event=None):
            """Return a FakeWorker"""
            if req.ignore_sources:
                # assume we are testing replace functionality and just return noop
                return NoopWorker()
            return FakeWorker(output_dir=req.output_dir, timeout=0.1)
    
    return FakeFetcher()


@pytest.fixture
def fake_runtime_factory() -> FakeRuntimeFactory:
    return FakeRuntimeFactory()


@pytest.fixture
def session_manager(fake_runtime_factory, model_config_store):
    scheduler = ContainerScheduler(cfg=SysConfig(gpus=["gpu", "gpu", "disabled"], resources={"cpu_juice": 100}))
    m = TagSessionManager(scheduler, fake_runtime_factory, model_config_store, poll_interval=0.05) # type: ignore[arg-type]
    yield m
    m.shutdown()

@pytest.fixture
def source_resolver(tag_store, track_resolver):
    """Create a SourceResolver using the provided tag store and track resolver."""
    return SourceResolver(tagstore=tag_store, track_resolver=track_resolver)


@pytest.fixture
def fabric_tagger(session_manager, model_config_store, tag_store, vectorstores, fake_fetcher, track_resolver, tagger_config, source_resolver):
    """Create a TaggerWorker instance for testing"""
    tagger = TaggerWorker(
        sessions=session_manager,
        model_configs=model_config_store,
        tagstore=tag_store,
        vectorstores=vectorstores,
        fetcher=fake_fetcher,
        track_resolver=track_resolver,
        cfg=tagger_config,
        source_resolver=source_resolver
    )
    yield tagger
    if not tagger.shutdown_requested():
        tagger.cleanup()

@pytest.fixture
def sample_tag_args(make_tag_args):
    """Create sample TagArgs for testing."""
    return [
        make_tag_args(feature="caption", stream="video"),
        make_tag_args(feature="asr", stream="audio"),
    ]

@pytest.fixture
def fake_qapifactory():
    # for the queue client, all we need is to get the display title and add this to the job info
    return Mock(
        create=Mock(
            return_value=Mock(
                content_object_metadata=Mock(
                    return_value="test-title"
                )
            )
        )
    )

@pytest.fixture
def dependency_resolver(jobstore, track_resolver, model_config_store) -> DependencyResolver:
    return DependencyResolver(job_store=jobstore, track_resolver=track_resolver, model_configs=model_config_store)


@pytest.fixture
def queue_client(jobstore, dependency_resolver, fake_qapifactory) -> QueueService:
    return QueueService(jobstore, dependency_resolver, arg_resolver=Mock(), qfactory=fake_qapifactory)


@pytest.fixture
def tag_runner(fabric_tagger, jobstore, qfactory):
    """A TagRunner wired to the jobstore fixture, polling fast for tests."""
    runner = TagRunner(
        tagger=fabric_tagger,
        jobstore=jobstore,
        cfg=TagRunnerConfig(poll_interval=0.1),
    )
    runner.start()
    yield runner
    if not runner._shutdown.is_set():
        runner.stop()

@pytest.fixture
def make_status_args():
    def _make(
        qid: str | None=None, 
        user: str | None=None,
        tenant: str | None=None,
        title: str | None=None
    ):
        return StatusArgs(
            qid=qid,
            user=user,
            tenant=tenant,
            title=title
        )
    
    return _make