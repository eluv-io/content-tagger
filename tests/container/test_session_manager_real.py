import os

import pytest

from src.common.content import Content
from src.common.model import ModelConfig, ModelConfigStore, SystemResources
from src.tag_containers.model import RegistryConfig
from src.tag_containers.runtime.factory import RuntimeFactory
from src.tag_containers.runtime.model import MediaItem, SessionSpec
from src.tagging.scheduling.model import SysConfig
from src.tagging.scheduling.scheduler import ContainerScheduler
from src.tagging.scheduling.session_manager import TagSessionManager
from tests.container.test_stdin_runtime import IMAGE, check_skip, create_test_video  # noqa: F401

@pytest.fixture
def manager(temp_dir):
    factory = RuntimeFactory(
        RegistryConfig(
            base_dir=os.path.join(temp_dir, "containers"),
            cache_dir=os.path.join(temp_dir, "cache"),
            env={"VERTICALIZE_URL": "http://unused"},
        ),
        media_root=os.path.join(temp_dir, "media"),
    )
    configs = ModelConfigStore({
        "test_model": ModelConfig(image=IMAGE, description="", type="video", resources=SystemResources({"cpu_juice": 1})),
    })
    scheduler = ContainerScheduler(SysConfig(gpus=[], resources=SystemResources({"cpu_juice": 1})))
    m = TagSessionManager(scheduler, factory, configs, poll_interval=0.1)
    yield m
    m.shutdown()

def test_two_sessions_run_in_turn(manager, temp_dir):
    media_dir = os.path.join(temp_dir, "media", "iq__abc")
    os.makedirs(media_dir)
    videos = [os.path.join(media_dir, f"v{i}.mp4") for i in range(2)]
    for v in videos:
        create_test_video(v)

    sessions = []
    for i, v in enumerate(videos):
        s = manager.create("test_model", "tenant1", SessionSpec(session_id=f"job{i}", q=Content(qid="iq__abc", token="t"), params={}))
        s.add_media([MediaItem(path=v, offset_ms=0, frame_offset=0, abs_pts=None)])
        s.send_eof()
        sessions.append(s)

    for s, v in zip(sessions, videos):
        assert s.wait(timeout=60)
        assert s.status() == "done", s.failure()
        assert [p.source_media for p in s.progress()] == [v]
        assert len(s.new_tags()) > 0
        assert any("GOT AUTH SET: True" in line for line in manager.log_tail(s, 50))
    assert manager.has_room("test_model", "tenant1")
