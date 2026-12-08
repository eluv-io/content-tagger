import json
import os
import subprocess
import time
from typing import Iterator

import podman
import pytest

from src.common.content import Content
from src.common.model import SystemResources
from src.tag_containers.runtime.abstract import ContainerRuntime
from src.tag_containers.runtime.model import MediaItem, SessionSpec
from src.tag_containers.runtime.stdin import StdinRuntime
from src.tag_containers.session import TagSession

IMAGE = "localhost/test_model:latest"

@pytest.fixture(autouse=True)
def check_skip():
    with podman.PodmanClient() as client:
        images = sum([image.tags for image in client.images.list() if image.tags], [])
        if IMAGE not in images:
            pytest.skip(f"{IMAGE} not found, build it with tests/test-container/build.sh")
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("ffmpeg not available")

def create_test_video(filepath: str, duration: float = 2.0):
    cmd = ["ffmpeg", "-f", "lavfi", "-i", f"color=c=black:s=320x240:d={duration}",
           "-r", "1", "-pix_fmt", "yuv420p", "-y", filepath]
    subprocess.run(cmd, capture_output=True, check=True)

@pytest.fixture
def media_root(temp_dir):
    root = os.path.join(temp_dir, "media")
    os.makedirs(os.path.join(root, "iq__abc"), exist_ok=True)
    return root

@pytest.fixture
def videos(media_root):
    paths = [os.path.join(media_root, "iq__abc", f"video{i}.mp4") for i in range(3)]
    for p in paths:
        create_test_video(p)
    return paths

@pytest.fixture
def runtime(temp_dir, media_root) -> Iterator[ContainerRuntime]:
    cache_dir = os.path.join(temp_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    rt: ContainerRuntime = StdinRuntime(
        pclient=podman.PodmanClient(),
        image=IMAGE,
        resources=SystemResources(),
        media_root=media_root,
        run_dir=os.path.join(temp_dir, "run"),
        cache_dir=cache_dir,
        env={},
    )
    yield rt
    rt.stop()

def spec(params: dict) -> SessionSpec:
    return SessionSpec(session_id="job1", q=Content(qid="iq__abc", token="auth12345"), params=params)

def item(path: str) -> MediaItem:
    return MediaItem(path=path, offset_ms=0, frame_offset=0, abs_pts=None)

def wait_for(cond, timeout: float = 10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.1)
    raise TimeoutError("condition not met")

def test_session_end_to_end(runtime: ContainerRuntime, videos):
    info = runtime.info()
    assert info is not None and info.max_sessions == 1
    runtime.start(gpuidx=None)
    assert runtime.is_running()

    session = TagSession("job1")
    # buffered before the session is attached
    session.add_media([item(videos[0])])
    session.attach(runtime.create_session(spec({})))

    session.add_media([item(v) for v in videos[1:]])
    session.send_eof()

    wait_for(lambda: session.status() != "running")
    assert session.status() == "done"
    assert [p.source_media for p in session.progress()] == videos
    tags = session.new_tags()
    assert len(tags) > 0
    assert {t.source_media for t in tags} == set(videos)
    assert session.errors() == []

    assert not runtime.is_running()
    assert runtime.exit_code() == 0
    assert any("GOT AUTH SET: True" in line for line in runtime.log_tail(50))

def test_writes_media_sidecar(runtime: ContainerRuntime, videos):
    """Legacy containers read where a file sits in the content from <path>.meta.json"""
    runtime.start(gpuidx=None)
    api = runtime.create_session(spec({}))
    api.add_media([MediaItem(path=videos[0], offset_ms=10000, frame_offset=300, abs_pts=5)])
    with open(videos[0] + ".meta.json") as f:
        assert json.load(f) == {"offset_ms": 10000, "frame_offset": 300, "abs_pts": 5}
    api.delete()


def test_bad_media_reports_error(runtime: ContainerRuntime, media_root, videos):
    runtime.start(gpuidx=None)
    session = TagSession("job1")
    session.attach(runtime.create_session(spec({})))

    bad = os.path.join(media_root, "iq__abc", "bad")
    open(bad, "a").close()
    session.add_media([item(videos[0]), item(bad)])
    session.send_eof()

    wait_for(lambda: session.status() != "running")
    errors = session.errors()
    assert len(errors) == 1 and errors[0].message
    assert [p.source_media for p in session.progress()] == [videos[0]]

def test_stop_session(runtime: ContainerRuntime, videos):
    runtime.start(gpuidx=None)
    session = TagSession("job1")
    session.attach(runtime.create_session(spec({"delay": 1})))
    session.add_media([item(v) for v in videos])

    session.stop()
    assert session.status() == "stopped"
    wait_for(lambda: not runtime.is_running())

def test_media_outside_root_fails_session(runtime: ContainerRuntime, temp_dir):
    runtime.start(gpuidx=None)
    outside = os.path.join(temp_dir, "outside.mp4")
    create_test_video(outside)

    session = TagSession("job1")
    session.attach(runtime.create_session(spec({})))
    session.add_media([item(outside)])
    assert session.status() == "failed"
    assert "not in media root" in (session.failure() or "")

def test_one_session_per_runtime(runtime: ContainerRuntime):
    runtime.start(gpuidx=None)
    runtime.create_session(spec({}))
    with pytest.raises(RuntimeError):
        runtime.create_session(SessionSpec(session_id="job2", q=Content(qid="iq__abc", token="t"), params={}))
