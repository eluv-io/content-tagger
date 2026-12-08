import pytest

from src.tag_containers.model import Error, ModelTag, Progress
from src.tag_containers.runtime.model import MediaItem, MessagePage, SessionState
from src.tag_containers.session import TagSession


class FakeSessionAPI:
    def __init__(self, session_id: str, page_size: int):
        self.session_id = session_id
        self.page_size = page_size
        self.added: list[MediaItem] = []
        self.finished = False
        self.emitted: list[dict] = []
        self.state: SessionState = "running"
        self.reads: list[int] = []
        self.deleted = False

    def add_media(self, items: list[MediaItem]) -> None:
        self.added.extend(items)

    def finish(self) -> None:
        self.finished = True

    def messages(self, offset: int) -> MessagePage:
        self.reads.append(offset)
        page = self.emitted[offset:offset + self.page_size]
        return MessagePage(messages=page, next_offset=offset + len(page), state=self.state)

    def delete(self) -> None:
        self.deleted = True


def item(path: str) -> MediaItem:
    return MediaItem(path=path, offset_ms=0, frame_offset=None, abs_pts=None)


def tag_msg(path: str, tag: str) -> dict:
    return {"type": "tag", "path": path, "start_time": 0, "end_time": 100, "tag": tag}


def test_buffers_media_and_eof_until_attached():
    s = TagSession("job1")
    s.add_media([item("/m/a.mp4")])
    s.send_eof()
    assert s.status() == "pending"
    assert s.new_tags() == []

    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)
    assert api.added == [item("/m/a.mp4")]
    assert api.finished
    assert s.status() == "running"


def test_forwards_media_once_attached():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)
    s.add_media([item("/m/a.mp4")])
    assert api.added == [item("/m/a.mp4")]
    assert not api.finished
    s.send_eof()
    assert api.finished


def test_add_media_after_eof_raises():
    s = TagSession("job1")
    s.send_eof()
    with pytest.raises(RuntimeError):
        s.add_media([item("/m/a.mp4")])


def test_parses_messages_and_reads_from_next_offset():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)

    api.emitted += [
        tag_msg("/m/a.mp4", "cat"),
        {"type": "tag", "path": "/m/a.mp4", "start_time": 5, "end_time": 6, "vector": [0.1, 0.2], "track": "emb"},
        {"type": "progress", "path": "/m/a.mp4"},
        {"type": "progress_ratio", "progress": 0.5},
        {"type": "error", "message": "bad frame", "path": "/m/a.mp4"},
        {"type": "error", "message": "session level"},
    ]
    tags = s.new_tags()
    assert tags == [
        ModelTag(start_time=0, end_time=100, data="cat", source_media="/m/a.mp4", model_track=""),
        ModelTag(start_time=5, end_time=6, data=[0.1, 0.2], source_media="/m/a.mp4", model_track="emb"),
    ]
    assert s.progress() == [Progress(source_media="/m/a.mp4")]
    assert s.progress_ratio() == 0.5
    assert s.errors() == [Error(message="bad frame", source_media="/m/a.mp4"), Error(message="session level")]
    assert s.new_tags() == []

    api.emitted.append(tag_msg("/m/b.mp4", "dog"))
    assert [t.data for t in s.new_tags()] == ["dog"]
    assert api.reads[-1] == 6


def test_drains_all_pages_when_terminal():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=2)
    s.attach(api)
    api.emitted += [tag_msg("/m/a.mp4", str(i)) for i in range(5)]
    api.state = "done"

    assert len(s.new_tags()) == 5
    assert s.status() == "done"
    assert api.deleted
    reads = len(api.reads)
    s.progress()
    assert len(api.reads) == reads


def test_failed_message_sets_failure():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)
    api.emitted.append({"type": "failed", "message": "CUDA out of memory"})
    api.state = "failed"

    assert s.status() == "failed"
    assert s.failure() == "CUDA out of memory"


def test_stop_deletes_on_runtime_and_keeps_cache():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)
    api.emitted.append({"type": "progress", "path": "/m/a.mp4"})
    assert len(s.progress()) == 1

    s.stop()
    assert api.deleted
    api.emitted.append({"type": "progress", "path": "/m/b.mp4"})
    assert s.status() == "stopped"
    assert s.progress() == [Progress(source_media="/m/a.mp4")]
    s.add_media([item("/m/c.mp4")])
    assert api.added == []


def test_stop_before_attach():
    s = TagSession("job1")
    s.stop()
    assert s.status() == "stopped"
    with pytest.raises(RuntimeError):
        s.attach(FakeSessionAPI("job1", page_size=10))


def test_runtime_error_fails_session():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)

    def broken(offset: int) -> MessagePage:
        raise ConnectionError("runtime gone")
    api.messages = broken

    assert s.new_tags() == []
    assert s.status() == "failed"
    assert s.failure() == "runtime error: runtime gone"
    assert api.deleted
    s.stop()
    assert s.status() == "failed"


def test_stop_with_error_fails_session():
    s = TagSession("job1")
    s.add_media([item("/m/a.mp4")])
    s.stop(error="runtime failed to start")
    assert s.status() == "failed"
    assert s.failure() == "runtime failed to start"
    s.add_media([item("/m/b.mp4")])
    with pytest.raises(RuntimeError):
        s.attach(FakeSessionAPI("job1", page_size=10))


def test_stop_with_error_deletes_attached_session():
    s = TagSession("job1")
    api = FakeSessionAPI("job1", page_size=10)
    s.attach(api)
    s.stop(error="runtime died")
    assert api.deleted
    assert s.status() == "failed"
    assert s.failure() == "runtime died"
