from dataclasses import dataclass
from typing import Literal

from src.common.content import Content

@dataclass(frozen=True)
class SessionSpec:
    """Per-job values sent when a session is created."""
    session_id: str
    # qid + token for fabric calls made on behalf of the session
    q: Content
    # model params, valid against ModelInfo.params_schema
    params: dict

@dataclass(frozen=True)
class MediaItem:
    """One media file sent to a session."""
    # host path
    path: str
    # offset of the media within the content
    offset_ms: int
    # offset_ms in frames, None when there is no fps (e.g. assets)
    frame_offset: int | None
    # for livestreams, absolute stream pts of the segment start
    abs_pts: int | None

SessionState = Literal["running", "done", "failed"]

@dataclass(frozen=True)
class MessagePage:
    """Messages read from a session, with media paths as host paths."""
    # protocol messages, e.g. {"type": "tag", "path": ..., ...}
    messages: list[dict]
    # offset for the next read
    next_offset: int
    state: SessionState

@dataclass(frozen=True)
class ModelInfo:
    """What a runtime reports about its model (GET /info)."""
    api_version: str
    # sessions served at once
    max_sessions: int
    # JSON schema for SessionSpec.params, None if the model doesn't report one
    params_schema: dict | None
