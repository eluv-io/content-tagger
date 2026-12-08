from dataclasses import dataclass
from typing import Literal

from src.common.content import Content
from src.tagging.fabric_tagging.model import *
from src.fetch.model import DownloadResult

@dataclass
class TagRequest:
    q: Content
    args: TagArgs
    tenant: str
    log_context: dict

    def __str__(self):
        return f"TagRequest(q={self.q}, args={self.args})"

@dataclass
class StatusRequest:
    qid: str

@dataclass
class StopRequest:
    qid: str
    feature: str | None
    status: Literal["Stopped", "Failed", "Completed"]
    error: Exception | None = None

@dataclass
class EnterFetchingPhase:
    """Request to enter fetching phase"""
    job_id: JobID

@dataclass
class EnterTaggingPhase:
    """Request to enter tagging phase."""
    job_id: JobID
    dl_result: DownloadResult

    def __str__(self):
        return f"EnterTaggingPhase(job_id={self.job_id})"

    def __repr__(self):
        # not including full dl_result cause it's too much to log
        return f"EnterTaggingPhase(job_id={self.job_id}, num_sources={len(self.dl_result.sources)}, done={self.dl_result.done})"

@dataclass
class EnterCompletePhase:
    """Request to enter complete phase to signal job completion."""
    job_id: JobID

@dataclass
class UploadTick:
    """Request to trigger an upload tick for tags to be uploaded to the tagstore."""

@dataclass
class HeartbeatTick:
    """Request to log a periodic summary of the worker's state."""
    created_at: float

@dataclass
class CleanupRequest:
    pass

Request = TagRequest | StatusRequest | StopRequest | EnterFetchingPhase | EnterTaggingPhase | EnterCompletePhase | CleanupRequest | UploadTick | HeartbeatTick
