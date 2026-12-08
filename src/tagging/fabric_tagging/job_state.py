import threading
import time
from dataclasses import dataclass, field

from src.tagging.fabric_tagging.model import *
from src.tag_containers.session import TagSession
from src.fetch.model import *
from src.tagging.uploading.uploader import Uploader
from src.tagging.fabric_tagging.media_state import MediaState

@dataclass
class JobState:
    """Mutable state of the tagging job."""
    status: JobStateDescription
    media: MediaState
    uploader: Uploader
    session: TagSession
    fetch_retry_count: int
    warnings: list[str]
    error: str | None
    time_started: float
    time_ended: float | None

    @staticmethod
    def starting(
        media: MediaState,
        uploader: Uploader,
        session: TagSession,
    ) -> "JobState":
        """Create a JobState in starting state."""
        return JobState(
            status="Queued",
            media=media,
            uploader=uploader,
            time_started=time.time(),
            time_ended=None,
            session=session,
            fetch_retry_count=0,
            warnings=[],
            error=None,
        )

@dataclass
class TagJob:
    """Context of the tagging job."""
    args: JobArgs
    state: JobState
    # asynchronous stop event to signal the job to stop
    stop_event: threading.Event
    tenant: str
    extra_log_context: dict

    def get_id(self) -> JobID:
        """Get a human-readable identifier for the job (qid, feature, stream)."""
        return JobID(qid=self.args.q.qid, feature=self.args.feature, stream=self.args.scope.get_stream())

    def log_context(self) -> dict:
        return {"qid": self.args.q.qid, "model": self.args.feature, **self.extra_log_context}

@dataclass
class JobStore:
    """Store all tagging jobs."""
    active_jobs: dict[JobID, TagJob] = field(default_factory=dict)
    inactive_jobs: dict[JobID, TagJob] = field(default_factory=dict)