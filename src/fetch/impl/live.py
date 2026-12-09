
from copy import deepcopy
from fractions import Fraction
import math
import os
import threading
import time

from src.common.content import QAPI, LiveMediaSegment
from src.fetch.model import LIVE_VIDEO_STREAM, DownloadResult, FetchSession, LiveScope, Source, MediaMetadata
from src.fetch.rate_limit import FetchRateLimiter
from src.fetch.impl.live_audio import LiveAudioAligner, segment_bounds
from src.fetch.video_process import center_segment, mux_audio_video
from src.common.logging import logger

logger = logger.bind(module="live fetching")

STREAM_POLL_INTERVAL = 5

def _get_live_source_name(chunk_size: int, stream_name: str, idx: int) -> str:
    return f"{stream_name}:segment_{chunk_size}_{idx}"

class LiveWorker(FetchSession):
    def __init__(
        self,
        qapi: QAPI,
        scope: LiveScope,
        rate_limiter: FetchRateLimiter,
        meta: MediaMetadata,
        keyint: int | None,
        ignore_sources: list[str],
        output_dir: str,
        exit: threading.Event | None = None
    ):
        self.qapi = qapi
        self.scope = scope
        self.rl = rate_limiter
        self.meta = meta
        # recording's forced keyframe interval in frames; the fabric snaps segments up to a multiple of it
        self.keyint = keyint
        self.output_dir = output_dir
        self.audio: LiveAudioAligner | None = None
        if scope.audio_video:
            self.audio = LiveAudioAligner(qapi, scope.stream, os.path.join(output_dir, ".av_work"))
        self.exit = exit
        self.next_idx = 0
        self.ignore_sources = set(ignore_sources)
        self._stream_started = False
        self._created_at = time.time()
        # absolute pts of the recording period start
        self._start_pts: int | None = None
    
    def metadata(self) -> MediaMetadata:
        return deepcopy(self.meta)
    
    @property
    def path(self) -> str:
        return self.output_dir
    
    def download(self) -> DownloadResult:
        if not self._wait_for_stream():
            return DownloadResult(sources=[], failed=[], done=False)
        if self._start_pts is None:
            self._start_pts = self._fetch_start_pts()
        with self.rl.permit((self.qapi.id(), str(self.scope.stream))):
            return self._download()

    def _wait_for_stream(self) -> bool:
        """Returns True once the stream is running, otherwise sleeps for a poll interval and returns False.

        Lets a job (and its container) start before the livestream does.
        """
        if self._stream_started:
            return True

        if self.qapi.is_live_running():
            logger.info(f"Livestream {self.qapi.id()} is running")
            if self.scope.start_at_live_edge:
                self.next_idx = self._live_edge_idx()
            self._stream_started = True
            return True

        waited = time.time() - self._created_at
        if waited > self.scope.start_timeout:
            raise TimeoutError(f"Livestream {self.qapi.id()} did not start within {self.scope.start_timeout} seconds")

        logger.debug(f"Waiting for livestream {self.qapi.id()} to start", waited_sec=int(waited))
        if self.exit:
            self.exit.wait(STREAM_POLL_INTERVAL)
        else:
            time.sleep(STREAM_POLL_INTERVAL)
        return False
    
    def _fetch_start_pts(self) -> int | None:
        """Absolute pts of the current recording period start, or None if not yet known."""
        try:
            status = self.qapi.live_status()
            pts = status["custom"]["status"]["video"]["first_key_frame_pts"]
        except Exception as e:
            logger.opt(exception=e).warning(f"Failed to get period start pts for {self.qapi.id()}")
            return None
        if not isinstance(pts, int) or pts == 0:
            return None
        logger.info(f"Livestream {self.qapi.id()} period start pts", start_pts=pts)
        return pts

    def _live_edge_idx(self) -> int:
        """Index of the segment at the current live edge, from the video frames written so far.
        """
        status = self.qapi.live_status()
        frames_written = status["custom"]["status"]["video"]["frames_written"]["total_frames_written"]
        assert self.meta.fps is not None
        fps = Fraction(self.meta.fps).limit_denominator(10000)
        keyint = self.keyint or 1
        # the live download API returns segments that are a multiple of the keyint, 
        # not necessarily the exact segment length requested, so we need to round up to the next multiple of keyint
        frames_per_seg = math.ceil(self.scope.segment_length * fps / keyint) * keyint
        idx = frames_written // frames_per_seg
        if self.keyint is None:
            logger.warning(f"No keyint for livestream {self.qapi.id()}, backing off live edge by 2 segments")
            idx = max(0, idx - 2)
        logger.info(
            f"Starting livestream {self.qapi.id()} at live edge",
            frames_written=frames_written, frames_per_seg=frames_per_seg, keyint=self.keyint, segment_idx=idx
        )
        return idx

    def _download_audio_video(self, idx: int, save_path: str) -> LiveMediaSegment:
        """Fetch video segment idx, then cut the audio to exactly its time range and mux the two."""
        assert self.audio is not None
        work_dir = self.audio.work_dir
        os.makedirs(work_dir, exist_ok=True)
        video_path = os.path.join(work_dir, f"video_{idx}.mp4")
        audio_path = os.path.join(work_dir, f"audio_{idx}.wav")
        try:
            segment_info = self.qapi.live_media_segment(
                object_id=self.qapi.id(),
                dest_path=video_path,
                segment_idx=idx,
                segment_length=self.scope.segment_length,
                stream=LIVE_VIDEO_STREAM
            )
            center_segment(video_path)
            start, end = segment_bounds(segment_info)
            self.audio.extract(start, end, audio_path)
            mux_audio_video(video_path, audio_path, save_path)
        finally:
            for p in (video_path, audio_path):
                if os.path.exists(p):
                    os.remove(p)
        return segment_info

    def _download(self) -> DownloadResult:
        """
        Downloads a single segment from a live stream.
        
        Returns:
            DownloadResult containing the downloaded segment.
        """
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        if self.exit and self.exit.is_set():
            return DownloadResult(
                sources=[],
                failed=[],
                done=True
            )
        
        chunk_size = self.scope.segment_length

        idx = self.next_idx
        source_name = _get_live_source_name(chunk_size, self.scope.stream, idx)

        while source_name in self.ignore_sources:
            idx += 1
            source_name = _get_live_source_name(chunk_size, self.scope.stream, idx)
        
        filename = f"segment_{chunk_size}_{self.scope.stream}_{str(idx).zfill(4)}.mp4"
        save_path = os.path.join(self.output_dir, filename)

        if self.audio is not None:
            segment_info = self._download_audio_video(idx, save_path)
        else:
            segment_info = self.qapi.live_media_segment(
                object_id=self.qapi.id(),
                dest_path=save_path,
                segment_idx=idx,
                segment_length=chunk_size,
                stream=self.scope.stream
            )
            if self.scope.stream == LIVE_VIDEO_STREAM:
                center_segment(save_path)

        seg_offset = segment_info.seg_offset_millis
        seg_idx = segment_info.seg_num
        seg_size = segment_info.actual_duration * 1000
        wall_clock = segment_info.seg_time_epoch_millis
        pts = None
        if self._start_pts is not None and segment_info.seg_offset_ts is not None:
            pts = self._start_pts + segment_info.seg_offset_ts

        source = Source(
            name=source_name,
            filepath=save_path,
            offset=seg_offset,
            wall_clock=wall_clock,
            pts=pts
        )

        logger.info(
            f"Downloaded live segment {seg_idx} for {self.qapi.id()}",
            segment_idx=seg_idx, offset_sec=seg_offset / 1000, seg_size_sec=seg_size / 1000, wall_clock=wall_clock / 1000, pts=pts
        )

        self.next_idx = seg_idx + 1

        if self.scope.max_duration is not None \
            and seg_offset >= self.scope.max_duration * 1000:
            logger.info(f"Reached max duration of {self.scope.max_duration} seconds for live stream {self.qapi.id()}")
            return DownloadResult(
                sources=[],
                failed=[],
                done=True
            )

        # add to the total list of sources so we can track the total number of segments for status reporting
        self.meta.sources.append(source_name)

        return DownloadResult(
            sources=[source],
            failed=[],
            done=False
        )