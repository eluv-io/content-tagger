from fractions import Fraction
import math
import os

from src.common.content import QAPI, LiveMediaSegment
from src.fetch.video_process import audio_sample_rate, decode_samples, to_adts

def segment_bounds(info: LiveMediaSegment) -> tuple[Fraction, Fraction]:
    """Exact [start, end) of a live segment in seconds from the recording period start."""
    assert info.seg_offset_ts is not None and info.actual_duration_millis
    timescale = Fraction(info.actual_ts * 1000, info.actual_duration_millis)
    start = info.seg_offset_ts / timescale
    return start, start + info.actual_ts / timescale

class LiveAudioAligner:
    """Cuts audio from a live stream for an arbitrary time window.

    Live audio segments snap to their own unit (e.g. 93 AAC frames = 1.984s), and their mp4 timestamps
    are unreliable. So we fetch the smallest units, join them as raw ADTS and cut by sample count.
    """

    def __init__(self, qapi: QAPI, stream: str, work_dir: str):
        self.qapi = qapi
        self.stream = stream
        self.work_dir = work_dir
        # unit index -> adts path
        self._units: dict[int, str] = {}
        self._unit_len: Fraction | None = None
        self._sample_rate: int | None = None

    def extract(self, start: Fraction, end: Fraction, dest_path: str) -> None:
        """Write audio covering [start, end) seconds as wav to dest_path."""
        os.makedirs(self.work_dir, exist_ok=True)
        if self._unit_len is None:
            self._fetch_unit(0)
        assert self._unit_len is not None and self._sample_rate is not None

        # one unit of decoder pre-roll so the first kept samples are fully decoded
        first = max(0, math.floor(start / self._unit_len) - 1)
        last = math.ceil(end / self._unit_len) - 1

        joined = os.path.join(self.work_dir, f"joined_{first}_{last}.aac")
        with open(joined, "wb") as out:
            for j in range(first, last + 1):
                with open(self._fetch_unit(j), "rb") as f:
                    out.write(f.read())

        start_sample = round((start - first * self._unit_len) * self._sample_rate)
        num_samples = round((end - start) * self._sample_rate)
        try:
            decode_samples(joined, start_sample, num_samples, dest_path)
        finally:
            os.remove(joined)
        self._evict_before(first)

    def _fetch_unit(self, j: int) -> str:
        if j in self._units:
            return self._units[j]
        mp4_path = os.path.join(self.work_dir, f"unit_{j}.mp4")
        adts_path = os.path.join(self.work_dir, f"unit_{j}.aac")
        info = self.qapi.live_media_segment(
            object_id=self.qapi.id(),
            dest_path=mp4_path,
            segment_idx=j,
            segment_length=1,
            stream=self.stream
        )
        start, end = segment_bounds(info)
        if self._unit_len is None:
            self._unit_len = end - start
            self._sample_rate = audio_sample_rate(mp4_path)
        if start != j * self._unit_len:
            raise ValueError(f"Audio unit {j} starts at {float(start)}s, expected {float(j * self._unit_len)}s")
        to_adts(mp4_path, adts_path)
        os.remove(mp4_path)
        self._units[j] = adts_path
        return adts_path

    def _evict_before(self, j: int) -> None:
        for k in [k for k in self._units if k < j]:
            os.remove(self._units.pop(k))
