from fractions import Fraction
import os
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.fetch.impl.live_audio import LiveAudioAligner, segment_bounds

SR = 48000
FRAMES_PER_UNIT = 93
UNIT_SAMPLES = FRAMES_PER_UNIT * 1024
NUM_UNITS = 6

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

def _adts_frames(data: bytes) -> list[bytes]:
    frames = []
    i = 0
    while i < len(data):
        length = ((data[i + 3] & 0x03) << 11) | (data[i + 4] << 3) | (data[i + 5] >> 5)
        frames.append(data[i:i + length])
        i += length
    return frames

def _decode(path: str) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(out, np.int16).astype(np.int32)

@pytest.fixture
def live_audio(temp_dir: str):
    """Encodes a chirp to aac and cuts it into unit mp4s, like the live segment API serves."""
    src = os.path.join(temp_dir, "src.aac")
    seconds = NUM_UNITS * UNIT_SAMPLES / SR
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc=sin(200*t*t):s={SR}:d={seconds}",
         "-c:a", "aac", "-b:a", "128k", "-f", "adts", src],
        check=True,
    )
    with open(src, "rb") as f:
        frames = _adts_frames(f.read())
    units = []
    for j in range(len(frames) // FRAMES_PER_UNIT):
        adts = os.path.join(temp_dir, f"src_unit_{j}.aac")
        with open(adts, "wb") as f:
            f.write(b"".join(frames[j * FRAMES_PER_UNIT:(j + 1) * FRAMES_PER_UNIT]))
        mp4 = os.path.join(temp_dir, f"src_unit_{j}.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", adts, "-c", "copy", mp4], check=True)
        units.append(mp4)
    full = os.path.join(temp_dir, "full.aac")
    with open(full, "wb") as f:
        f.write(b"".join(frames[:len(units) * FRAMES_PER_UNIT]))
    return units, _decode(full)

def _fake_qapi(units: list[str]) -> MagicMock:
    def fake_segment(object_id, dest_path, segment_idx, segment_length, stream):
        shutil.copy(units[segment_idx], dest_path)
        return SimpleNamespace(
            seg_offset_ts=segment_idx * UNIT_SAMPLES,
            actual_ts=UNIT_SAMPLES,
            actual_duration_millis=UNIT_SAMPLES * 1000 // SR,
        )
    qapi = MagicMock()
    qapi.id.return_value = "iq__fake"
    qapi.live_media_segment.side_effect = fake_segment
    return qapi

def test_segment_bounds_uses_stream_timescale():
    # 4.004s video segment at a 60000 timescale, 10 segments in
    info = SimpleNamespace(seg_offset_ts=2402400, actual_ts=240240, actual_duration_millis=4004)
    assert segment_bounds(info) == (Fraction(4004, 100), Fraction(44044, 1000))

@pytest.mark.parametrize("start,end", [
    (Fraction(4004, 1000), Fraction(8008, 1000)),
    (Fraction(0), Fraction(2002, 1000)),
    (Fraction(1), Fraction(5)),
])
def test_extract_matches_continuous_decode(temp_dir: str, live_audio, start: Fraction, end: Fraction):
    units, full = live_audio
    aligner = LiveAudioAligner(_fake_qapi(units), "audio_1", os.path.join(temp_dir, "work"))
    out = os.path.join(temp_dir, "out.wav")

    aligner.extract(start, end, out)

    got = _decode(out)
    s0 = round(start * SR)
    expected = full[s0:s0 + len(got)]
    assert len(got) == round((end - start) * SR)
    # decoders started at different frames only differ by rounding
    assert np.abs(got - expected).max() <= 2

def test_extract_evicts_old_units(temp_dir: str, live_audio):
    units, _ = live_audio
    aligner = LiveAudioAligner(_fake_qapi(units), "audio_1", os.path.join(temp_dir, "work"))
    out = os.path.join(temp_dir, "out.wav")

    aligner.extract(Fraction(0), Fraction(2), out)
    aligner.extract(Fraction(8), Fraction(10), out)

    assert min(aligner._units) == 3
    assert sorted(os.listdir(aligner.work_dir)) == sorted(os.path.basename(p) for p in aligner._units.values())
