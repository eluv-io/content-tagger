

import os
import tempfile
import subprocess

def center_segment(segment_path: str) -> None:
    """Set pks_pts times to start at 0 for live segments."""
    dir_ = os.path.dirname(segment_path)

    with tempfile.NamedTemporaryFile(dir=dir_, delete=False, suffix=".mp4") as tmp:
        tmp_path = tmp.name

    subprocess.run(
        [
            "ffmpeg",
            "-i", segment_path,
            "-y",
            "-map", "0",
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            tmp_path
        ],
        check=True,
        capture_output=True
    )

    os.replace(tmp_path, segment_path)

def to_adts(src_path: str, dest_path: str) -> None:
    """Rewrap an AAC track as raw ADTS, discarding container timestamps."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", src_path, "-map", "0:a:0", "-c", "copy", "-f", "adts", dest_path],
        check=True,
        capture_output=True
    )

def decode_samples(src_path: str, start_sample: int, num_samples: int, dest_path: str) -> None:
    """Decode audio and keep [start_sample, start_sample + num_samples) by sample count, as wav."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", src_path,
            "-af", f"atrim=start_sample={start_sample}:end_sample={start_sample + num_samples},asetpts=N/SR/TB",
            "-c:a", "pcm_s16le", dest_path
        ],
        check=True,
        capture_output=True
    )

def mux_audio_video(video_path: str, audio_path: str, dest_path: str) -> None:
    """Combine a video-only file and an audio file which both start at t=0."""
    # no -avoid_negative_ts: aac priming is handled by the edit list, shifting would desync video
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path, "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            dest_path
        ],
        check=True,
        capture_output=True
    )

def audio_sample_rate(path: str) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path],
        check=True,
        capture_output=True,
        text=True
    )
    return int(out.stdout.strip())
