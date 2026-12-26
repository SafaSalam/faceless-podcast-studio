"""Finding ffmpeg and reading audio with it."""

import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import StudioError

SAMPLE_RATE = 16000


def ffmpeg_exe() -> str:
    """Use the bundled ffmpeg, whose features are known, or else the system one."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        found = shutil.which("ffmpeg")
        if found:
            return found
    raise StudioError("ffmpeg was not found. Install it, or run: pip install imageio-ffmpeg")


def load_audio(path: Path, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio file to mono int16 samples."""
    if not path.is_file():
        raise StudioError(f"No such audio file: {path}")
    result = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path.resolve()), "-map", "0:a:0",
         "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True,
    )
    samples = np.frombuffer(result.stdout[: len(result.stdout) // 2 * 2], dtype="<i2")
    if result.returncode or not len(samples):
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise StudioError(f"Could not read audio from {path.name}. {detail[-1] if detail else ''}".strip())
    return samples


def run_ffmpeg(arguments: list[str], problem: str, level: str = "error") -> str:
    """Run ffmpeg and return its log."""
    result = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostats", "-v", level, "-nostdin", "-y", *arguments],
                            capture_output=True)
    log = result.stderr.decode(errors="replace").strip()
    if result.returncode:
        raise StudioError(f"{problem}. {log[-400:]}")
    return log


def split_points(samples: np.ndarray, rate: int = SAMPLE_RATE, target: float = 45.0, search: float = 15.0) -> list[int]:
    """Cut long audio into chunks at the quietest moment near each target length."""
    points = [0]
    window = int(0.3 * rate)
    while len(samples) - points[-1] > target * rate:
        end = points[-1] + int(target * rate)
        begin = end - int(search * rate)
        level = np.abs(samples[begin:end].astype(np.float32))
        total = np.concatenate([[0.0], np.cumsum(level, dtype=np.float64)])
        quietest = int(np.argmin(total[window:] - total[:-window]))
        points.append(begin + quietest + window // 2)
    return points + [len(samples)]
