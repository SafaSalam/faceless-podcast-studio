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


def load_audio(path: Path) -> np.ndarray:
    """Decode any audio file to 16 kHz mono int16 samples."""
    if not path.is_file():
        raise StudioError(f"No such audio file: {path}")
    result = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path.resolve()), "-map", "0:a:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True,
    )
    samples = np.frombuffer(result.stdout[: len(result.stdout) // 2 * 2], dtype="<i2")
    if result.returncode or not len(samples):
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise StudioError(f"Could not read audio from {path.name}. {detail[-1] if detail else ''}".strip())
    return samples
