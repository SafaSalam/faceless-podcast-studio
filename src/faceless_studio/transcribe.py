"""Local speech-to-text with a time for every word."""

import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from . import StudioError
from .captions import Word
from .media import SAMPLE_RATE

_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
MODELS = {
    "english": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
    "european": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
}


def cache_dir() -> Path:
    return Path(os.environ.get("FACELESS_CACHE", Path.home() / ".cache" / "faceless-studio"))


def ensure_model(name: str, progress=lambda stage, fraction: None) -> Path:
    """Return the model folder, downloading it the first time."""
    folder = MODELS[name]
    target = cache_dir() / folder
    if target.is_dir():
        return target
    cache_dir().mkdir(parents=True, exist_ok=True)
    # Unpack beside the target and rename, so a cut-off download is never used.
    with tempfile.TemporaryDirectory(dir=cache_dir()) as tmp:
        archive = Path(tmp) / "model.tar.bz2"
        try:
            with urllib.request.urlopen(_BASE + folder + ".tar.bz2", timeout=60) as response:
                total = int(response.headers.get("Content-Length", 0))
                done = 0
                with archive.open("wb") as out:
                    while block := response.read(1 << 20):
                        out.write(block)
                        done += len(block)
                        progress("Downloading caption model (first time only)", done / total if total else 0)
            if total and done != total:
                raise OSError("the download was cut off")
            progress("Unpacking caption model", 0)
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
        except (OSError, tarfile.TarError) as error:
            raise StudioError(f"Could not download the caption model: {error}. Try again.") from error
        shutil.move(Path(tmp) / folder, target)
    return target


def split_points(samples: np.ndarray, target: float = 45.0, search: float = 15.0) -> list[int]:
    """Cut long audio into chunks at the quietest moment near each target length."""
    points = [0]
    window = int(0.3 * SAMPLE_RATE)
    while len(samples) - points[-1] > target * SAMPLE_RATE:
        end = points[-1] + int(target * SAMPLE_RATE)
        begin = end - int(search * SAMPLE_RATE)
        level = np.abs(samples[begin:end].astype(np.float32))
        total = np.concatenate([[0.0], np.cumsum(level, dtype=np.float64)])
        quietest = int(np.argmin(total[window:] - total[:-window]))
        points.append(begin + quietest + window // 2)
    return points + [len(samples)]


def tokens_to_words(tokens, starts, durations, offset: float = 0.0) -> list[Word]:
    """Join model tokens into words. A leading space marks the start of a word."""
    words: list[Word] = []
    fresh = True
    for token, start, duration in zip(tokens, starts, durations):
        text = token.replace("\u2581", " ")
        if text.startswith(" "):
            fresh = True
        text = text.strip()
        if not text:
            continue
        begin, end = offset + start, offset + start + duration
        if fresh or not words:
            words.append(Word(text, begin, end))
        else:
            words[-1].text += text
            # Trailing punctuation is timed inside the pause, not the word.
            if any(c.isalnum() for c in text):
                words[-1].end = end
        fresh = False
    for word, following in zip(words, words[1:]):
        word.end = min(max(word.end, word.start + 0.05), max(following.start, word.start))
    return words


def transcribe(samples: np.ndarray, model: str = "english", progress=lambda stage, fraction: None) -> list[Word]:
    import sherpa_onnx

    folder = ensure_model(model, progress)
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        joiner=str(folder / "joiner.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        num_threads=min(8, os.cpu_count() or 1),
        model_type="nemo_transducer",
    )
    words: list[Word] = []
    points = split_points(samples)
    for begin, end in zip(points, points[1:]):
        progress("Writing captions", begin / len(samples))
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples[begin:end].astype(np.float32) / 32768)
        recognizer.decode_stream(stream)
        result = stream.result
        words += tokens_to_words(result.tokens, result.timestamps, result.durations, begin / SAMPLE_RATE)
    if not words:
        raise StudioError("No speech was found in this recording.")
    return words
