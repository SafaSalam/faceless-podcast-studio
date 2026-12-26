"""Local speech-to-text with a time for every word."""

import os

import numpy as np

from . import StudioError
from .captions import Word
from .media import SAMPLE_RATE, split_points
from .models import fetch

MODELS = {
    "english": "asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    "european": "asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
}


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

    folder = fetch(MODELS[model], "caption model", progress)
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
