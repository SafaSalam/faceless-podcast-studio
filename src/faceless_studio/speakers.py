"""Working out who is speaking: from one shared recording, or from one recording each."""

import os
from dataclasses import dataclass

import numpy as np

from .captions import Word, ends_sentence
from .media import SAMPLE_RATE
from .models import fetch

FRAMES = 50  # per second


@dataclass
class Turn:
    start: float
    end: float
    speaker: int


def recognise(voice: np.ndarray, count: int, progress=lambda stage, fraction: None) -> list[Turn]:
    """Tell `count` voices apart in 16 kHz audio. Speakers are numbered as they first speak."""
    import sherpa_onnx as so

    segmentation = fetch("speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                         "speaker model", progress)
    embedding = fetch("speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
                      "voice comparison model", progress)
    threads = min(8, os.cpu_count() or 1)
    diarizer = so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation / "model.onnx")),
            num_threads=threads),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(embedding), num_threads=threads),
        clustering=so.FastClusteringConfig(num_clusters=count),
        min_duration_on=0.2, min_duration_off=0.3))
    progress("Working out who is speaking", 0)

    def report(done: int, total: int) -> int:
        progress("Working out who is speaking", done / max(total, 1))
        return 0

    found = diarizer.process(voice.astype(np.float32) / 32768, callback=report).sort_by_start_time()
    order: dict[int, int] = {}
    return [Turn(t.start, t.end, order.setdefault(t.speaker, len(order))) for t in found]


def through_cuts(turns: list[Turn], keeps: list[tuple[int, int]]) -> list[Turn]:
    """Move turns from the original recording to where they are once pauses have been cut."""
    result, at = [], 0.0
    for first, last in keeps:
        begin, end = first / FRAMES, last / FRAMES
        for turn in turns:
            a, b = max(turn.start, begin), min(turn.end, end)
            if b > a:
                result.append(Turn(at + a - begin, at + b - begin, turn.speaker))
        at += end - begin
    return result


def assign(words: list[Word], turns: list[Turn]) -> None:
    """Give every word a speaker, keeping a sentence whole when it is mostly one person's."""
    if not turns:
        return
    starts = np.array([t.start for t in turns])
    ends = np.array([t.end for t in turns])
    who = np.array([t.speaker for t in turns])
    for word in words:
        shared = np.minimum(ends, word.end) - np.maximum(starts, word.start)  # negative: how far away
        word.speaker = int(who[np.argmax(shared)])

    sentence: list[Word] = []
    for i, word in enumerate(words):
        sentence.append(word)
        following = words[i + 1] if i + 1 < len(words) else None
        if following and not ends_sentence(word.text) and following.start - word.end < 0.8:
            continue
        time: dict[int, float] = {}
        for w in sentence:
            time[w.speaker] = time.get(w.speaker, 0) + w.end - w.start
        main = max(time, key=time.get)
        if time[main] >= 0.75 * sum(time.values()):
            for w in sentence:
                w.speaker = main
        sentence = []


# One recording per person

def find_delay(first: np.ndarray, other: np.ndarray) -> float | None:
    """Seconds after `first` began that `other` began, or None if they share no sound.

    Phones in one room both hear everyone, so a stretch of one can be found in the
    other. Headset recordings from a call share nothing.
    """
    size = 1 << int(np.ceil(np.log2(len(first) + 30 * SAMPLE_RATE)))
    piece = min(30 * SAMPLE_RATE, len(other))
    frequencies = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    speech = (frequencies > 150) & (frequencies < 3500)
    base = np.fft.rfft(first.astype(np.float32), size)
    answers = []
    for begin in np.unique(np.linspace(0, len(other) - piece, 6).astype(int)):
        part = other[begin: begin + piece].astype(np.float32)
        if part.std() < 20:
            continue
        cross = base * np.conj(np.fft.rfft(part, size))
        # Using only timing, not loudness, gives one sharp peak even with room echo.
        match = np.fft.irfft(np.where(speech, cross / (np.abs(cross) + 1e-6), 0), size)
        peak = int(np.argmax(match))
        # Real matches reach 30 or more times the background, and chance ones about 9.
        if match[peak] > (30 if piece == len(other) else 18) * match.std():
            answers.append((peak - size if peak > size // 2 + len(first) // 2 else peak) / SAMPLE_RATE - begin / SAMPLE_RATE)
    for answer in sorted(answers):
        near = [a for a in answers if abs(a - answer) < 0.3]
        if len(near) >= 2 or len(near) == 1 and piece == len(other):
            return float(np.median(near))
    return None


def line_up(tracks: list[np.ndarray], delays: list[float], rate: int) -> list[np.ndarray]:
    """Pad recordings with silence so that they start and end together."""
    earliest = min(delays)
    pads = [round((d - earliest) * rate) for d in delays]
    length = max(len(t) + p for t, p in zip(tracks, pads))
    return [np.concatenate([np.zeros(p, np.int16), t, np.zeros(length - len(t) - p, np.int16)])
            for t, p in zip(tracks, pads)]


def combine(tracks: list[np.ndarray], rate: int, shared_room: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mix at equal volume, opening each microphone only while its owner speaks.

    Returns the mix and the speaker in each frame, with -1 for nobody.
    """
    size = rate // FRAMES
    count = len(tracks[0]) // size
    gains, levels = [], []
    for track in tracks:
        frames = track[: count * size].reshape(count, size)
        level = np.array([20 * np.log10(np.sqrt(np.mean(f.astype(np.float32) ** 2)) / 32768 + 1e-6) for f in frames])
        gain = float(np.clip(-20 - np.percentile(level[level > -70], 90), -30, 40)) if (level > -70).any() else 0.0
        gains.append(10 ** (gain / 20))
        # Judge by a short average, so gaps between syllables do not switch speakers.
        power = np.convolve(10 ** ((level + gain) / 10), np.ones(9) / 9, "same")
        levels.append(10 * np.log10(power + 1e-9))
    levels = np.array(levels)
    loudest = levels.max(axis=0)
    # In one room each microphone also hears the others, so only the closest may open.
    margin = 2.0 if shared_room else 12.0
    open_ = (levels > -48) & (levels > loudest - margin)
    speaker = np.where(loudest > -48, levels.argmax(axis=0), -1)

    result = np.zeros(count * size, np.float32)
    for track, gain, active in zip(tracks, gains, open_):
        active = np.convolve(active, np.ones(15), "same") > 0  # open 0.14 s early and close as late
        ramp = np.interp(np.arange(count * size), np.arange(count) * size + size // 2, active.astype(np.float32))
        result += track[: count * size] * (gain * ramp).astype(np.float32)
    return np.clip(result, -32000, 32000).astype(np.int16), speaker


def turns_from_frames(speaker: np.ndarray) -> list[Turn]:
    turns: list[Turn] = []
    edges = np.flatnonzero(np.diff(speaker)) + 1
    for begin, end in zip(np.r_[0, edges], np.r_[edges, len(speaker)]):
        if end > begin and speaker[begin] >= 0:
            turns.append(Turn(begin / FRAMES, end / FRAMES, int(speaker[begin])))
    return turns
