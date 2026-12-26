"""Making a rough recording sound finished: noise, pauses, volume and music."""

import json
import os
import re
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import StudioError
from .media import load_audio, run_ffmpeg, split_points
from .models import fetch
from .speakers import Turn, combine, find_delay, line_up, turns_from_frames

RATE = 48000
FRAME = RATE // 50  # 20 ms
LOUDNESS = -16  # LUFS, what podcast apps ask for
MUSIC_LOUDNESS = -20
VOICE_VERSION = 2  # raise when the voice steps change, so saved results are redone

INTRO_ALONE, INTRO_FADE = 5.0, 4.0
OUTRO_OVERLAP, OUTRO_LENGTH, OUTRO_FADE = 1.5, 14.0, 3.0


@dataclass
class Cleaned:
    audio: Path  # the finished episode
    voice: Path  # the cleaned voice without music, starting at `lead` in the episode
    lead: float
    before: float  # seconds of recording
    after: float  # seconds of cleaned voice
    turns: list[Turn] = field(default_factory=list)  # who speaks in the voice, known only from separate recordings
    keeps: list[tuple[int, int]] = field(default_factory=list)  # 20 ms frames of the recording left after trimming
    lined_up: bool = True  # False when separate recordings shared no sound to match


def denoise(samples: np.ndarray, progress=lambda stage, fraction: None) -> np.ndarray:
    import sherpa_onnx

    model = fetch("speech-enhancement-models/dpdfnet2_48khz_hr.onnx", "noise removal model", progress)
    config = sherpa_onnx.OfflineSpeechDenoiserConfig()
    config.model.dpdfnet.model = str(model)
    config.model.num_threads = 1
    denoiser = sherpa_onnx.OfflineSpeechDenoiser(config)

    points = split_points(samples, RATE, target=30, search=10)
    result = np.zeros_like(samples)

    def work(span):
        begin, end = span
        # A little earlier audio lets the model settle before the part that is kept.
        early = max(0, begin - RATE)
        done = denoiser.run(samples[early:end].astype(np.float32) / 32768, RATE)
        part = np.asarray(done.samples, np.float32)[begin - early:]
        part = np.clip(part * 32768, -32768, 32767).astype(np.int16)[: end - begin]
        result[begin: begin + len(part)] = part

    spans = list(zip(points, points[1:]))
    progress("Removing background noise", 0)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        for n, _ in enumerate(pool.map(work, spans), 1):
            progress("Removing background noise", n / len(spans))
    return result


def shorten_pauses(samples: np.ndarray, longest: float = 0.9, keep: float = 0.7) -> np.ndarray:
    return _join(samples, _kept(samples, longest, keep))


def _kept(samples: np.ndarray, longest: float = 0.9, keep: float = 0.7) -> list[tuple[int, int]]:
    """The 20 ms frames left after trimming pauses over `longest` seconds to `keep`, and the silence at both ends."""
    count = len(samples) // FRAME
    if not count:
        return []
    frames = samples[: count * FRAME].reshape(count, FRAME)
    level = np.array([np.sqrt(np.mean(f.astype(np.float32) ** 2)) for f in frames])
    decibels = 20 * np.log10(level / 32768 + 1e-9)
    # Judged against this voice, and low enough to spare breaths and soft endings.
    loud = np.flatnonzero(decibels > max(np.percentile(decibels, 95) - 38, -70))
    if not len(loud):
        return [(0, count)]
    margin = round(keep / 2 * 50)
    keeps = []
    begin = max(0, loud[0] - margin)
    for a, b in zip(loud, loud[1:]):
        if b - a - 1 > longest * 50:
            keeps.append((begin, a + 1 + margin))
            begin = b - margin
    keeps.append((begin, min(count, loud[-1] + 1 + margin)))
    return [(int(a), int(b)) for a, b in keeps]


def _join(samples: np.ndarray, keeps: list[tuple[int, int]]) -> np.ndarray:
    if not keeps:
        return samples
    fade = np.linspace(0, 1, FRAME // 2, dtype=np.float32)
    parts = []
    for a, b in keeps:
        part = samples[a * FRAME: b * FRAME].copy()
        part[: len(fade)] = part[: len(fade)] * fade
        part[-len(fade):] = part[-len(fade):] * fade[::-1]
        parts.append(part)
    return np.concatenate(parts)


def measure(path: Path, filters: str = "") -> dict:
    """Loudness figures, as ffmpeg's loudnorm filter reports them."""
    log = run_ffmpeg(["-i", str(path.resolve()), "-map", "0:a:0", "-af",
                      f"{filters}loudnorm=I={LOUDNESS}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                     f"Could not measure {path.name}", level="info")
    return json.loads(re.findall(r"\{[^{}]*\}", log)[-1])


def level_voice(raw: Path, out: Path) -> None:
    """Bring quiet and loud passages together, then set the overall loudness."""
    even = ("highpass=f=70,dynaudnorm=f=300:g=11:m=8:p=0.7,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=8:release=150,")
    m = measure(raw, even)
    if m["input_i"] == "-inf":
        raise StudioError("This recording is silent.")
    run_ffmpeg(["-i", str(raw), "-af",
                f"{even}loudnorm=I={LOUDNESS}:TP=-1.5:LRA=11:linear=true:measured_I={m['input_i']}:"
                f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
                f"offset={m['target_offset']}",
                "-ac", "1", "-ar", str(RATE), "-c:a", "flac", str(out)], "Could not even out the volume")


def _music(path: Path) -> tuple[float, float]:
    """A music file's length in seconds and the gain in dB that suits it."""
    length = len(load_audio(path)) / 16000
    loudness = float(measure(path)["input_i"])
    if length < 1 or loudness == float("-inf"):
        raise StudioError(f"The music file {path.name} is empty or silent.")
    return length, min(20.0, MUSIC_LOUDNESS - loudness)


def mix(voice: Path, seconds: float, out: Path, intro: Path | None, outro: Path | None,
        title: str = "", show: str = "") -> float:
    """Write the finished episode; returns where the voice starts in it."""
    inputs, chains, names, lead = ["-i", str(voice.resolve())], [], ["[voice]"], 0.0
    stereo = f"aresample={RATE},aformat=channel_layouts=stereo"
    if intro:
        length, gain = _music(intro)
        if length < INTRO_ALONE + 2:  # a jingle: play all of it, then speak
            lead, fade = max(0.0, length - 0.5), 0.5
        else:
            lead, fade = INTRO_ALONE, min(INTRO_FADE, length - INTRO_ALONE)
        inputs += ["-i", str(intro.resolve())]
        end = lead + fade
        chains.append(f"[1:a:0]{stereo},atrim=0:{end:.3f},volume={gain:.2f}dB,"
                      f"afade=t=out:st={lead:.3f}:d={fade:.3f}[intro]")
        names.append("[intro]")
    if outro:
        length, gain = _music(outro)
        length = min(length, OUTRO_LENGTH)
        fade = min(OUTRO_FADE, length / 2)
        start = max(0.0, lead + seconds - OUTRO_OVERLAP)
        inputs += ["-i", str(outro.resolve())]
        chains.append(f"[{len(names)}:a:0]{stereo},atrim=0:{length:.3f},volume={gain:.2f}dB,"
                      f"afade=t=in:d={min(OUTRO_OVERLAP, length / 2):.3f},"
                      f"afade=t=out:st={length - fade:.3f}:d={fade:.3f},adelay={round(start * 1000)}:all=1[outro]")
        names.append("[outro]")
    chains.insert(0, f"[0:a]{stereo},adelay={round(lead * 1000)}:all=1[voice]")
    if len(names) > 1:
        chains.append(f"{''.join(names)}amix=inputs={len(names)}:duration=longest:normalize=0,"
                      "alimiter=limit=0.84:level=0[out]")
    else:
        chains.append("[voice]anull[out]")
    run_ffmpeg([*inputs, "-filter_complex", ";".join(chains), "-map", "[out]", "-map_metadata", "-1",
                "-metadata", f"title={title}", "-metadata", f"artist={show}",
                "-c:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", "-f", "mp3", str(out)],
               "Could not write the finished audio")
    return round(lead, 3)


def _together(paths: list[Path], delays: list[float], progress) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """One clean mix from a recording per person, and who speaks when."""
    raw = [load_audio(p, RATE) for p in paths]
    progress("Lining up the recordings", 0)
    thin = [load_audio(p) for p in paths]
    found = [find_delay(thin[0], t) for t in thin[1:]]
    known = list(delays) or [f or 0.0 for f in found]
    raw = line_up(raw, [0.0, *known], RATE)
    # Cleaned one at a time, before mixing, so one noisy room does not reach the other voice.
    raw = [denoise(track, progress) for track in raw]
    mixed, speaker = combine(raw, RATE, shared_room=any(f is not None for f in found))
    return mixed, speaker, len(raw[0]) / RATE, bool(delays) or None not in found


def clean(audio: Path, out: Path, intro: Path | None = None, outro: Path | None = None,
          title: str = "", show: str = "", progress=lambda stage, fraction: None,
          guests: list[Path] = (), guest_delays: list[float] = ()) -> Cleaned:
    """Write `episode.mp3`. The slow voice steps are kept, so changing only the music is quick.

    `guests` are recordings of the same conversation from other people's microphones.
    `guest_delays` says how many seconds after `audio` each began; without it they are matched by sound.
    """
    finished = out / "episode.mp3"
    for path in (audio, *guests):
        if not path.is_file():
            raise StudioError(f"No such audio file: {path}")
    if guest_delays and len(guest_delays) != len(guests):
        raise StudioError("Give one delay for each guest recording, or none.")
    if finished.resolve() in {p.resolve() for p in (audio, intro, outro, *guests) if p}:
        raise StudioError(f"{finished} is also the result's name. Rename your file or choose another output folder.")
    work = out / "work"
    voice, notes = work / "voice.flac", work / "voice.json"
    stat = audio.stat()
    source = {"size": stat.st_size, "modified": stat.st_mtime_ns, "version": VOICE_VERSION}
    if guests:
        source["guests"] = [[p.stat().st_size, p.stat().st_mtime_ns] for p in guests]
        source["delays"] = list(guest_delays)
    saved = {}
    if voice.is_file() and notes.is_file():
        try:
            saved = json.loads(notes.read_text(encoding="utf-8"))
        except ValueError:
            pass
    if saved.get("source") != source:
        progress("Reading audio", 0)
        speaker, lined_up = None, True
        if guests:
            samples, speaker, before, lined_up = _together([audio, *guests], guest_delays, progress)
        else:
            samples = load_audio(audio, RATE)
            before = len(samples) / RATE
            samples = denoise(samples, progress)
        keeps = _kept(samples)
        samples = _join(samples, keeps)
        turns = turns_from_frames(np.concatenate([speaker[a:b] for a, b in keeps])) if speaker is not None else []
        work.mkdir(parents=True, exist_ok=True)
        notes.unlink(missing_ok=True)
        progress("Evening out the volume", 0)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "voice.wav"
            with wave.open(str(raw), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(RATE)
                file.writeframes(samples.tobytes())
            level_voice(raw, voice)
        saved = {"source": source, "before": before, "after": len(samples) / RATE,
                 "turns": [asdict(t) for t in turns], "lined_up": lined_up, "keeps": keeps}
        notes.write_text(json.dumps(saved), encoding="utf-8")
    progress("Finishing the audio", 0)
    lead = mix(voice, saved["after"], finished, intro, outro, title, show)
    return Cleaned(finished, voice, lead, saved["before"], saved["after"],
                   [Turn(**t) for t in saved.get("turns", [])], saved.get("keeps", []), saved.get("lined_up", True))
