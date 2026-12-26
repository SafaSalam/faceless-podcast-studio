"""From a recording to a folder of finished files."""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import StudioError, artwork
from .captions import Word, to_srt, words_from_srt
from .clean import VOICE_VERSION, clean
from .clips import Clip, parse_clip, pick_clips, sentences, words_between
from .media import SAMPLE_RATE, load_audio
from .notes import write_notes
from .render import Look, clip_scene, full_scene, render
from .transcribe import transcribe


@dataclass
class Options:
    audio: Path
    out: Path
    title: str = ""
    show: str = ""
    cover: Path | None = None
    accent: str | None = None
    clips: int = 3
    clip_times: list[str] = field(default_factory=list)
    full: bool = True
    captions: Path | None = None
    model: str = "english"
    fresh: bool = False
    clean: bool = False
    intro: Path | None = None  # music, which turns cleaning on
    outro: Path | None = None


def _shift(words: list[Word], seconds: float) -> list[Word]:
    return [Word(w.text, max(0.0, w.start + seconds), max(0.0, w.end + seconds)) for w in words]


def _save_words(out: Path, source: dict, lead: float, words: list[Word]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = [[w.text, round(w.start, 3), round(w.end, 3)] for w in words]
    data = {"source": source, "lead": lead, "words": rows}
    (out / "words.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (out / "captions.srt").write_text(to_srt(words), encoding="utf-8")


def _load_words(options: Options, voice, lead: float, cleaned: bool, progress) -> list[Word]:
    """Captions from, in order: a given SRT, the (maybe corrected) SRT in the output folder, or the audio.

    `voice` holds the speech alone, which starts `lead` seconds into the episode.
    """
    srt, saved = options.out / "captions.srt", options.out / "words.json"
    if options.captions:
        try:
            return words_from_srt(options.captions.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError) as error:
            raise StudioError(f"Could not read the captions file {options.captions}: {error}") from error
    stat = options.audio.stat()
    source = {"size": stat.st_size, "modified": stat.st_mtime_ns, "model": options.model}
    if cleaned:
        source["cleaned"] = VOICE_VERSION
    if not options.fresh and srt.is_file() and saved.is_file():
        try:
            data = json.loads(saved.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
        if data.get("source") == source:
            words = words_from_srt(srt.read_text(encoding="utf-8-sig"), [Word(*w) for w in data["words"]])
            moved = lead - data.get("lead", 0.0)
            if moved:  # the intro music changed; corrections still apply
                words = _shift(words, moved)
                _save_words(options.out, source, lead, words)
            return words
    words = _shift(transcribe(voice, options.model, progress), lead)
    _save_words(options.out, source, lead, words)
    return words


def transcript(words: list[Word]) -> str:
    """Plain text with a new paragraph at long pauses."""
    paragraphs: list[list[str]] = [[]]
    previous = None
    for sentence in sentences(words):
        if previous and (sentence[0].start - previous > 0.9 and len(paragraphs[-1]) >= 2 or len(paragraphs[-1]) >= 7):
            paragraphs.append([])
        paragraphs[-1].append(" ".join(w.text for w in sentence))
        previous = sentence[-1].end
    return "\n\n".join(" ".join(p) for p in paragraphs) + "\n"


def make(options: Options, progress=lambda stage, fraction: None) -> dict:
    """Make everything and return what was written."""
    cover = artwork.open_cover(options.cover) if options.cover else None
    if options.accent:
        accent = options.accent.lstrip("#").upper()
        if not re.fullmatch(r"[0-9A-F]{6}", accent):
            raise StudioError(f"'{options.accent}' is not a colour. Write it like #FF7A45.")
    else:
        accent = artwork.accent_from(cover) if cover else artwork.DEFAULT_ACCENT

    audio, lead, cleaned = options.audio, 0.0, None
    if options.clean or options.intro or options.outro:
        cleaned = clean(audio, options.out, options.intro, options.outro, options.title, options.show, progress)
        audio, lead = cleaned.audio, cleaned.lead
    progress("Reading audio", 0)
    samples = load_audio(audio)
    voice = load_audio(cleaned.voice) if cleaned else samples
    duration = len(samples) / SAMPLE_RATE
    # Check typed clip times before the slow work.
    for text in options.clip_times:
        parse_clip(text, [], duration)
    words = _load_words(options, voice, lead, bool(cleaned), progress)
    words = [w for w in words if w.start < duration]
    if options.clip_times:
        chosen = [parse_clip(text, words, duration) for text in options.clip_times]
    else:
        chosen = pick_clips(words, options.clips, duration)

    look = Look(options.title, options.show, cover, accent)
    options.out.mkdir(parents=True, exist_ok=True)
    if options.captions:
        (options.out / "captions.srt").write_text(to_srt(words), encoding="utf-8")
        (options.out / "words.json").unlink(missing_ok=True)
    (options.out / "transcript.txt").write_text(transcript(words), encoding="utf-8")

    newer = write_notes(options.out, words, duration, options.title, options.show)

    for old in options.out.glob("clip-*.mp4"):
        if re.fullmatch(r"clip-\d+\.mp4", old.name):
            old.unlink()
    for number, clip in enumerate(chosen, 1):
        stage = f"Making clip {number} of {len(chosen)}"
        render(audio, samples, words_between(words, clip.start, clip.end), clip_scene(look),
               options.out / f"clip-{number}.mp4", clip.start, clip.end - clip.start, lambda f: progress(stage, f))
    if options.full:
        render(audio, samples, words, full_scene(look), options.out / "full.mp4",
               progress=lambda f: progress("Making the full video", f))
    return {"out": options.out, "full": options.full, "clips": [asdict(c) for c in chosen],
            "newer_notes": newer, "audio": cleaned and {"before": cleaned.before, "after": cleaned.after}}
