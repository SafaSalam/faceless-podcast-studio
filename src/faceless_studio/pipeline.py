"""From a recording to a folder of finished files."""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import StudioError, artwork
from .captions import Word, to_srt, words_from_srt
from .clean import VOICE_VERSION, Cleaned, clean
from .clips import Clip, parse_clip, pick_clips, sentences, words_between
from .media import SAMPLE_RATE, load_audio
from .notes import write_notes
from .render import Look, clip_scene, full_scene, render
from .speakers import Turn, assign, recognise, through_cuts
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
    speakers: list[str] = field(default_factory=list)  # names, in the order they first speak
    guests: list[Path] = field(default_factory=list)  # their own recordings; names then go audio first, guests after
    guest_delays: list[float] = field(default_factory=list)


def _shift(words: list[Word], seconds: float) -> list[Word]:
    return [Word(w.text, max(0.0, w.start + seconds), max(0.0, w.end + seconds), w.speaker) for w in words]


def _save_words(out: Path, source: dict, lead: float, words: list[Word], names: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = [[w.text, round(w.start, 3), round(w.end, 3), w.speaker] for w in words]
    data = {"source": source, "lead": lead, "names": names, "words": rows}
    (out / "words.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (out / "captions.srt").write_text(to_srt(words, names), encoding="utf-8")


def _load_words(options: Options, voice, lead: float, cleaned: Cleaned | None, names: list[str], progress) -> list[Word]:
    """Captions from, in order: a given SRT, the (maybe corrected) SRT in the output folder, or the audio.

    `voice` holds the speech alone, which starts `lead` seconds into the episode.
    """
    def who_speaks() -> list[Turn]:
        if cleaned and cleaned.turns:
            turns = cleaned.turns
        elif cleaned:
            # Cleaning makes voices sound more alike, so listen to the original.
            turns = through_cuts(recognise(load_audio(options.audio), len(names), progress), cleaned.keeps)
        else:
            turns = recognise(voice, len(names), progress)
        return [Turn(t.start + lead, t.end + lead, t.speaker) for t in turns]

    def label(words: list[Word]) -> list[Word]:
        """Add speakers where they are missing, and drop them from solo episodes."""
        if len(names) < 2:
            return [Word(w.text, w.start, w.end) for w in words]
        if any(w.speaker is None or w.speaker >= len(names) for w in words):
            assign(words, who_speaks())
        return words

    srt, saved = options.out / "captions.srt", options.out / "words.json"
    if options.captions:
        try:
            text = options.captions.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            raise StudioError(f"Could not read the captions file {options.captions}: {error}") from error
        return label(words_from_srt(text, names=names))
    stat = options.audio.stat()
    source = {"size": stat.st_size, "modified": stat.st_mtime_ns, "model": options.model}
    if cleaned:
        source["cleaned"] = VOICE_VERSION
        if options.guests:
            source["guests"] = [[p.stat().st_size, p.stat().st_mtime_ns] for p in options.guests]
            source["delays"] = options.guest_delays
    if not options.fresh and srt.is_file() and saved.is_file():
        try:
            data = json.loads(saved.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
        if data.get("source") == source:
            before = data.get("names", [])
            words = words_from_srt(srt.read_text(encoding="utf-8-sig"), [Word(*w) for w in data["words"]], before)
            if len(before) != len(names):  # someone was added or removed, so tell the voices apart afresh
                words = [Word(w.text, w.start, w.end) for w in words]
            moved = lead - data.get("lead", 0.0)
            if moved:  # the intro music changed; corrections still apply
                words = _shift(words, moved)
            words = label(words)
            if moved or before != names:
                _save_words(options.out, source, lead, words, names)
            return words
    words = _shift(transcribe(voice, options.model, progress), lead)
    words = label(words)
    _save_words(options.out, source, lead, words, names)
    return words


def _names(options: Options) -> list[str]:
    """Everyone's name, filling in any that were not given. Empty for solo episodes."""
    names = [" ".join(n.replace(":", " ").split())[:40] for n in options.speakers]
    names = [n for n in names if n]
    if len(names) > 8:
        raise StudioError("Up to eight speakers are supported.")
    if options.guests:
        people = len(options.guests) + 1
        if len(names) > people:
            raise StudioError(f"There are {len(names)} names but {people} recordings. Give one name per recording.")
        names += [f"Speaker {n + 1}" for n in range(len(names), people)]
    if len({n.lower() for n in names}) < len(names):
        raise StudioError("Two speakers have the same name. Make them different, such as Ali K and Ali R.")
    return names if len(names) > 1 else []


def transcript(words: list[Word], names: list[str] = ()) -> str:
    """Plain text with a new paragraph at long pauses and changes of speaker."""
    paragraphs: list[list[str]] = [[]]
    previous = talking = None
    for sentence in sentences(words):
        speaker = sentence[0].speaker
        if speaker != talking and speaker is not None and speaker < len(names):
            paragraphs.append([f"{names[speaker]}:"])
            talking = speaker
        elif previous and (sentence[0].start - previous > 0.9 and len(paragraphs[-1]) >= 2 or len(paragraphs[-1]) >= 7):
            paragraphs.append([])
        paragraphs[-1].append(" ".join(w.text for w in sentence))
        previous = sentence[-1].end
    return "\n\n".join(" ".join(p) for p in paragraphs if p) + "\n"


def make(options: Options, progress=lambda stage, fraction: None) -> dict:
    """Make everything and return what was written."""
    cover = artwork.open_cover(options.cover) if options.cover else None
    if options.accent:
        accent = options.accent.lstrip("#").upper()
        if not re.fullmatch(r"[0-9A-F]{6}", accent):
            raise StudioError(f"'{options.accent}' is not a colour. Write it like #FF7A45.")
    else:
        accent = artwork.accent_from(cover) if cover else artwork.DEFAULT_ACCENT

    names = _names(options)
    audio, lead, cleaned = options.audio, 0.0, None
    if options.clean or options.intro or options.outro or options.guests:
        cleaned = clean(audio, options.out, options.intro, options.outro, options.title, options.show, progress,
                        options.guests, options.guest_delays)
        audio, lead = cleaned.audio, cleaned.lead
    progress("Reading audio", 0)
    samples = load_audio(audio)
    voice = load_audio(cleaned.voice) if cleaned else samples
    duration = len(samples) / SAMPLE_RATE
    # Check typed clip times before the slow work.
    for text in options.clip_times:
        parse_clip(text, [], duration)
    words = _load_words(options, voice, lead, cleaned, names, progress)
    words = [w for w in words if w.start < duration]
    if options.clip_times:
        chosen = [parse_clip(text, words, duration) for text in options.clip_times]
    else:
        chosen = pick_clips(words, options.clips, duration)

    look = Look(options.title, options.show, cover, accent, tuple(names))
    options.out.mkdir(parents=True, exist_ok=True)
    if options.captions:
        (options.out / "captions.srt").write_text(to_srt(words, names), encoding="utf-8")
        (options.out / "words.json").unlink(missing_ok=True)
    (options.out / "transcript.txt").write_text(transcript(words, names), encoding="utf-8")

    newer = write_notes(options.out, words, duration, options.title, options.show, names)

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
            "newer_notes": newer, "lined_up": cleaned is None or cleaned.lined_up,
            "audio": cleaned and {"before": cleaned.before, "after": cleaned.after}}
