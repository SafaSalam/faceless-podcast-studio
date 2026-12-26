"""Words, caption groups, and the SRT and ASS caption formats."""

import re
from dataclasses import dataclass

from . import StudioError


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: int | None = None  # None in solo episodes


def ends_sentence(text: str) -> bool:
    return text.rstrip("\"')]\u201d\u2019").endswith((".", "?", "!", "\u2026", "\u06d4", "\u061f"))


# Captions read badly when they end on one of these.
_LEADS_ON = {"a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "but", "your", "my", "is", "with", "at"}


def _split_evenly(run: list[Word], max_chars: int, max_words: int) -> list[list[Word]]:
    """Cut one sentence into balanced captions, so none is left with a stray word."""
    sizes = [len(w.text) + 1 for w in run]
    pieces = max(-(-sum(sizes) // max_chars), -(-len(run) // max_words))
    target = sum(sizes) / pieces
    best: list[tuple[float, int]] = [(0.0, 0)]  # cost of the first n words, and where its last caption begins
    for end in range(1, len(run) + 1):
        options = []
        length = 0
        for begin in range(end - 1, max(-1, end - 1 - max_words), -1):
            length += sizes[begin]
            if length - 1 > max_chars and begin < end - 1:
                break
            cost = best[begin][0] + ((length - target) / target) ** 2 + 0.05
            last = run[end - 1].text.lower()
            if end < len(run):
                cost += -0.15 if last.endswith((",", ";", ":")) else 0.2 if last in _LEADS_ON else 0
            options.append((cost, begin))
        best.append(min(options))
    cuts = [len(run)]
    while cuts[-1]:
        cuts.append(best[cuts[-1]][1])
    cuts.reverse()
    return [run[i:j] for i, j in zip(cuts, cuts[1:])]


def group_words(words: list[Word], max_chars: int, max_words: int = 99, max_gap: float = 0.8) -> list[list[Word]]:
    """Split words into captions that never cross a sentence end, a pause or a change of speaker."""
    runs: list[list[Word]] = []
    for word in words:
        if (runs and not ends_sentence(runs[-1][-1].text) and word.start - runs[-1][-1].end <= max_gap
                and word.speaker == runs[-1][-1].speaker):
            runs[-1].append(word)
        else:
            runs.append([word])
    return [group for run in runs for group in _split_evenly(run, max_chars, max_words)]


# SRT

def _srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def to_srt(words: list[Word], names: list[str] = ()) -> str:
    """Captions as SRT, with "Name: " where the speaker changes."""
    blocks, talking = [], None
    for i, g in enumerate(group_words(words, 64), 1):
        speaker = g[0].speaker
        label = f"{names[speaker]}: " if speaker is not None and speaker != talking and speaker < len(names) else ""
        talking = speaker
        text = " ".join(w.text for w in g)
        blocks.append(f"{i}\n{_srt_time(g[0].start)} --> {_srt_time(g[-1].end)}\n{label}{text}\n")
    return "\n".join(blocks)


_TIMES = re.compile(r"(\d+):(\d+):(\d+)[,.](\d{1,3})\s*-->\s*(\d+):(\d+):(\d+)[,.](\d{1,3})")


def parse_srt(text: str) -> list[tuple[float, float, str]]:
    cues = []
    lines = text.lstrip("\ufeff").splitlines()
    timing = [i for i, line in enumerate(lines) if _TIMES.search(line)]
    for n, i in enumerate(timing):
        t = _TIMES.search(lines[i]).groups()
        start, end = (int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000
                      for h, m, s, ms in (t[:4], t[4:]))
        body = lines[i + 1: timing[n + 1] if n + 1 < len(timing) else len(lines)]
        if n + 1 < len(timing) and body and body[-1].strip().isdigit():
            body = body[:-1]  # the next cue's number
        content = re.sub(r"<[^>]+>", "", " ".join(line.strip() for line in body)).strip()
        if end < start:
            raise StudioError(f"Caption {n + 1} ends before it starts.")
        if content:
            cues.append((start, end, content))
    if not cues:
        raise StudioError("No captions were found in the SRT file.")
    return sorted(cues)


def words_from_srt(text: str, known: list[Word] = (), names: list[str] = ()) -> list[Word]:
    """Read captions, keeping known word times wherever the word count still matches.

    Where a caption was reworded, its time is shared out by word length.
    A "Name: " at the start of a caption applies until the next one.
    """
    result: list[Word] = []
    speaker = None
    for start, end, content in parse_srt(text):
        for number, name in enumerate(names):
            if content.lower().startswith(name.lower() + ":"):
                speaker, content = number, content[len(name) + 1:].strip()
                break
        parts = content.split()
        timed = [w for w in known if start - 0.002 <= w.start and w.end <= end + 0.002]
        if len(timed) == len(parts):
            result += [Word(p, w.start, w.end, w.speaker if speaker is None else speaker) for p, w in zip(parts, timed)]
            continue
        weight = sum(len(p) + 1 for p in parts)
        at = start
        for part in parts:
            length = (end - start) * (len(part) + 1) / weight
            result.append(Word(part, at, at + length, speaker))
            at += length
    return result


# ASS, the styled format ffmpeg burns into video

@dataclass
class CaptionStyle:
    width: int
    height: int
    font: str
    size: int
    accent: str  # RRGGBB
    align: int  # numpad position
    margin_left: int
    margin_right: int
    margin_top: int = 0
    centre_y: int | None = None  # overrides margin_top
    max_chars: int = 60
    max_words: int = 99
    upper: bool = False
    outline: float = 0
    speakers: tuple[tuple[str, str], ...] = ()  # name and RRGGBB colour of each


def _ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def _ass_text(text: str) -> str:
    # Braces open style commands and backslashes start escapes in ASS.
    return text.replace("\\", "\u29f5").replace("{", "(").replace("}", ")")


def to_ass(words: list[Word], style: CaptionStyle, duration: float) -> str:
    """Captions with the word being spoken in the accent colour."""
    def bgr(colour: str) -> str:
        return colour[4:6] + colour[2:4] + colour[0:2]

    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {style.width}
PlayResY: {style.height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{style.font},{style.size},&H00FFFFFF,&H00100C08,&H00000000,0,1,{style.outline},0,{style.align},{style.margin_left},{style.margin_right},{style.margin_top},1

[Events]
Format: Layer, Start, End, Style, Text
"""
    where = ""
    if style.centre_y is not None:
        centre_x = (style.margin_left + style.width - style.margin_right) // 2
        where = f"{{\\an5\\pos({centre_x},{style.centre_y})}}"
    events = []
    groups = group_words(words, style.max_chars, style.max_words)
    for n, group in enumerate(groups):
        limit = groups[n + 1][0].start if n + 1 < len(groups) else duration
        finish = min(group[-1].end + 0.6, limit, duration)
        texts = [_ass_text(w.text.upper() if style.upper else w.text) for w in group]
        accent, label, speaker = bgr(style.accent), "", group[0].speaker
        if speaker is not None and speaker < len(style.speakers):
            name, colour = style.speakers[speaker]
            accent = bgr(colour)
            label = f"{{\\fs{round(style.size * 0.55)}\\c&H{accent}&}}{_ass_text(name)}{{\\fs{style.size}\\c&HFFFFFF&}}\\N"
        for i, word in enumerate(group):
            until = group[i + 1].start if i + 1 < len(group) else finish
            if _ass_time(until) == _ass_time(word.start):
                continue
            line = " ".join(f"{{\\c&H{accent}&}}{t}{{\\c&HFFFFFF&}}" if i == j else t for j, t in enumerate(texts))
            events.append(f"Dialogue: 0,{_ass_time(word.start)},{_ass_time(until)},Main,{where}{label}{line}")
    return head + "\n".join(events) + "\n"
