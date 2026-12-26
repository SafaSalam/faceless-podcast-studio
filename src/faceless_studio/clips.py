"""Choosing the moments of an episode that work as short clips.

This is a set of simple rules about the words, not an understanding of them:
it favours clips that open on a question or a direct, concrete line.
"""

import re
from dataclasses import dataclass

from . import StudioError
from .captions import Word, ends_sentence

HOOKS = {"nobody", "never", "secret", "problem", "mistake", "truth", "why", "how", "worst", "best", "wrong",
         "stop", "imagine", "actually", "strange", "surprising", "everyone"}
LEANS_BACK = {"and", "but", "so", "because", "it", "that", "this", "they", "he", "she", "then", "also", "or",
              "these", "those", "which"}
HOUSEKEEPING = re.compile(
    r"welcome (back )?to|thank(s| you) for (listening|watching|tuning)|subscribe|next episode|sponsor|see you (in|next)",
    re.IGNORECASE)


@dataclass
class Clip:
    start: float
    end: float
    text: str = ""


def sentences(words: list[Word], max_gap: float = 1.2) -> list[list[Word]]:
    result: list[list[Word]] = []
    for word in words:
        if (result and not ends_sentence(result[-1][-1].text) and word.start - result[-1][-1].end <= max_gap
                and word.speaker == result[-1][-1].speaker):
            result[-1].append(word)
        else:
            result.append([word])
    return result


def _text(sentence: list[Word]) -> str:
    return " ".join(w.text for w in sentence)


def score(window: list[list[Word]], target: float) -> float:
    opening = _text(window[0])
    tokens = re.findall(r"[\w']+", opening.lower())
    length = window[-1][-1].end - window[0][0].start
    points = 0.0
    points += 2.0 if opening.endswith("?") else 0
    points += 1.0 if {"you", "your"} & set(tokens) else 0
    points += min(2, len(HOOKS & set(tokens)))
    points += 0.5 if any(c.isdigit() for c in opening) else 0
    points -= 1.5 if tokens and tokens[0] in LEANS_BACK else 0
    points -= 1.5 if {"first", "second", "third", "other", "another"} & set(tokens[:3]) else 0
    points -= 0.5 if len(tokens) < 3 else 0
    points -= 4.0 * sum(bool(HOUSEKEEPING.search(_text(s))) for s in window)
    points -= 1.5 * abs(length - target) / target
    points += 0.3 * sum(len(s) for s in window) / max(length, 1)  # few long silences
    return points


def pick_clips(words: list[Word], count: int, duration: float, shortest: float = 15, longest: float = 58) -> list[Clip]:
    """The best non-overlapping clips, each made of whole sentences, in episode order."""
    if count <= 0 or not words:
        return []
    parts = sentences(words)
    if duration <= shortest:
        return [Clip(0, duration, _text(parts[0]))]
    options = []
    for i in range(len(parts)):
        for j in range(i, len(parts)):
            length = parts[j][-1].end - parts[i][0].start
            if length > longest:
                break
            if length >= shortest:
                options.append((score(parts[i:j + 1], target=32), i, j))
    options.sort(key=lambda o: (-o[0], o[1]))
    chosen: list[tuple[int, int]] = []
    for _, i, j in options:
        if len(chosen) == count:
            break
        if all(j < a or i > b for a, b in chosen):
            chosen.append((i, j))
    clips = []
    for i, j in sorted(chosen):
        # Leave a breath around the speech without touching the neighbouring words.
        before = parts[i - 1][-1].end if i else 0
        after = parts[j + 1][0].start if j + 1 < len(parts) else duration
        first, last = parts[i][0].start, parts[j][-1].end
        clips.append(Clip(max(first - 0.15, (before + first) / 2, 0), min(last + 0.4, (last + after) / 2, duration), _text(parts[i])))
    return clips


def parse_time(text: str) -> float:
    try:
        numbers = [float(p) for p in text.strip().split(":")]
        if len(numbers) > 3 or any(n < 0 for n in numbers):
            raise ValueError
    except ValueError:
        raise StudioError(f"'{text}' is not a time. Write it like 1:20 or 1:02:30.") from None
    total = 0.0
    for number in numbers:
        total = total * 60 + number
    return total


def parse_clip(text: str, words: list[Word], duration: float) -> Clip:
    start_text, dash, end_text = text.partition("-")
    if not dash:
        raise StudioError(f"'{text}' is not a clip. Write it like 1:20-1:55.")
    start, end = parse_time(start_text), min(parse_time(end_text), duration)
    if end - start < 1:
        raise StudioError(f"The clip {text} is empty or outside the episode ({duration:.0f} seconds long).")
    inside = words_between(words, start, end)
    return Clip(start, end, _text(sentences(inside)[0]) if inside else "")


def words_between(words: list[Word], start: float, end: float) -> list[Word]:
    """Words mostly inside the range, timed from its start."""
    return [Word(w.text, max(0, w.start - start), min(end, w.end) - start, w.speaker)
            for w in words if start <= (w.start + w.end) / 2 < end]
