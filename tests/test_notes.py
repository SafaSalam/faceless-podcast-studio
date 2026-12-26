import re

import pytest

from faceless_studio.notes import ai_prompt, chapters, draft, write_notes, _sentences
from test_captions import say

LIGHT = ("Morning light sets the clock in your brain. Bright lamps in the evening confuse that clock. "
         "I walk outside in the morning light before breakfast. The kitchen lamps are dim compared with the sun. ")
COFFEE = ("Caffeine stays in the blood for a long while. My last cup of coffee is at noon. "
          "An evening espresso makes sleep lighter. Drinking less coffee was awful until the caffeine habit faded. ")
WORRY = ("The mind makes lists when the room goes quiet. I write each worry in a notebook beside the bed. "
         "A worry on paper stops circling in the mind. The notebook holds every worry until breakfast. ")
ANNOUNCED = ("Welcome to the show. Today is about sleep and why advice fails. " + LIGHT * 2 + "Now let's talk about coffee. "
             + COFFEE * 2 + "Finally, let's talk about worry, because people ask. " + WORRY * 2 + "Thank you for listening.")
RAMBLING = LIGHT * 2 + COFFEE * 2 + WORRY * 2


def listed(text, each=0.6):
    words = say(text, each=each)
    return chapters(_sentences(words), words[-1].end), words


def test_announced_topics_become_chapters():
    found, words = listed(ANNOUNCED)
    names = [name for _, name in found]
    assert found[0][0] == 0
    assert "Coffee" in names and "Worry" in names
    at = dict((name, start) for start, name in found)["Coffee"]
    spoken = next(w.start for w in words if w.text == "Now")
    assert 0 <= spoken - at < 1


def test_topic_changes_are_found_without_announcements():
    found, words = listed(RAMBLING)
    turns = [next(w.start for w in words if w.text == first) for first in ("Caffeine", "The")]
    turns[1] = next(w.start for w, n in zip(words, words[1:]) if (w.text, n.text) == ("The", "mind"))
    assert all(any(abs(start - turn) < 1 for start, _ in found) for turn in turns)


@pytest.mark.parametrize("text", [ANNOUNCED, RAMBLING, RAMBLING * 6, LIGHT * 20])
def test_chapters_follow_youtube_rules(text):
    found, words = listed(text)
    if not found:
        return
    starts = [at for at, _ in found] + [words[-1].end]
    assert starts[0] == 0 and len(found) >= 3
    assert all(b - a >= 10 for a, b in zip(starts, starts[1:]))
    assert all(name.strip() and "\n" not in name for _, name in found)


def test_short_episode_has_no_chapters():
    assert listed(LIGHT)[0] == []


def test_draft_has_every_part_and_leaves_out_the_goodbye():
    words = say(ANNOUNCED, each=0.6)
    text = draft(words, words[-1].end, show="The Quiet Hour")
    assert text.startswith("TITLE IDEAS") and "\n0:00 Sleep\n" in text
    assert "Today is about sleep" in text and "#TheQuietHour" in text
    assert "listening" not in text and "Welcome" not in text
    assert draft(words, words[-1].end, title="Sleep better").startswith("Sleep better\n")


def test_tiny_and_foreign_recordings_do_not_break():
    assert "#Podcast" in draft(say("This is just a short one about the cat."), 4)
    urdu = say("\u0622\u067e \u06a9\u06cc\u0633\u06d2 \u06c1\u06cc\u06ba\u06d4")
    assert draft(urdu, 4) == ""
    assert "\u06a9\u06cc\u0633\u06d2" in ai_prompt(urdu, 4)


def test_prompt_holds_the_whole_timed_transcript():
    words = say(ANNOUNCED, each=0.6)
    prompt = ai_prompt(words, words[-1].end, "Sleep", "The Quiet Hour")
    body = prompt.split("Transcript:\n")[1]
    assert re.sub(r"\[[\d:]+\] ", "", body).split() == ANNOUNCED.split()
    assert "Podcast: The Quiet Hour" in prompt


def test_edited_notes_are_never_overwritten(tmp_path):
    first, second = say(LIGHT), say(COFFEE)
    notes, new = tmp_path / "show-notes.txt", tmp_path / "show-notes-new.txt"
    assert write_notes(tmp_path, first, 30, "", "") is False
    assert write_notes(tmp_path, second, 30, "", "") is False
    assert "coffee" in notes.read_text().lower()  # an untouched draft is refreshed
    notes.write_text("mine")
    assert write_notes(tmp_path, second, 30, "", "") is False and not new.exists()
    assert write_notes(tmp_path, first, 30, "", "") is True
    assert notes.read_text() == "mine" and "light" in new.read_text().lower()
    notes.write_text(new.read_text())  # accepting the new draft settles it
    assert write_notes(tmp_path, first, 30, "", "") is False and not new.exists()
