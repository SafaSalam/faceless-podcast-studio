import pytest

from faceless_studio import StudioError
from faceless_studio.clips import parse_clip, parse_time, pick_clips, words_between
from test_captions import say

FILLER = "The weather in the valley stayed calm through that long week and people walked slowly home."
EPISODE = " ".join(["Welcome to the show."] + [FILLER] * 5 + ["Why do you keep checking your phone?"] + [FILLER] * 8
                   + ["Thank you for listening and see you in the next episode."])


def test_clips_open_on_a_hook_and_hold_whole_sentences():
    words = say(EPISODE)
    clips = pick_clips(words, 2, words[-1].end + 1)
    assert any(c.text.startswith("Why do you") for c in clips)
    for clip in clips:
        inside = words_between(words, clip.start, clip.end)
        assert inside[0].text[0].isupper() and inside[-1].text[-1] in ".?"
        assert 15 <= clip.end - clip.start <= 60


def test_clips_do_not_overlap_and_skip_the_goodbye():
    words = say(EPISODE)
    clips = pick_clips(words, 2, words[-1].end + 1)
    assert clips[0].end <= clips[1].start
    assert "listening" not in " ".join(w.text for c in clips for w in words_between(words, c.start, c.end))


def test_short_recording_is_one_clip():
    words = say("Just a quick thought.")
    assert [(c.start, c.end) for c in pick_clips(words, 3, 4.0)] == [(0, 4.0)]
    assert pick_clips(words, 0, 4.0) == []


def test_times():
    assert parse_time("1:20") == 80
    assert parse_time("1:02:30.5") == 3750.5
    clip = parse_clip("0:01-0:03", say("a b c d e f g h i j k"), 60)
    assert (clip.start, clip.end) == (1, 3)


@pytest.mark.parametrize("bad", ["1:20", "a-b", "0:30-0:10", "5:00-6:00", "-1:20"])
def test_bad_clip_times_are_explained(bad):
    with pytest.raises(StudioError):
        parse_clip(bad, [], 60)
