import pytest

from faceless_studio import StudioError
from faceless_studio.captions import CaptionStyle, Word, group_words, parse_srt, to_ass, to_srt, words_from_srt
from faceless_studio.media import split_points
from faceless_studio.transcribe import tokens_to_words


def say(text, start=0.0, each=0.3):
    return [Word(w, start + i * each, start + i * each + each * 0.8) for i, w in enumerate(text.split())]


def lines(groups):
    return [" ".join(w.text for w in g) for g in groups]


def test_long_sentences_split_without_a_stray_word():
    groups = lines(group_words(say("Welcome to The Quiet Hour, a show about small habits that change big things."), 64))
    assert len(groups) == 2
    assert all(20 < len(g) <= 64 for g in groups)


def test_captions_do_not_cross_sentences_or_pauses():
    words = say("Hello there. How are you") + say("fine thanks", start=9)
    assert lines(group_words(words, 64)) == ["Hello there.", "How are you", "fine thanks"]


def test_limits_hold_and_no_word_is_lost():
    words = say("one two three four five six seven supercalifragilisticexpialidocious eight nine")
    groups = group_words(words, 20, 4)
    assert [w for g in groups for w in g] == words
    assert all(len(g) <= 4 and (len(g) == 1 or len(" ".join(w.text for w in g)) <= 20) for g in groups)


def test_srt_round_trip_keeps_word_times():
    words = say("Have you ever opened your phone to check the time? You are not alone.")
    back = words_from_srt(to_srt(words), words)
    assert back == words


def test_corrected_word_keeps_its_time():
    words = say("felt sillied at first.")
    fixed = words_from_srt(to_srt(words).replace("sillied", "silly"), words)
    assert fixed[1] == Word("silly", words[1].start, words[1].end)


def test_reworded_caption_shares_its_time():
    words = say("one two three.")
    fixed = words_from_srt(to_srt(words).replace("two", "two and"), words)
    assert [w.text for w in fixed] == ["one", "two", "and", "three."]
    assert fixed[0].start == pytest.approx(words[0].start)
    assert fixed[-1].end == pytest.approx(words[-1].end)


def test_srt_variants():
    text = "\ufeff1\r\n00:00:01.5 --> 00:00:02,000\r\n<i>In 2024</i>\r\nyes\r\n\r\n2\r\n01:00:00,000 --> 01:00:01,000\r\n96\r\n"
    assert parse_srt(text) == [(1.5, 2.0, "In 2024 yes"), (3600.0, 3601.0, "96")]


@pytest.mark.parametrize("bad", ["", "hello", "1\n00:00:05,000 --> 00:00:01,000\nbackwards"])
def test_bad_srt_is_explained(bad):
    with pytest.raises(StudioError):
        parse_srt(bad)


def test_ass_highlights_each_word_and_neutralises_commands():
    style = CaptionStyle(1080, 1920, "Inter", 90, "FF7A45", 5, 100, 100, centre_y=900)
    ass = to_ass(say("Hi {\\b1}you"), style, 5)
    events = [line for line in ass.splitlines() if line.startswith("Dialogue")]
    assert len(events) == 2
    assert "{\\c&H457AFF&}Hi" in events[0]
    assert "\\b1" not in ass


def test_tokens_become_words():
    words = tokens_to_words([" W", "el", "come", " to", " ", "Q", "uiet", "."],
                            [0, .2, .3, .5, .7, .8, .9, 1.4], [.2, .1, .1, .2, .1, .1, .2, .3], offset=10)
    assert [w.text for w in words] == ["Welcome", "to", "Quiet."]
    assert words[0].start == 10
    assert words[2].end == pytest.approx(11.1)


def test_long_audio_is_cut_in_silence():
    import numpy as np

    samples = np.random.default_rng(0).integers(-9000, 9000, 16000 * 100).astype("<i2")
    samples[16000 * 38: 16000 * 39] = 0
    points = split_points(samples)
    assert 38 * 16000 < points[1] < 39 * 16000
    assert points[0] == 0 and points[-1] == len(samples) and points == sorted(points)
