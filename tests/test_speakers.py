import numpy as np
import pytest

from faceless_studio import StudioError, clean as cleaning, pipeline
from faceless_studio.artwork import speaker_colours
from faceless_studio.captions import Word
from faceless_studio.pipeline import Options, make, transcript
from faceless_studio.speakers import Turn, assign, combine, find_delay, line_up, through_cuts, turns_from_frames
from test_captions import say
from test_clean import save

RATE = 16000


def voice(seconds, spells, seed, level=6000):
    """Speech-like noise that is only loud during the given (start, end) spells."""
    noise = np.random.default_rng(seed).normal(0, level, int(RATE * seconds))
    noise = np.convolve(noise, np.ones(4) / 4, "same")
    on = np.zeros(len(noise))
    for a, b in spells:
        on[int(a * RATE): int(b * RATE)] = 1
    wobble = 0.6 + 0.4 * np.sin(np.arange(len(noise)) / RATE * 2 * np.pi * 4)
    return (noise * on * wobble).astype(np.int16)


HOST, GUEST = [(1, 6), (12, 18), (25, 30)], [(6.5, 11.5), (18.5, 24)]


def test_phones_in_one_room_are_lined_up_by_sound():
    host, guest = voice(32, HOST, 1), voice(32, GUEST, 2)
    mine = (host + 0.15 * guest).astype(np.int16)
    theirs = (0.3 * guest + 0.05 * host).astype(np.int16)[int(3.3 * RATE):]
    assert find_delay(mine, theirs) == pytest.approx(3.3, abs=0.02)
    assert find_delay(theirs, mine) == pytest.approx(-3.3, abs=0.02)


def test_call_recordings_without_shared_sound_are_not_guessed():
    assert find_delay(voice(32, HOST, 1), voice(32, GUEST, 2)) is None


def test_line_up_pads_both_ends():
    a, b = line_up([np.ones(10, np.int16), np.ones(10, np.int16)], [0, -3], 1)
    assert len(a) == len(b) == 13
    assert a[:3].tolist() == [0, 0, 0] and b[-3:].tolist() == [0, 0, 0]


@pytest.mark.parametrize("bleed", [0.0, 0.2])
def test_mix_is_even_and_knows_who_speaks(bleed):
    host, guest = voice(32, HOST, 1, 9000), voice(32, GUEST, 2, 1500)
    tracks = [(host + bleed * guest).astype(np.int16), (guest + bleed * 0.17 * host).astype(np.int16)]
    mixed, speaker = combine(tracks, RATE, shared_room=bleed > 0)
    assert mixed[2 * RATE: 5 * RATE].std() / mixed[7 * RATE: 11 * RATE].std() == pytest.approx(1, abs=0.35)
    for spells, who in ((HOST, 0), (GUEST, 1)):
        for a, b in spells:
            assert (speaker[int(a * 50) + 10: int(b * 50) - 10] == who).mean() > 0.95
    assert speaker[-50] == -1


def test_turns_follow_the_pause_cuts():
    turns = through_cuts([Turn(0, 4, 0), Turn(6, 9, 1)], [(0, 150), (300, 500)])
    assert [(t.start, t.end, t.speaker) for t in turns] == [(0, 3, 0), (3, 6, 1)]
    assert turns_from_frames(np.array([-1, 0, 0, 1, -1])) == [Turn(0.02, 0.06, 0), Turn(0.06, 0.08, 1)]


def test_words_get_speakers_and_sentences_stay_whole():
    words = say("I was there on the first day. Really?", each=0.5)
    # The change is heard one word late.
    assign(words, [Turn(0, 3.0, 0), Turn(3.0, 9, 1)])
    assert [w.speaker for w in words] == [0] * 7 + [1]
    assign(words, [])
    assert words[0].speaker == 0


def test_transcript_names_speakers():
    words = say("Hello there. Hi.")
    words[2] = Word("Hi.", words[2].start, words[2].end, 1)
    words[0].speaker = words[1].speaker = 0
    assert transcript(words, ["Sana", "Ali"]) == "Sana: Hello there.\n\nAli: Hi.\n"


def test_each_speaker_gets_a_different_colour():
    colours = speaker_colours("FF7A45", 4)
    assert colours[0] == "FF7A45" and len(set(colours)) == 4


@pytest.fixture
def setup(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cleaning, "denoise", lambda samples, progress: samples)
    monkeypatch.setattr(pipeline, "transcribe", lambda *a: calls.append("words") or say("How are you? Finne thanks.", each=0.5))
    monkeypatch.setattr(pipeline, "recognise", lambda v, n, p: calls.append("voices") or [Turn(0, 1.5, 0), Turn(1.5, 9, 1)])
    tone = np.repeat(voice(8, [(0, 8)], 3), 3)
    return Options(save(tmp_path / "a.wav", tone), tmp_path / "out", clips=0, full=False), calls, tmp_path


def test_names_can_be_added_and_changed_without_losing_corrections(setup):
    options, calls, tmp = setup
    make(options)
    srt = tmp / "out" / "captions.srt"
    assert ":" not in srt.read_text().replace("00:", "") and calls == ["words"]
    srt.write_text(srt.read_text().replace("Finne", "Fine"))
    options.speakers = ["Ali", "Sana"]
    make(options)
    assert "Ali: How are you?" in srt.read_text() and "Sana: Fine thanks." in srt.read_text()
    options.speakers = ["Sana", "Ali"]
    make(options)
    assert "Sana: How are you?" in srt.read_text() and "Ali: Fine thanks." in srt.read_text()
    assert calls == ["words", "voices"]
    assert "Ali: Fine thanks." in (tmp / "out" / "transcript.txt").read_text()
    options.speakers = []
    make(options)
    assert "Ali" not in srt.read_text() and "Fine" in srt.read_text()


def test_guest_recording_is_mixed_in_and_named(setup):
    options, calls, tmp = setup
    options.audio = save(tmp / "host.wav", np.repeat(voice(4, [(0, 1.5)], 1), 3))
    options.guests = [save(tmp / "guest.wav", np.repeat(voice(4, [(1.6, 4)], 2), 3))]
    options.speakers = ["Sana"]
    result = make(options)
    text = (tmp / "out" / "captions.srt").read_text()
    assert "Sana: How are you?" in text and "Speaker 2: Finne thanks." in text
    assert result["lined_up"] is False and "voices" not in calls
    options.guest_delays = [0.0]
    assert make(options)["lined_up"] is True


def test_name_problems_are_explained(setup):
    options, _, tmp = setup
    options.speakers = ["Ali", "ali"]
    with pytest.raises(StudioError):
        make(options)
    options.speakers, options.guests = [], [tmp / "missing.wav"]
    with pytest.raises(StudioError):
        make(options)
