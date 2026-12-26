"""Cleaning with real ffmpeg; only the noise removal model is replaced."""

import wave

import numpy as np
import pytest

from faceless_studio import StudioError, clean as cleaning, pipeline
from faceless_studio.clean import RATE, clean, measure, shorten_pauses
from faceless_studio.media import load_audio
from faceless_studio.pipeline import Options, make
from test_captions import say


def tone(seconds, level, hz=300):
    return (np.sin(np.arange(int(RATE * seconds)) / RATE * 2 * np.pi * hz) * level).astype(np.int16)


def quiet(seconds):
    return np.zeros(int(RATE * seconds), np.int16)


def save(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return path


@pytest.fixture
def runs(monkeypatch):
    calls = []
    monkeypatch.setattr(cleaning, "denoise", lambda samples, progress: calls.append(1) or samples)
    return calls


@pytest.fixture
def recording(tmp_path):
    return save(tmp_path / "raw.wav", np.concatenate([quiet(2), tone(2, 9000), quiet(3), tone(2, 1500), quiet(2)]))


def test_long_pauses_shrink_and_short_ones_stay():
    speech = np.concatenate([quiet(2), tone(1, 9000), quiet(0.5), tone(1, 9000), quiet(4), tone(1, 9000), quiet(3)])
    result = shorten_pauses(speech)
    assert len(result) / RATE == pytest.approx(0.35 + 1 + 0.5 + 1 + 0.7 + 1 + 0.35, abs=0.1)
    assert (np.abs(result) > 3000).sum() == pytest.approx((np.abs(speech) > 3000).sum(), rel=0.001)  # nothing spoken lost


def test_soft_word_endings_are_not_cut():
    speech = np.concatenate([tone(1, 12000), tone(0.4, 400), quiet(2), tone(1, 12000)])
    result = shorten_pauses(speech)
    assert (np.abs(result) > 200).sum() == pytest.approx((np.abs(speech) > 200).sum(), rel=0.001)


def test_silence_survives_untouched():
    assert len(shorten_pauses(quiet(3))) == 3 * RATE


def test_volume_is_evened_and_set_for_podcasts(recording, runs, tmp_path):
    done = clean(recording, tmp_path / "out")
    assert float(measure(done.audio)["input_i"]) == pytest.approx(-16, abs=1.5)
    assert float(measure(done.audio)["input_tp"]) <= -0.9
    voice = load_audio(done.voice).astype(float)
    loud, soft = voice[16000: 32000].std(), voice[-32000:-16000].std()
    assert loud / soft < 3  # the two halves started 6 times apart
    assert done.before == 11 and done.after < 6


def test_music_plays_before_and_after_the_voice(recording, runs, tmp_path):
    music = save(tmp_path / "music.wav", tone(30, 6000, 1000))
    done = clean(recording, tmp_path / "out", music, music)
    assert done.lead == 5
    finished = load_audio(done.audio)
    assert len(finished) / 16000 == pytest.approx(5 + done.after - 1.5 + 14, abs=0.1)

    def heard(at, hz):
        part = finished[int(at * 16000): int(at * 16000) + 8000].astype(float)
        return np.abs(np.fft.rfft(part))[round(hz / 2)] / 4000
    assert heard(2, 1000) > 1000 > 100 > heard(2, 300)
    assert heard(6, 300) > heard(6, 1000)
    assert heard(5 + done.after + 4, 1000) > 1000
    assert len(runs) == 1
    clean(recording, tmp_path / "out", None, music)
    assert len(runs) == 1  # only the mix was redone


def test_short_jingle_plays_whole(recording, runs, tmp_path):
    jingle = save(tmp_path / "jingle.wav", tone(3, 6000, 1000))
    assert clean(recording, tmp_path / "out", jingle).lead == 2.5


def test_captions_follow_the_music_and_keep_corrections(recording, runs, tmp_path, monkeypatch):
    heard = []
    monkeypatch.setattr(pipeline, "transcribe", lambda *a: heard.append(1) or say("felt sillied at first."))
    options = Options(recording, tmp_path / "out", clips=0, full=False, clean=True)
    make(options)
    srt = tmp_path / "out" / "captions.srt"
    assert srt.read_text().startswith("1\n00:00:00,000")
    srt.write_text(srt.read_text().replace("sillied", "silly"))
    options.intro = save(tmp_path / "music.wav", tone(30, 6000))
    make(options)
    assert srt.read_text().startswith("1\n00:00:05,000") and "silly" in srt.read_text()
    options.intro = None
    make(options)
    assert srt.read_text().startswith("1\n00:00:00,000") and "silly" in srt.read_text()
    assert heard == [1]


def test_problems_are_explained(recording, runs, tmp_path):
    silent = save(tmp_path / "silent.wav", quiet(3))
    with pytest.raises(StudioError):
        clean(recording, tmp_path / "out", silent)
    with pytest.raises(StudioError):
        clean(silent, tmp_path / "o2")
    with pytest.raises(StudioError):
        clean(tmp_path / "missing.wav", tmp_path / "out")
    mine = save(tmp_path / "episode.mp3", tone(2, 5000))
    with pytest.raises(StudioError):
        clean(mine, tmp_path)
