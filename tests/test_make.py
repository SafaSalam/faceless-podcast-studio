"""Whole runs with real ffmpeg; only speech recognition is replaced."""

import subprocess
import wave

import numpy as np
import pytest
from PIL import Image

from faceless_studio import StudioError, artwork, pipeline
from faceless_studio.media import ffmpeg_exe
from faceless_studio.pipeline import Options, make
from faceless_studio.render import bar_levels
from test_captions import say


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "it's my, [first] episode.wav"  # characters ffmpeg filters treat specially
    t = np.arange(16000 * 4) / 16000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.sin(t * 2 * np.pi * 220) * 9000).astype("<i2").tobytes())
    return path


@pytest.fixture
def heard(monkeypatch):
    calls = []

    def fake(samples, model, progress):
        calls.append(model)
        return say("This one is sillied. Really.")

    monkeypatch.setattr(pipeline, "transcribe", fake)
    return calls


def frame(video, at):
    raw = subprocess.run([ffmpeg_exe(), "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    import io
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(int)


def test_makes_both_shapes_with_captions_and_waveform(recording, heard, tmp_path):
    cover = tmp_path / "cover.png"
    Image.new("RGB", (300, 200), (220, 40, 40)).save(cover)
    out = tmp_path / "out"
    result = make(Options(recording, out, "A title", "A show", cover, clip_times=["0:00-0:03"]))
    full, clip = frame(out / "full.mp4", 0.5), frame(out / "clip-1.mp4", 0.5)
    assert full.shape == (1080, 1920, 3) and clip.shape == (1920, 1080, 3)
    assert (full[430:700, 860:1780].min(axis=2) > 230).sum() > 500  # white caption text
    assert (clip[1000:1320].min(axis=2) > 230).sum() > 500
    silent = frame(out / "full.mp4", 3.5)
    assert (silent[430:700, 860:1780].min(axis=2) > 230).sum() == 0  # and gone after the speech
    assert result["clips"][0]["end"] == 3
    assert "This one is sillied." in (out / "transcript.txt").read_text()


def test_corrected_captions_are_used_without_listening_again(recording, heard, tmp_path):
    out = tmp_path / "out"
    options = Options(recording, out, clips=0, full=False)
    make(options)
    srt = out / "captions.srt"
    srt.write_text(srt.read_text().replace("sillied", "silly"))
    make(options)
    assert len(heard) == 1
    assert "silly" in (out / "transcript.txt").read_text() and "silly" in srt.read_text()
    options.fresh = True
    make(options)
    assert len(heard) == 2 and "sillied" in srt.read_text()


def test_own_captions_need_no_speech_model(recording, heard, tmp_path):
    srt = tmp_path / "urdu.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n\u0622\u067e \u06a9\u06cc\u0633\u06d2 \u06c1\u06cc\u06ba\n", encoding="utf-8")
    make(Options(recording, tmp_path / "out", clips=1, full=False, captions=srt))
    assert heard == [] and (tmp_path / "out" / "clip-1.mp4").is_file()


def test_bad_inputs_are_explained(recording, heard, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("not audio")
    for options in (Options(tmp_path / "missing.mp3", tmp_path / "o"), Options(text, tmp_path / "o"),
                    Options(recording, tmp_path / "o", cover=text), Options(recording, tmp_path / "o", accent="red"),
                    Options(recording, tmp_path / "o", clip_times=["9:00-9:30"])):
        with pytest.raises(StudioError):
            make(options)
    assert heard == []


def test_waveform_moves_with_the_voice():
    voice = np.random.default_rng(0).integers(-9000, 9000, 16000).astype("<i2")
    levels = bar_levels(np.concatenate([np.zeros(16000, "<i2"), voice]), 50, 33)
    assert levels.shape == (50, 33)
    assert levels[:20].max() < 0.05 < 0.4 < levels[30:].mean()
    assert np.allclose(levels, levels[:, ::-1])


def test_accent_comes_from_the_cover_and_stays_readable():
    accent = artwork.accent_from(Image.new("RGB", (50, 50), (20, 20, 160)))
    r, g, b = (int(accent[i:i + 2], 16) for i in (0, 2, 4))
    assert b > r and 0.2126 * r + 0.7152 * g + 0.0722 * b > 125
    assert artwork.accent_from(Image.new("RGB", (50, 50), (90, 90, 90))) == artwork.DEFAULT_ACCENT
