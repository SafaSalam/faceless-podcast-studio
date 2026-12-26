"""Drawing the moving waveform and encoding the finished videos."""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import StudioError, artwork
from .captions import CaptionStyle, Word, to_ass
from .media import SAMPLE_RATE, ffmpeg_exe

FPS = 25
HOP = SAMPLE_RATE // FPS
WINDOW = 2048


@dataclass
class Look:
    """What the videos share: branding chosen once per episode."""

    title: str = ""
    show: str = ""
    cover: Image.Image | None = None
    accent: str = artwork.DEFAULT_ACCENT
    speakers: tuple[str, ...] = ()

    def labels(self) -> tuple[tuple[str, str], ...]:
        return tuple(zip(self.speakers, artwork.speaker_colours(self.accent, len(self.speakers))))


@dataclass
class Scene:
    """One laid-out video: a still, where the waveform goes, and the caption style."""

    still: Image.Image
    bars: tuple[int, int, int, int]  # x, y, width, height
    captions: CaptionStyle


def bar_levels(samples: np.ndarray, frames: int, bars: int) -> np.ndarray:
    """Loudness from 0 to 1 per frame and bar, low voices in the middle."""
    half = (bars + 1) // 2
    edges = np.geomspace(90, 5000, half + 1) * WINDOW / SAMPLE_RATE
    lows = np.floor(edges[:-1]).astype(int)
    highs = np.maximum(np.ceil(edges[1:]).astype(int), lows + 1)
    padded = np.concatenate([np.zeros(WINDOW // 2, np.float32), samples.astype(np.float32) / 32768,
                             np.zeros(WINDOW + HOP, np.float32)])
    shape = np.hanning(WINDOW).astype(np.float32)
    levels = np.zeros((frames, half), np.float32)
    for begin in range(0, frames, 2000):
        starts = np.arange(begin, min(begin + 2000, frames)) * HOP
        starts = np.minimum(starts, len(padded) - WINDOW)
        spectrum = np.abs(np.fft.rfft(padded[starts[:, None] + np.arange(WINDOW)] * shape, axis=1))
        for band, (low, high) in enumerate(zip(lows, highs)):
            levels[begin:begin + len(starts), band] = spectrum[:, low:high].mean(axis=1)
    decibels = 20 * np.log10(levels + 1e-6)
    top = np.percentile(decibels, 97, axis=0)
    top = np.maximum(top, top.max() - 35)
    levels = np.clip((decibels - top + 32) / 32, 0, 1) ** 1.6
    for i in range(1, frames):  # rise at once, fall gently
        levels[i] = np.maximum(levels[i], levels[i - 1] * 0.78)
    right = levels[:, : bars // 2 + bars % 2]
    return np.concatenate([right[:, ::-1], right[:, bars % 2:]], axis=1)


def bar_frames(levels: np.ndarray, width: int, height: int):
    """Yield each frame's bars as an anti-aliased grey mask."""
    bars = levels.shape[1]
    pitch = width / bars
    radius = pitch * 0.3
    centres = (np.arange(bars) + 0.5) * pitch
    columns = np.arange(width) + 0.5
    owner = np.minimum((columns / pitch).astype(int), bars - 1)
    offset = np.abs(columns - centres[owner])
    side = np.clip(radius - offset + 0.5, 0, 1)
    cap = radius - np.sqrt(np.maximum(radius ** 2 - offset ** 2, 0))
    rows = np.abs(np.arange(height) + 0.5 - height / 2)[:, None]
    for level in levels:
        reach = radius + level * (height / 2 - radius)
        yield (np.clip(reach[owner] - cap - rows + 0.5, 0, 1) * side * 255).astype(np.uint8).tobytes()


def full_scene(look: Look) -> Scene:
    size = (1920, 1080)
    still = artwork.background(size, look.cover)
    if look.cover:
        artwork.paste_cover(still, look.cover, 140, 220, 640)
    x = 860 if look.cover else 140
    width = size[0] - 140 - x
    below = artwork.draw_heading(still, look.show, look.title, look.accent, x, 220, width, 50 if look.cover else 64, 2)
    top = max(below + 50, 430)
    text = 68 if look.cover else 76
    style = CaptionStyle(*size, "Inter SemiBold", text, look.accent, 7, x, 140, top, 
                         max_chars=(48 if look.speakers else 62) if look.cover else 80, speakers=look.labels())
    return Scene(still, (x, 740, width, 120), style)


def clip_scene(look: Look) -> Scene:
    # Apps cover roughly the bottom fifth and a strip on the right, so keep clear.
    size = (1080, 1920)
    still = artwork.background(size, look.cover)
    below = artwork.draw_heading(still, look.show, look.title, look.accent, 120, 200, 840, 46, 2, centred=True)
    if look.cover:
        artwork.paste_cover(still, look.cover, 270, max(below + 20, 400), 540)
        centre, bars = 1160, (240, 1340, 600, 120)
    else:
        centre, bars = 840, (190, 1160, 700, 180)
    style = CaptionStyle(*size, "Inter ExtraBold", 104, look.accent, 5, 110, 110, centre_y=centre,
                         max_chars=20, max_words=4, upper=True, outline=5, speakers=look.labels())
    return Scene(still, bars, style)


def render(audio: Path, samples: np.ndarray, words: list[Word], scene: Scene, out: Path,
           start: float = 0.0, duration: float | None = None, progress=lambda fraction: None) -> None:
    """Encode one video. `words` are timed from `start`."""
    total = len(samples) / SAMPLE_RATE
    duration = min(duration or total, total - start)
    frames = max(1, round(duration * FPS))
    x, y, width, height = scene.bars
    begin = int(start * SAMPLE_RATE)
    levels = bar_levels(samples[begin: begin + int(duration * SAMPLE_RATE)], frames, width // 18)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        # Running inside this folder keeps awkward paths out of the filter text.
        work = Path(tmp)
        scene.still.save(work / "still.png")
        (work / "captions.ass").write_text(to_ass(words, scene.captions, duration), encoding="utf-8")
        for font in artwork.FONTS.glob("*.otf"):
            shutil.copy(font, work)
        graph = (
            f"[0:v]format=yuv420p,loop=loop=-1:size=1:start=0,setpts=N/{FPS}/TB[still];"
            f"color=c=0x{scene.captions.accent}:s={width}x{height}:r={FPS}[ink];"
            f"[ink][1:v]alphamerge[bars];"
            f"[still][bars]overlay={x}:{y}:shortest=1,ass=captions.ass:fontsdir=.,format=yuv420p[v]"
        )
        command = [
            ffmpeg_exe(), "-v", "error", "-nostdin", "-y",
            "-framerate", str(FPS), "-i", "still.png",
            "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(audio.resolve()),
            "-filter_complex", graph, "-map", "[v]", "-map", "2:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-af", f"afade=t=in:d=0.04,afade=t=out:st={max(0, duration - 0.15):.3f}:d=0.15",
            "-t", f"{duration:.3f}", "-movflags", "+faststart", "video.mp4",
        ]
        with (work / "log.txt").open("w+b") as log:
            process = subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            try:
                for number, frame in enumerate(bar_frames(levels, width, height)):
                    process.stdin.write(frame)
                    if number % FPS == 0:
                        progress(number / frames)
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass  # ffmpeg stopped early; its exit code and log say why
            except BaseException:
                process.kill()
                process.wait()
                raise
            if process.wait():
                log.seek(0)
                raise StudioError("Making the video failed.\n" + log.read().decode(errors="replace").strip()[-800:])
        shutil.move(work / "video.mp4", out)
    progress(1.0)
