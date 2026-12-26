"""Still backgrounds: cover art, titles and colours."""

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, UnidentifiedImageError

from . import StudioError

FONTS = Path(__file__).parent / "fonts"
BOLD, SEMI = "Inter-ExtraBold.otf", "Inter-SemiBold.otf"
DEFAULT_ACCENT = "FF7A45"
INK = (15, 27, 36)


def open_cover(path: Path) -> Image.Image:
    try:
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise StudioError(f"Could not open the cover image {path.name}. Use a JPG or PNG.") from error


def accent_from(cover: Image.Image) -> str:
    """The cover's strongest colour, brightened so it reads on a dark background."""
    small = cover.resize((64, 64)).quantize(12).convert("RGB")
    best, best_score = None, 0.0
    for count, rgb in small.getcolors(64 * 64):
        h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
        strength = s * v * (count / 4096) ** 0.3
        if s > 0.35 and v > 0.3 and strength > best_score:
            best, best_score = (h, s, v), strength
    if best is None:
        return DEFAULT_ACCENT
    return _readable(best[0], min(best[1], 0.75), max(best[2], 0.95))


def speaker_colours(accent: str, count: int) -> list[str]:
    """The accent for the first speaker and clearly different colours for the rest."""
    h, s, _ = colorsys.rgb_to_hsv(*(int(accent[i:i + 2], 16) / 255 for i in (0, 2, 4)))
    turns = (0, 0.5, 0.28, 0.72, 0.14, 0.86, 0.4, 0.6)
    return [accent] + [_readable((h + turns[i % len(turns)]) % 1, max(0.5, min(s, 0.7)), 0.95) for i in range(1, count)]


def _readable(h: float, s: float, v: float) -> str:
    # Blues and purples look dark even at full brightness, so wash them out.
    while s > 0.05:
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.52:
            break
        s -= 0.05
    return "".join(f"{round(c * 255):02X}" for c in colorsys.hsv_to_rgb(h, s, v))


def wrap(text: str, font: ImageFont.FreeTypeFont, width: int, lines: int) -> list[str]:
    result: list[str] = []
    for word in text.split():
        if result and font.getlength(f"{result[-1]} {word}") <= width:
            result[-1] += " " + word
        else:
            result.append(word)
    if len(result) > lines:
        result = result[:lines]
        result[-1] += "\u2026"
    for i, line in enumerate(result):
        while font.getlength(line) > width and len(line) > 2:
            line = line.rstrip("\u2026")[:-1] + "\u2026"
        result[i] = line
    return result


def _grain(image: Image.Image) -> Image.Image:
    """Faint noise, which hides the stripes that smooth dark gradients show in video."""
    pixels = np.asarray(image, dtype=np.float32)
    noise = np.random.default_rng(0).normal(0, 1.6, pixels.shape[:2])[:, :, None]
    return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))


def background(size: tuple[int, int], cover: Image.Image | None) -> Image.Image:
    if cover is None:
        glow = Image.radial_gradient("L").resize((size[0] * 2, size[1] * 2))
        glow = ImageOps.invert(glow).crop((size[0] // 2, size[1], size[0] * 3 // 2, size[1] * 2))
        return _grain(Image.composite(Image.new("RGB", size, (34, 57, 72)), Image.new("RGB", size, INK), glow))
    image = ImageOps.fit(cover, (size[0] // 8, size[1] // 8)).filter(ImageFilter.GaussianBlur(14))
    image = ImageEnhance.Brightness(image.resize(size, Image.Resampling.BICUBIC)).enhance(0.5)
    return _grain(Image.blend(image, Image.new("RGB", size, INK), 0.3))


def paste_cover(canvas: Image.Image, cover: Image.Image, x: int, y: int, side: int) -> None:
    art = ImageOps.fit(cover, (side, side), Image.Resampling.LANCZOS)
    mask = Image.new("L", (side * 2, side * 2))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, side * 2 - 1, side * 2 - 1), 56, fill=255)
    canvas.paste(art, (x, y), mask.resize((side, side), Image.Resampling.LANCZOS))


def draw_heading(canvas: Image.Image, show: str, title: str, accent: str, x: int, y: int, width: int,
                 title_size: int, lines: int, centred: bool = False) -> int:
    """Draw the show name over the title; returns the y below them."""
    draw = ImageDraw.Draw(canvas)
    for text, size, file, colour, limit in (
        (show, round(title_size * 0.56), SEMI, f"#{accent}", 1),
        (title, title_size, BOLD, "white", lines),
    ):
        if not text:
            continue
        font = ImageFont.truetype(str(FONTS / file), size)
        for line in wrap(text, font, width, limit):
            left = x + (width - font.getlength(line)) / 2 if centred else x
            draw.text((left, y), line, font=font, fill=colour)
            y += round(size * 1.18)
        y += round(size * 0.3)
    return y
