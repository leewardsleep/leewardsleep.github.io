"""Thumbnail: a brightened frame of the video's own scene with two short lines
and a badge. Thumbnails are seen in a lit room while browsing, so unlike the
video they are allowed to be bright."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"


def _font(name, size):
    for p in (FONTS / name, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")):
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _fit(draw, text, name, size, max_w):
    while size > 24:
        f = _font(name, size)
        if draw.textlength(text, font=f) <= max_w:
            return f
        size -= 4
    return _font(name, size)


def make_thumbnail(base, lines, out_path, warm=True):
    """base: HxWx3 uint8 frame; lines: {"top": str, "bottom": str, "badge": str}."""
    W, H = 1280, 720
    img = Image.fromarray(base).resize((W, H), Image.LANCZOS).convert("RGB")
    # soft shade on the left so the words read on any phone
    shade = np.linspace(0.62, 0.0, W)[None, :, None] * np.ones((H, 1, 1))
    arr = np.asarray(img, np.float32) * (1 - shade)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    ink = (255, 228, 196) if warm else (222, 232, 252)
    accent = (255, 170, 90) if warm else (150, 190, 255)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x, max_w = 64, int(W * 0.62)
    f1 = _fit(d, lines["top"], "Inter-Bold.otf", 104, max_w)
    f2 = _fit(d, lines["bottom"], "Inter-Bold.otf", 76, max_w)
    fb = _font("Inter-SemiBold.otf", 32)
    y = 200
    d.text((x, y), lines["top"], font=f1, fill=ink + (255,))
    y += f1.size + 18
    d.text((x, y), lines["bottom"], font=f2, fill=accent + (255,))
    y += f2.size + 44
    bw = d.textlength(lines["badge"], font=fb)
    d.rounded_rectangle((x, y, x + bw + 40, y + 56), radius=28, fill=(0, 0, 0, 150), outline=ink + (120,), width=2)
    d.text((x + 20, y + 10), lines["badge"], font=fb, fill=ink + (255,))

    glow = layer.filter(ImageFilter.GaussianBlur(10))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow.putalpha(glow.getchannel("A").point(lambda a: int(a * 0.8)))
    out = img.convert("RGBA")
    out.alpha_composite(shadow)
    out.alpha_composite(layer)
    out_path = Path(out_path)
    out.convert("RGB").save(out_path, "JPEG", quality=90, optimize=True)
    return out_path
