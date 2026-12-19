"""라이브 점수 화면 캡처에 번호 표시를 붙인다."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "images" / "scoring-page-plain.png"
DST = ROOT / "docs" / "images" / "scoring-page-callouts.png"
COORDS = ROOT / "docs" / "images" / "marker_coords.json"

NEON = (255, 72, 72, 255)
NEON_GLOW = (255, 72, 72, 72)

FONT_CANDIDATES = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "arial.ttf",
)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def marker_half(draw: ImageDraw.ImageDraw, label: str, font: ImageFont.ImageFont) -> int:
    box = draw.textbbox((0, 0), label, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    return max(11, (max(tw, th) + 8) // 2)


def draw_marker(draw: ImageDraw.ImageDraw, cx: int, cy: int, label: str, font: ImageFont.ImageFont) -> None:
    half = marker_half(draw, label, font)
    draw.ellipse((cx - half - 1, cy - half - 1, cx + half + 1, cy + half + 1), outline=NEON_GLOW, width=1)
    draw.ellipse((cx - half, cy - half, cx + half, cy + half), outline=NEON, width=2)
    draw.text((cx, cy), label, font=font, fill=NEON, anchor="mm")


def main() -> None:
    image = Image.open(SRC).convert("RGBA")
    width, height = image.size
    data = json.loads(COORDS.read_text(encoding="utf-8"))
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font(max(14, int(min(width, height) * 0.018)))
    for marker in data["markers"]:
        cx = int(float(marker["x"]) * width)
        cy = int(float(marker["y"]) * height)
        draw_marker(draw, cx, cy, str(marker["label"]), font)
    out = Image.alpha_composite(image, overlay).convert("RGB")
    DST.parent.mkdir(parents=True, exist_ok=True)
    out.save(DST, format="PNG", optimize=True)
    print(f"Wrote {DST} ({width}x{height})")


if __name__ == "__main__":
    main()
