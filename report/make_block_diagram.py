# Draws the combined-pipeline block diagram (Fig. 3) for the final report
# Run from the project root: python report/make_block_diagram.py
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "report" / "figures"


def font(bold, size):
    candidates = ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
                  str(ROOT / "fonts" / "LiberationSans-Regular.ttf")]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# (title, detail lines, fill colour)
STAGES = [
    ("Degraded photo", ["moiré + glare", "+ perspective skew"], "#eeeeee"),
    ("1. Perspective", ["Contour detection", "16:10 homography"], "#d6e6f5"),
    ("2. Moiré", ["Grayscale", "Bilateral filter"], "#dcefd9"),
    ("3. Glare", ["Resize to 1024×640", "Homomorphic filter"], "#fbe3cf"),
    ("OCR", ["Tesseract", "Accuracy = 1 − CER"], "#eeeeee"),
]
BOX_W, BOX_H, GAP = 520, 300, 130
TITLE, DETAIL = font(True, 52), font(False, 40)


def draw_box(draw, x, y, title, lines, fill):
    draw.rounded_rectangle([x, y, x + BOX_W, y + BOX_H], radius=28, fill=fill, outline="black", width=5)
    # Fixed line heights centred with anchor "mm" so every box's text sits at the same height
    rows = [(title, TITLE, 80)] + [(line, DETAIL, 62) for line in lines]
    cy = y + (BOX_H - sum(h for _, _, h in rows)) / 2
    for text, f, h in rows:
        draw.text((x + BOX_W / 2, cy + h / 2), text, font=f, fill="black", anchor="mm")
        cy += h


def arrow(draw, start, end):
    (x1, y1), (x2, y2) = start, end
    draw.line([start, end], fill="black", width=7)
    if x1 == x2:  # Vertical arrow pointing down
        draw.polygon([(x2 - 22, y2 - 34), (x2 + 22, y2 - 34), (x2, y2)], fill="black")
    else:         # Horizontal arrow pointing right
        draw.polygon([(x2 - 34, y2 - 22), (x2 - 34, y2 + 22), (x2, y2)], fill="black")


def horizontal():
    pad = 40
    image = Image.new("RGB", (pad * 2 + len(STAGES) * BOX_W + (len(STAGES) - 1) * GAP, pad * 2 + BOX_H), "white")
    draw = ImageDraw.Draw(image)
    for i, (title, lines, fill) in enumerate(STAGES):
        x = pad + i * (BOX_W + GAP)
        draw_box(draw, x, pad, title, lines, fill)
        if i:
            arrow(draw, (x - GAP + 8, pad + BOX_H // 2), (x - 8, pad + BOX_H // 2))
    return image


def vertical():
    pad, gap = 40, 90
    image = Image.new("RGB", (pad * 2 + BOX_W, pad * 2 + len(STAGES) * BOX_H + (len(STAGES) - 1) * gap), "white")
    draw = ImageDraw.Draw(image)
    for i, (title, lines, fill) in enumerate(STAGES):
        y = pad + i * (BOX_H + gap)
        draw_box(draw, pad, y, title, lines, fill)
        if i:
            arrow(draw, (pad + BOX_W // 2, y - gap + 8), (pad + BOX_W // 2, y - 8))
    return image


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    horizontal().save(OUT_DIR / "fig_block_diagram_wide.png")
    vertical().save(OUT_DIR / "fig_block_diagram_tall.png")
    print(f"Saved block diagrams to {OUT_DIR}")
