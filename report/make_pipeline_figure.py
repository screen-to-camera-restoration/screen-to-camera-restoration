# Draws the pipeline-progression figure (Fig. 4) for the final report: one combined photo
# after each stage, with the OCR output and accuracy underneath
# Run from the project root: python report/make_pipeline_figure.py [image_id]
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.perspective import correct_perspective, find_screen_corners
from src.moire import remove_moire
from src.glare import remove_glare
from src.ocr import read_text, accuracy_rate

PHOTO_DIR = ROOT / "data" / "degraded_images_small" / "all"
TEXT_DIR = ROOT / "data" / "ground_truth_text"
OUT_DIR = ROOT / "report" / "figures"
TILE_W, TILE_H, TEXT_H, GAP = 960, 600, 190, 30


def font(bold, size):
    for path in ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
                 str(ROOT / "fonts" / "LiberationSans-Regular.ttf")]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def mono(size):
    for path in ["C:/Windows/Fonts/consola.ttf", str(ROOT / "fonts" / "LiberationMono-Regular.ttf")]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def tile(image, title, ocr_text, accuracy):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(TILE_W / image.shape[1], TILE_H / image.shape[0])
    resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    canvas = Image.new("RGB", (TILE_W, TILE_H + TEXT_H), "white")
    canvas.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)),
                 ((TILE_W - resized.shape[1]) // 2, (TILE_H - resized.shape[0]) // 2))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, TILE_W - 1, TILE_H - 1], outline="#999999", width=2)
    draw.text((TILE_W / 2, TILE_H + 40), title, font=font(True, 46), fill="black", anchor="mm")
    # Long garbage reads are cut with an ellipsis so they stay inside the tile
    shown_text = ocr_text or "(nothing)"
    while draw.textlength(f'OCR: "{shown_text}"', font=mono(40)) > TILE_W - 40:
        shown_text = shown_text[:-2] + "…"
    draw.text((TILE_W / 2, TILE_H + 100), f'OCR: "{shown_text}"', font=mono(40), fill="black", anchor="mm")
    colour = "#1a7f1a" if accuracy >= 0.99 else ("#b00000" if accuracy == 0 else "#b36b00")
    draw.text((TILE_W / 2, TILE_H + 155), f"Accuracy {accuracy:.2f}", font=font(True, 42), fill=colour, anchor="mm")
    return canvas


def figure(image_id):
    photo = next(PHOTO_DIR.glob(f"{image_id}*.jpg"))
    truth = (TEXT_DIR / f"{image_id}.txt").read_text().strip()
    raw = cv2.imread(str(photo))

    outlined = raw.copy()
    corners = find_screen_corners(raw, "contour")
    if corners is not None:
        cv2.polylines(outlined, [np.round(corners).astype(np.int32)], True, (0, 170, 0), 4, cv2.LINE_AA)

    rectified = correct_perspective(raw, "contour")
    no_moire = remove_moire(rectified, "bilateral")
    no_glare = remove_glare(no_moire, "homomorphic")

    stages = [
        (raw, outlined, "(a) Input photograph"),
        (rectified, rectified, "(b) After perspective correction"),
        (no_moire, no_moire, "(c) After moiré removal"),
        (no_glare, no_glare, "(d) After glare removal"),
    ]
    tiles = []
    for processed, shown, title in stages:
        text = read_text(processed)
        tiles.append(tile(shown, title, text, accuracy_rate(truth, text)))

    width = 2 * TILE_W + GAP
    height = 2 * (TILE_H + TEXT_H) + GAP + 90
    sheet = Image.new("RGB", (width, height), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 2) * (TILE_W + GAP), (i // 2) * (TILE_H + TEXT_H + GAP)))
    ImageDraw.Draw(sheet).text((width / 2, height - 45), f'Ground truth: "{truth}"', font=mono(46), fill="black", anchor="mm")
    return sheet


if __name__ == "__main__":
    image_id = sys.argv[1] if len(sys.argv) > 1 else "0054"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"fig_pipeline_progression_{image_id}.png"
    figure(image_id).save(out)
    print(f"Saved {out}")
