# Generates the perspective-skew figures for the final report (saved to report/figures/)
# Run from the project root: python report/make_perspective_figures.py
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import src.perspective as P

PHOTO_DIR = ROOT / "data" / "degraded_images_small" / "perspective"
OUT_DIR = ROOT / "report" / "figures"
TILE_W, TILE_H = 960, 600     # Every panel is fit into a box this size
LABEL_H = 70                  # White strip under each panel for its caption
GREEN, RED, BLUE, ORANGE, YELLOW = (0, 170, 0), (0, 0, 230), (220, 120, 0), (0, 140, 255), (0, 220, 255)


def load(image_id):
    return cv2.imread(str(next(PHOTO_DIR.glob(f"{image_id}*.jpg"))))


def panel(image, label):
    """Fit an image into a fixed-size white tile with a caption underneath."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = min(TILE_W / image.shape[1], TILE_H / image.shape[0])
    resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    tile = np.full((TILE_H + LABEL_H, TILE_W, 3), 255, np.uint8)
    y, x = (TILE_H - resized.shape[0]) // 2, (TILE_W - resized.shape[1]) // 2
    tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    (text_w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.25, 2)
    cv2.putText(tile, label, ((TILE_W - text_w) // 2, TILE_H + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2, cv2.LINE_AA)
    return tile


def grid(tiles, cols):
    gap = 20
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        spaced = [row[0]] + [t for tile in row[1:] for t in (np.full((tile.shape[0], gap, 3), 255, np.uint8), tile)]
        rows.append(np.hstack(spaced))
    spaced_rows = [rows[0]] + [r for row in rows[1:] for r in (np.full((gap, row.shape[1], 3), 255, np.uint8), row)]
    return np.vstack(spaced_rows)


def draw_quad(image, corners, color, thickness):
    out = image.copy()
    cv2.polylines(out, [np.round(corners).astype(np.int32)], True, color, thickness, cv2.LINE_AA)
    for x, y in np.round(corners).astype(int):
        cv2.circle(out, (x, y), thickness * 2 + 2, color, -1, cv2.LINE_AA)
    return out


def draw_line(image, rho, theta, color, thickness):
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    length = 4 * max(image.shape)
    p1 = (int(x0 - length * b), int(y0 + length * a))
    p2 = (int(x0 + length * b), int(y0 - length * a))
    cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)


def faded(image):
    """Washed-out grayscale copy so coloured overlays stand out."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor((gray * 0.6 + 100).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def hough_stages(image):
    """Re-run the Hough method's steps (same code path as src/perspective.py) and keep the intermediates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    shape = edges.shape
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.15 * min(shape)))[:, 0, :]
    reference = lines[0, 1]
    gaps = np.array([P._orientation_gap(t, reference) for t in lines[:, 1]])
    family_a = P._line_family(lines[gaps < np.pi / 4], reference, shape)
    family_b = P._line_family(lines[gaps >= np.pi / 4], reference + np.pi / 2, shape)

    # Find every candidate that passes all of the method's acceptance tests
    support_map = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    _, bright_mask = cv2.threshold(blurred, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = shape
    margin = 0.25 * max(shape)
    accepted = []
    for i, s1 in enumerate(family_a):
        for s3 in family_a[i + 1:]:
            for j, s2 in enumerate(family_b):
                for s4 in family_b[j + 1:]:
                    c = [P._intersect(s1, s2), P._intersect(s2, s3), P._intersect(s3, s4), P._intersect(s4, s1)]
                    if any(x is None for x in c):
                        continue
                    c = np.array(c, np.float32)
                    if c[:, 0].min() < -margin or c[:, 0].max() > w + margin or c[:, 1].min() < -margin or c[:, 1].max() > h + margin:
                        continue
                    area = cv2.contourArea(c)
                    if area < 0.10 * h * w or not cv2.isContourConvex(c):
                        continue
                    sides = [(c[k], c[(k + 1) % 4]) for k in range(4)]
                    sup = [P._side_support(support_map, *s) for s in sides]
                    if any(s is None or s < P._MIN_SIDE_SUPPORT for s in sup):
                        continue
                    centroid = c.mean(axis=0)
                    br = [P._side_bright_inside(blurred, *s, centroid) for s in sides]
                    if any(b is not None and b < P._MIN_BRIGHT_INSIDE for b in br):
                        continue
                    interior = np.zeros(shape, np.uint8)
                    cv2.fillConvexPoly(interior, c.round().astype(np.int32), 1)
                    if bright_mask[interior == 1].mean() < P._MIN_BRIGHT_AREA:
                        continue
                    accepted.append(c)
    return edges, family_a, family_b, accepted


def contour_figure(image_id):
    image = load(image_id)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    canny = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    closed = P._edge_map(image)
    corners = P.find_screen_corners(image, "contour")
    tiles = [
        panel(image, "(a) Input photograph"),
        panel(255 - canny, "(b) Canny edges"),
        panel(255 - closed, "(c) After morphological closing"),
        panel(draw_quad(image, corners, GREEN, 4), "(d) Largest convex quadrilateral"),
        panel(P.correct_perspective(image, "contour"), "(e) Rectified 16:10 output"),
    ]
    # Put the rectified output on its own centred row so it is shown large
    top = grid(tiles[:4], 2)
    bottom = np.full((tiles[4].shape[0] + 20, top.shape[1], 3), 255, np.uint8)
    x = (top.shape[1] - tiles[4].shape[1]) // 2
    bottom[20:, x:x + tiles[4].shape[1]] = tiles[4]
    return np.vstack([top, bottom])


def hough_figure(image_id):
    image = load(image_id)
    edges, family_a, family_b, accepted = hough_stages(image)
    lines_img = faded(image)
    for rho, theta, _ in family_a:
        draw_line(lines_img, rho, theta, BLUE, 2)
    for rho, theta, _ in family_b:
        draw_line(lines_img, rho, theta, ORANGE, 2)
    candidates = faded(image)
    for c in accepted:
        cv2.polylines(candidates, [np.round(c).astype(np.int32)], True, YELLOW, 2, cv2.LINE_AA)
    best = P.find_screen_corners(image, "hough")
    tiles = [
        panel(255 - edges, "(a) Canny edges (not closed)"),
        panel(lines_img, f"(b) Two line families ({len(family_a)} + {len(family_b)})"),
        panel(candidates, f"(c) Candidates passing all tests ({len(accepted)})"),
        panel(draw_quad(image, best, RED, 4), "(d) Highest-scoring quadrilateral"),
    ]
    return grid(tiles, 2), len(accepted)


def comparison_figure(ids):
    tiles = []
    for letter, image_id in zip("abcd", ids):
        image = load(image_id)
        out = image.copy()
        contour = P.find_screen_corners(image, "contour")
        hough = P.find_screen_corners(image, "hough")
        if contour is not None:
            out = draw_quad(out, contour, GREEN, 5)
        if hough is not None:
            out = draw_quad(out, hough, RED, 3)
        tiles.append(panel(out, f"({letter}) Photo {image_id}"))
    return grid(tiles, len(tiles))


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_DIR / "fig_contour_steps.png"), contour_figure("0019"))
    hough, n = hough_figure("0019")
    cv2.imwrite(str(OUT_DIR / "fig_hough_steps.png"), hough)
    cv2.imwrite(str(OUT_DIR / "fig_contour_vs_hough.png"), comparison_figure(["0008", "0012"]))
    print(f"Saved figures to {OUT_DIR} ({n} Hough candidates accepted on 0019)")
