# Combined-pipeline experiments for the final report (Section 4.6)
# Run from the project root: python report/combined_experiments.py
# Evaluates all 8 method combinations and two stage orders on data/degraded_images_small/all
import itertools, statistics as st, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.perspective import correct_perspective, find_screen_corners
from src.moire import remove_moire
from src.glare import remove_glare
from src.ocr import read_text, accuracy_rate

PHOTOS = sorted((ROOT / "data" / "degraded_images_small" / "all").glob("*.jpg"))
TEXT_DIR = ROOT / "data" / "ground_truth_text"


def summary(name, scores):
    print(f"{name:40s} mean {st.mean(scores):.3f}  median {st.median(scores):.3f}  "
          f"perfect {sum(s >= 0.995 for s in scores):3d}  zero {sum(s == 0 for s in scores):3d}")


if __name__ == "__main__":
    combos = list(itertools.product(["contour", "hough"], ["bilateral", "fft"], ["homomorphic", "unet"]))
    scores = {c: [] for c in combos}
    extra = {k: [] for k in ["none", "perspective only (contour)", "contour > glare > moire", "moire > glare (no perspective)"]}
    found = {"contour": 0, "hough": 0}

    for photo in PHOTOS:
        truth = (TEXT_DIR / f"{photo.stem[:4]}.txt").read_text().strip()
        image = cv2.imread(str(photo))
        score = lambda out: accuracy_rate(truth, read_text(out))

        rectified = {}
        for p in ("contour", "hough"):
            found[p] += find_screen_corners(image, p) is not None
            rectified[p] = correct_perspective(image, p)
        for p, m, g in combos:
            scores[(p, m, g)].append(score(remove_glare(remove_moire(rectified[p], m), g)))

        extra["none"].append(score(image))
        extra["perspective only (contour)"].append(score(rectified["contour"]))
        extra["contour > glare > moire"].append(score(remove_moire(remove_glare(rectified["contour"]))))
        extra["moire > glare (no perspective)"].append(score(remove_glare(remove_moire(image))))

    print(f"Screens found: contour {found['contour']}/{len(PHOTOS)}, hough {found['hough']}/{len(PHOTOS)}")
    for name, s in extra.items():
        summary(name, s)
    for combo in sorted(combos, key=lambda c: -st.mean(scores[c])):
        summary(" + ".join(combo), scores[combo])
