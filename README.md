# Screen-to-camera-restoration

The objective of this project is to remove moiré patterns, glare, and perspective skew artifacts from photos of digital screens to improve OCR text readability.

## Running the Experiment

Clone the repo (all data is included), install the requirements (`pip install -r requirements.txt`, plus [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)), then run `pipeline.py`:

```bash
python3 pipeline.py --artifact <moire|glare|perspective|all> [--method <method>]
```

- `--artifact` runs one artifact's correction on its images, or `all` to run the full chain (perspective → moiré → glare) on the combined images.
- `--method` (optional) picks the implementation. If omitted, the default is used. It is ignored for `all`, which uses the defaults.

| Artifact | Methods (default first) |
|---|---|
| `moire` | `bilateral`, `fft` |
| `glare` | `homomorphic`, `unet` |
| `perspective` | `contour`, `hough` |

Example (moiré with the FFT method):
```bash
python3 pipeline.py --artifact moire --method fft
```

It prints the text read from each image and the average OCR accuracy with and without correction. Corrected images are saved to `results/<artifact>/<method>/`.

## File Structure

| Path | Use |
|---|---|
| `data/degraded_images/` | Full-size photos of screens with artifacts |
| `data/degraded_images_small/` | Downscaled copies of the photos (used by `pipeline.py`) |
| `data/display_images/` | Screenshots of generated text on a background |
| `data/ground_truth_text/` | The .txt files with the string in each screenshot |
| `fonts/` | Fonts used in display images |
| `models/` | Trained U-Net weights for the glare `unet` method |
| `results/` | Corrected images, one folder per artifact/method |
| `src/moire.py` | Removes moiré patterns |
| `src/glare.py` | Reduces glare |
| `src/perspective.py` | Corrects perspective skew |
| `src/ocr.py` | Reads text and scores accuracy |
| `extra_src/` | One-off helper scripts (generate screenshots, downscale photos, synthetic glare, train U-Net) |
| `pipeline.py` | Runs the correction + OCR evaluation |
