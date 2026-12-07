# Screen-to-camera-restoration
> Objective:

The objective of this project is to remove moiré patterns, glare, and perspective skew artifacts from images of digital screens to improve OCR text readability. 

## Running the Experiment

### 1. Generate X Number of Screenshots of Random Strings:
```bash
python3 generate_screenshot.py --count X
```

### 2. Run Artifact Removal and Output Accuracy:
```bash
python3 pipeline.py --artifact X (moire, glare, or perspective)
```

Optionally choose which implementation to run with `--method`. Results are saved to `results/<artifact>/<method>/` so methods can be compared:
```bash
python3 pipeline.py --artifact perspective --method contour   # Method 1: edge + contour detection (default)
python3 pipeline.py --artifact perspective --method hough     # Method 2: Hough line transform
```

## File Structure

| Path | Use |
|---|---|
| `data/degraded_images/` | Photos of screens with artifacts (Downloaded locally from google drive) |
| `data/display_images/` | Screenshots of generated text on a background  |
| `data/ground_truth_text/` | The .txt files with data about the strings in each screenshot |
| `fonts/` | Fonts used in display images  |
| `results/moire/` | Corrected moire photos |
| `results/glare` | Corrected glare photos |
| `results/perspective` | Corrected perspective photos |
| `src/moire.py` | Removes moiré patterns |
| `src/glare.py` | Reduces glare |
| `src/ocr.py` | Reads text and scores accuracy |
| `generate_screenshot.py` | Creates screenshot of random strings |
| `pipeline.py` | Runs the full pipeline |
