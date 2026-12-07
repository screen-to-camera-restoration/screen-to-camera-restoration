from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "data" / "degraded_images"
OUTPUT_DIR = ROOT / "data" / "degraded_images_small"
ARTIFACTS = ["moire", "perspective", "all"] # Dont downscale for glare, already done in glare.py

FOLDER_PAIRS = [(SOURCE_DIR / artifact, OUTPUT_DIR / artifact) for artifact in ARTIFACTS]

# 2. SET DOWNSCALE FACTOR
# 4 = 1/4 width and 1/4 height (e.g., 4000x3000 -> 1000x750)
# Change to 2 if you want 1/4 total pixel area (1/2 width and 1/2 height)
SCALE_FACTOR = 2
JPEG_QUALITY = 85

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def downscale_folders():
    for src_str, dst_str in FOLDER_PAIRS:
        src_dir = Path(src_str)
        dst_dir = Path(dst_str)

        if not src_dir.exists():
            print(f"Skipping missing folder: {src_dir}")
            continue

        dst_dir.mkdir(parents=True, exist_ok=True)
        count = 0

        for file_path in src_dir.iterdir():
            if not file_path.is_file() or file_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            # Preserves the exact original filename in the new folder
            output_path = dst_dir / file_path.name

            try:
                with Image.open(file_path) as img:
                    # Keep phone/camera photos rotated the right way up
                    img = ImageOps.exif_transpose(img)

                    # Calculate 4x smaller dimensions per image, keeping aspect ratio
                    new_width = max(1, round(img.width / SCALE_FACTOR))
                    new_height = max(1, round(img.height / SCALE_FACTOR))

                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

                    if file_path.suffix.lower() in {".jpg", ".jpeg", ".webp"}:
                        img.save(output_path, quality=JPEG_QUALITY, optimize=True)
                    else:
                        img.save(output_path, optimize=True)

                    count += 1
            except Exception as e:
                print(f"Failed on {file_path.name}: {e}")

        print(f"Done: {count} images saved to {dst_dir}")


if __name__ == "__main__":
    downscale_folders()