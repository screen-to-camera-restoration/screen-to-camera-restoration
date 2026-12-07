# We can choose which methods we want to run in here
import argparse
import cv2
from pathlib import Path
from src.glare import remove_glare
from src.moire import remove_moire
from src.ocr import read_text, accuracy_rate
from src.perspective import correct_perspective

# Find photo and text directory path
ROOT = Path(__file__).resolve().parent
PHOTO_DIR = ROOT / "data" / "degraded_images_small"
TEXT_DIR = ROOT / "data" / "ground_truth_text"
RESULTS_DIR = ROOT / "results"

# Runs when this script is called directly
if __name__ == "__main__":

    # Include argparser so we can choose which method to run from terminal
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        required=True,
        choices=["moire", "glare", "perspective", "all"],
        help="artifact-removal method to evaluate",
    )
    parser.add_argument(
        "--method",
        default=None,
        help="which implementation to use for the artifact (perspective: contour or hough; "
             "glare: homomorphic or unet). Omit to use the artifact's default",
    )
    args = parser.parse_args()

    # Create the output folder (one subfolder per method so results can be compared)
    output_dir = RESULTS_DIR / args.artifact
    if args.method:
        output_dir = output_dir / args.method
    output_dir.mkdir(parents=True, exist_ok=True)
    method_kwargs = {"method": args.method} if args.method else {}

    # Holds the accuracies per photo of unprocessed/post-processed images
    raw_scores = []
    corrected_scores = []
    
    # Loop through every photo in the directory
    for photo_path in sorted((PHOTO_DIR / args.artifact).glob("*.jpg")): # degraded_images/[artifact]

        image_id = photo_path.stem[:4] # Pulls the number out of the photo path                     
        ground_truth_text = (TEXT_DIR / f"{image_id}.txt").read_text().strip() # Pulls the ground truth text from the .txt file
        image = cv2.imread(str(photo_path)) # Reads in the image

        # Choose the method
        if args.artifact == "moire":
            output_image = remove_moire(image, **method_kwargs) # Defaults to bilateral
        elif args.artifact == "glare":
            output_image = remove_glare(image, **method_kwargs) # Defaults to homomorphic
        elif args.artifact == "perspective":
            output_image = correct_perspective(image, **method_kwargs) # Defaults to contour
        elif args.artifact == "all":

            # Run full pipeline -> Correct image -> remove moire -> remove glare
            output_image = correct_perspective(image, method="contour") # Choose "contour" or "hough"
            output_image = remove_moire(output_image, method="bilateral") # Choose "bilateral" or "fft"
            output_image = remove_glare(output_image, method="homomorphic") # Choose "homomorphic" or "unet"

        else:
            raise ValueError("Artifact not available") # Print this message if the artifact isnt on the list and raise error

        # Save the post-processed image
        cv2.imwrite(str(output_dir / f"{photo_path.stem}.png"), output_image)  

        # Calculate our accuracy per photo (run OCR once per image, it's the slow step)
        raw_text, corrected_text = read_text(image), read_text(output_image)
        raw_scores.append(accuracy_rate(ground_truth_text, raw_text))
        corrected_scores.append(accuracy_rate(ground_truth_text, corrected_text))

        print(f"Image ID: {image_id}")
        print(f"   Grouth Truth:           {ground_truth_text}")
        print(f"   Unprocessed Img:        {raw_text}")
        print(f"   Postprocessed Img:      {corrected_text}")
        print(f"   Unprocessed Acc.:       {raw_scores[-1]:.2f}")
        print(f"   Postprocessed Acc.:     {corrected_scores[-1]:.2f}")


    if not raw_scores:
        raise FileNotFoundError(
            f"No .jpg files found in {PHOTO_DIR / args.artifact}. "
            "Add the degraded images before running the experiment."
        )

    # Calculate the average accuracies on the raw/corrected photos and output to third decimal
    number_photos = len(raw_scores)
    print(f"{args.artifact} ({args.method or 'default method'}) on {number_photos} Photos")
    print(f"  Acc. without correction: {sum(raw_scores)/number_photos:.3f}") 
    print(f"  Acc. with correction: {sum(corrected_scores)/number_photos:.3f}")
