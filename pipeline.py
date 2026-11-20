# We can choose which methods we want to run in here
import argparse
import cv2
from pathlib import Path

from downscale import downscale_folders
from src.ocr import read_text, accuracy_rate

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
        choices=["moire", "glare", "perspective"],
        help="artifact-removal method to evaluate",
    )
    args = parser.parse_args()

    # Create the output folder
    output_dir = RESULTS_DIR / args.artifact
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compress the images in degraded_images to degraded_images_small
    downscale_folders()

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
            from src.moire import remove_moire
            output_image = remove_moire(image)
        elif args.artifact == "glare":
            from src.glare import remove_glare
            output_image = remove_glare(image) # Defaults to homomorphic
        elif args.artifact == "perspective":
            from src.perspective import correct_perspective
            output_image = correct_perspective(image)
        else:
            raise ValueError("Artifact not available") # Print this message if the artifact isnt on the list and raise error

        # Save the post-processed image
        cv2.imwrite(str(output_dir / f"{photo_path.stem}.png"), output_image)  

        # Calculate our accuracy per photo
        raw_scores.append(accuracy_rate(ground_truth_text, read_text(image)))
        corrected_scores.append(accuracy_rate(ground_truth_text, read_text(output_image)))

        print(f"Image ID: {image_id}")
        print(f"   Grouth Truth:           {ground_truth_text}")
        print(f"   Unprocessed Img:        {read_text(image)}")
        print(f"   Postprocessed Img:      {read_text(output_image)}")
        print(f"   Unprocessed Acc.:       {accuracy_rate(ground_truth_text, read_text(image)):.2f}")
        print(f"   Postprocessed Acc.:     {accuracy_rate(ground_truth_text, read_text(output_image)):.2f}")


    if not raw_scores:
        raise FileNotFoundError(
            f"No .jpg files found in {PHOTO_DIR / args.artifact}. "
            "Add the degraded images before running the experiment."
        )

    # Calculate the average accuracies on the raw/corrected photos and output to third decimal
    number_photos = len(raw_scores)
    print(f"{args.artifact} on {number_photos} Photos")
    print(f"  Acc. without correction: {sum(raw_scores)/number_photos:.3f}") 
    print(f"  Acc. with correction: {sum(corrected_scores)/number_photos:.3f}")
