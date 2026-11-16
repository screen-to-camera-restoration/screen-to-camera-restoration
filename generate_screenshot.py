# Creates screenshots of randomly generated strings
import random
import argparse
import csv
from src.ocr import character_set
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# Get the local pathes where the project is saved
ROOT = Path(__file__).resolve().parent
TEXT_DIR = ROOT / "data" / "ground_truth_text"
IMAGE_DIR = ROOT / "data" / "display_images"

SCREEN_WIDTH, SCREEN_HEIGHT = 1920, 1200 # My monitor resolution, I should be the one to generate the text strings so the images are consistent across the screen
MARGIN = 80     # The margin to make sure text isnt touching the edge of the screen, can be adjusted
FONT_SIZES = [12, 24, 36, 48, 72, 96]

# Use Liberation fonts which are similar to standard ones due to licensing purposes
FONTS = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",  # Arial similar
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",  # TNR similar
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",  # Courier similar
]

def generate_text(rng, length):
    """
    Generate and return a string of length k without spaces. Helper function to generate_screenshot().

    rng: seeded random number generator created in main
    length: length of random string
    """
    random_string = "".join(rng.choices(character_set, k=length))
    return random_string

def generate_screenshot(rng, sample_number, min_string_length, max_string_length):
    """
    Generate a screenshot in display_images with random font, size, and screen position based on a desired string length. 
    Generate corresponding .txt file in ground_truth_text.
    Function called from main.
    
    rng: seeded random number generator created in main
    sample_number: Needed to name the file
    min_string_length: minimum string length that could be generated
    max_string_length: maximum string length that could be generated
    """

    # 4 decimals, pad with zeros in front
    sample_id = f"{sample_number:04d}"

    # Randomly choose a string length between min/max using RNG
    random_string_length = rng.randint(min_string_length, max_string_length)

    # Generate random string
    ground_truth_txt = generate_text(rng, random_string_length)

    # Save text to .txt file in ground_truth_text
    TEXT_DIR.mkdir(parents=True, exist_ok=True) # Create the ground_truth_text folder. Parent=True will create missing folders above this, exist_ok=True will avoid issues if this folder already exists
    (TEXT_DIR / f"{sample_id}.txt").write_text(ground_truth_txt + "\n") # Create the file and add in the ground truth text. Adding newline at end will avoid warning with txt file

    # Generate Screenshot
    font_type = rng.choice(FONTS)
    font_size = rng.choice(FONT_SIZES)
    font = ImageFont.truetype(font_type, font_size) # Randomly pick font/font size and load it into font
    image = Image.new("L", (SCREEN_WIDTH, SCREEN_HEIGHT), "white") # Create blank white screen, L = grayscale
    draw = ImageDraw.Draw(image) # Creating drawing tool

    # Find the size of the rectangle covered by this text, anchor="lt" anchors text to top left so that height of invisible line isnt factored into y
    left, top, right, bottom = font.getbbox(ground_truth_txt, anchor="lt")
    text_width, text_height = right - left, bottom - top

    # Pick a random position where the string fits on the page
    x = rng.randint(MARGIN, SCREEN_WIDTH - MARGIN - text_width)
    y = rng.randint(MARGIN, SCREEN_HEIGHT - MARGIN - text_height)

    # Draw the text on the image
    draw.text((x, y), ground_truth_txt, font=font, fill="black", anchor="lt")

    # Save the Screenshot in IMAGE_DIR
    IMAGE_DIR.mkdir(parents=True, exist_ok=True) # Make the directory if it doesnt already exist
    image.save(IMAGE_DIR / f"{sample_id}.png") # Save image

    # Return a dictionary of data to be added to a strings.csv file for more complex results analysis
    return { 
        "id": sample_id,
        "string": ground_truth_txt,
        "length": random_string_length,
        "font": Path(font_type).stem,      
        "font_size": font_size,
        "x": x,
        "y": y,
        "width": text_width,
        "height": text_height,
    }

def delete_old_outputs():
    """
    Delete older outputs when new data is generated
    """
    for old_file in IMAGE_DIR.glob("*.png"):
        old_file.unlink() # Deletes .png file

    for old_file in TEXT_DIR.glob("*.txt"):
        old_file.unlink() # Deletes .txt file

# Runs when this script is called directly
if __name__ == "__main__":

    # Include argparser so we can choose how many screenshots to generate straight from terminal
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1, help="number of screenshots to generate")
    args = parser.parse_args()

    # Tunable Parameters. Be careful changing these settings if we already have data generated.
    RANDOM_SEED = 0
    MIN_STRING_LENGTH = 5
    MAX_STRING_LENGTH = 20    

    # Define RNG for reproducability
    rng = random.Random(RANDOM_SEED)

    # Delete older data each new run so we dont accidentally create a mix of data using different settings
    delete_old_outputs()

    rows = [] # Save the data from each dictionary to a list, to be added to the .csv file
    for i in range(1, args.count + 1): # Named starting with image 1
        rows.append(generate_screenshot(rng, i, MIN_STRING_LENGTH, MAX_STRING_LENGTH))

    # Save the data in a .csv file so we can use more advanced accuracy metrics in our report (i.e. accuracy by font, size, position, etc.)
    with open(ROOT / "data" / "strings.csv", "w", newline="") as f: # Save more advanced data in strings.csv, w = write mode
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()) # Save the dictionary keys as columns
        writer.writeheader() # Write the column names
        writer.writerows(rows) # Write the data to the row

    print("Data Successfully Generated")

