# Helper file used to generate synthetic glare for training the U-Net CNN
import numpy as np
import cv2

# Define global variables
MIN_WIDTH = 0.05 # Min width of screen of glare spot
MAX_WIDTH = 0.3 # Max width of screen of glare spot
MIN_BRIGHTNESS = 0.2
MAX_BRIGHTNESS = 0.9

def create_glare(clean_image, rng):
    """
    Mathematically add synthetic glare to clean image
    """

    height, width = clean_image.shape
    y_coordinates, x_coordinates = np.mgrid[0:height, 0:width] # Generate the coordinates of the image

    # Pick a random center/size/brightness for the glare spot
    center_x = rng.uniform(0, width)
    center_y = rng.uniform(0, height)
    glare_size = rng.uniform(MIN_WIDTH, MAX_WIDTH) * width 
    glare_brightness = rng.uniform(MIN_BRIGHTNESS, MAX_BRIGHTNESS)

    # Create the glare spot
    distance_sq = (x_coordinates - center_x) ** 2 + (y_coordinates - center_y) ** 2
    glare = glare_brightness * np.exp(-distance_sq / (2 * glare_size ** 2))

    image = clean_image / 255 # Scale the image 0-1
    glare_image = image * (1 - 0.5 * glare) + glare

    # Clip to 0-1 and convert back to 255 scale
    return (np.clip(glare_image, 0, 1) * 255).astype(np.uint8)

# Save an example image of glare for presentation purposes
if __name__ == "__main__":
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent.parent # Project root (this file lives in extra_src/)
    image_num = 30
    clean_image = cv2.imread(str(ROOT / "data" / "clean_images" / f"{image_num:04d}.jpg"), cv2.IMREAD_GRAYSCALE) # Any clean photo
    glare_image = create_glare(clean_image, np.random.default_rng())
    cv2.imwrite(str(ROOT / "results" / f"glare_example_{image_num:04d}.png"), glare_image)