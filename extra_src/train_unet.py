# Trains the U-Net CNN on clean head-on screen photos with synthetic glare added
import cv2
import numpy as np
import sys
import torch
from pathlib import Path

# Project root (this file lives in extra_src/); added to the path so "src" and "extra_src" can be imported
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.glare import create_unet
from extra_src.synthetic_glare import create_glare

# Find the clean photo path
CLEAN_DIR = ROOT / "data" / "clean_images"

# Runs when this script is called directly
if __name__ == "__main__":

    rng = np.random.default_rng(0) # Set seeded number generator
    device = "cuda" if torch.cuda.is_available() else "cpu" # Use GPU

    # Load the clean head-on screen photos as grayscale and resize to 1024 x 640
    screens = []
    for photo_path in sorted(CLEAN_DIR.glob("*.jpg")):
        screen = cv2.imread(str(photo_path), cv2.IMREAD_GRAYSCALE)
        screens.append(cv2.resize(screen, (1024, 640), interpolation=cv2.INTER_AREA))

    # Create the UNet and the optimizer
    model = create_unet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Training loop
    for step in range(2000):

        # Add glare to 8 random screens and take the same random 256 x 256 crop from each clean/glare pair
        clean_crops, glare_crops = [], []
        for _ in range(8):
            screen = screens[rng.integers(len(screens))]
            glare_screen = create_glare(screen, rng)
            y, x = rng.integers(0, 640 - 255), rng.integers(0, 1024 - 255)
            clean_crops.append(screen[y:y + 256, x:x + 256])
            glare_crops.append(glare_screen[y:y + 256, x:x + 256])

        # Convert to tensors 
        glare_tensor = torch.tensor(np.stack(glare_crops), dtype=torch.float32)[:, None].to(device) / 255
        clean_tensor = torch.tensor(np.stack(clean_crops), dtype=torch.float32)[:, None].to(device) / 255

        # Forward pass and calculate L1 loss 
        loss = torch.nn.functional.l1_loss(glare_tensor - torch.relu(model(glare_tensor)), clean_tensor)        
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print loss at every 100 steps
        if step % 100 == 0:
            print(f"Step {step}: Loss = {loss.item():.4f}")

    # Save the trained weights so glare.py can load them
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models" / "glare_unet.pt")
    print("Model Successfully Saved")