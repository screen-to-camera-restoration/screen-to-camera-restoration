# Implement 2 glare mitigation methods
import cv2
import numpy as np
import segmentation_models_pytorch as smp

def homomorphic_filtering(image_grayscale, gamma_low=0.5, gamma_high=1.5, cutoff=30, sharpness=1.0):
    """
    Apply homomorphic filtering to the degraded input image
    """
    rows, cols = image_grayscale.shape

    # Convert image to logscale
    log_image = np.log1p(image_grayscale.astype(np.float32)) # Convert it to a float since log/FFT create decimals, makes sure precision is correct

    # Pad with mirrored edges for the FFT
    pad = max(rows, cols) // 4
    log_image = cv2.copyMakeBorder(log_image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    prows, pcols = log_image.shape

    # Apply the FFT
    spectrum = np.fft.fftshift(np.fft.fft2(log_image))

    # Apply the filter
    v, u = np.mgrid[0:prows, 0:pcols]
    dist_sq = (v - prows / 2) ** 2 + (u - pcols / 2) ** 2
    H = (gamma_high - gamma_low) * (1 - np.exp(-sharpness * dist_sq / cutoff ** 2)) + gamma_low

    # Inverse FFT back to the (log) image and remove the padding
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * H)))
    filtered = filtered[pad:pad + rows, pad:pad + cols]

    # Undo the log and normalize
    result = np.expm1(filtered)
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
    return result.astype(np.uint8)

def unet():
    return result.astype(np.uint8)


def remove_glare(image, method="homomorphic"):
    """
    Used as the main function called by main to choose between methods of removing glare

    image: Image that glare will be removed from
    method: "homomorphic" (Method 1) or "unet" (Method 2)
    """

    # Homomorphic Filter Parameters:
    GAMMA_LOW = 0.3
    GAMMA_HIGH = 2.0
    CUTOFF = 10
    SHARPNESS = 1.0 

    # Convert the image to grayscale, color channels not needed for glare removal and reduces any potential issues
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  

    # Choose from list of methods
    if method == "homomorphic":
        return homomorphic_filtering(image, GAMMA_LOW, GAMMA_HIGH, CUTOFF, SHARPNESS)

    elif method == "unet":

        # Define unet model, use resnet18 since compact
        unet_model = smp.Unet(
            encoder_name="resnet18",
            encoder_weights="imagenet",
            classes=2
        )

        raise ValueError(f"UNet Not Yet Implemented")

    else:
        raise ValueError(f"Invalid Method")



