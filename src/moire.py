# Implement 2 moire mitigation methods
# Method 1: FFT + Gaussian notch filtering (+ Gaussian low-pass)
# Method 2: Bilateral filtering
import cv2
import numpy as np


def fft_notch_filtering(image_grayscale, bg_sigma=10.0, peak_threshold=1.8, center_radius=80, notch_sigma=12.0, lowpass_sigma=0.2):
    """
    Suppress periodic moire noise: FFT -> find spectral peaks above local background -> smooth notch -> low-pass -> inverse FFT.

    image_grayscale: uint8 grayscale image
    bg_sigma: Gaussian std dev for estimating the local spectral background
    peak_threshold: how far (in natural log magnitude) a peak must exceed the local background. Lower = more aggressive
    center_radius: radius (pixels) around DC that is never notched, protects text strokes and overall brightness
    notch_sigma: std dev (pixels) of each Gaussian notch. Larger = wider notch
    lowpass_sigma: std dev (cycles/pixel) of a Gaussian low-pass that removes fine screen-grid/sensor texture. Lower = blurrier, 0 disables
    """
    rows, cols = image_grayscale.shape

    # Pad with mirrored edges to reduce FFT edge leakage
    pad = max(rows, cols) // 4
    padded = cv2.copyMakeBorder(image_grayscale.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REFLECT)
    prows, pcols = padded.shape

    # FFT with zero frequency shifted to the center
    spectrum = np.fft.fftshift(np.fft.fft2(padded))
    log_mag = np.log1p(np.abs(spectrum)).astype(np.float32)

    # Detect peaks directly in float32 log-space (scale-invariant, unaffected by DC spike)
    local_bg = cv2.GaussianBlur(log_mag, (0, 0), bg_sigma)
    peaks = (log_mag - local_bg) > peak_threshold

    # Protect the low-frequency center (text structure), while allowing high-frequency grid peaks on the axes
    cy, cx = prows // 2, pcols // 2
    v, u = np.mgrid[0:prows, 0:pcols]
    dist_sq = (v - cy) ** 2 + (u - cx) ** 2
    peaks &= dist_sq > center_radius ** 2

    # Dilate peaks slightly then blur so both sharp spikes and wider moire lobes get smooth notches (0 at peak, 1 elsewhere)
    r = max(1, int(notch_sigma))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dilated = cv2.dilate(peaks.astype(np.float32), kernel)
    notch = 1.0 - cv2.GaussianBlur(dilated, (0, 0), notch_sigma)

    # Gaussian low-pass in normalized frequency (cycles/pixel); suppresses broadband fine texture that confuses OCR
    if lowpass_sigma > 0:
        freq_sq = ((v - cy) / prows) ** 2 + ((u - cx) / pcols) ** 2
        notch = notch * np.exp(-freq_sq / (2 * lowpass_sigma ** 2)).astype(np.float32)

    # Apply the mask, invert back to spatial domain, and remove padding
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * notch)))
    filtered = filtered[pad:pad + rows, pad:pad + cols]

    return np.clip(filtered, 0, 255).astype(np.uint8)


def bilateral_filtering(image_grayscale, diameter=9, sigma_color=50, sigma_space=50, iterations=1):
    """
    Method 2: edge-preserving smoothing. Averages neighbors that are close in both position and intensity,
    so faint moire ripples get flattened while high-contrast text edges survive.
    """
    result = image_grayscale
    for _ in range(iterations):
        result = cv2.bilateralFilter(result, diameter, sigma_color, sigma_space)
    return result


def remove_moire(image, method="bilateral"):
    """
    Used as the main function called by pipeline to choose between methods of removing moire

    image: Image that moire will be removed from
    method: "fft" (Method 1) or "bilateral" (Method 2)
    """

    # FFT Notch Filter Parameters (tuned on data/degraded_images/moire)
    BG_SIGMA = 10.0
    PEAK_THRESHOLD = 1.8  # Lower (e.g. 1.5) = catches more moire; higher (e.g. 2.2) = safer for text
    CENTER_RADIUS = 80
    NOTCH_SIGMA = 12.0
    LOWPASS_SIGMA = 0.2  # Best plateau is ~0.15-0.22; below ~0.1 blurs text and hurts OCR

    # Bilateral Filter Parameters (tuned: low sigma_color + several passes keeps text edges, flattens texture)
    BILATERAL_DIAMETER = 9
    BILATERAL_SIGMA_COLOR = 25
    BILATERAL_SIGMA_SPACE = 50
    BILATERAL_ITERATIONS = 4

    # Convert to grayscale, OCR uses grayscale anyways
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if method == "fft":
        return fft_notch_filtering(image, BG_SIGMA, PEAK_THRESHOLD, CENTER_RADIUS, NOTCH_SIGMA, LOWPASS_SIGMA)

    elif method == "bilateral":
        return bilateral_filtering(
            image, BILATERAL_DIAMETER, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE, BILATERAL_ITERATIONS
        )

    else:
        raise ValueError("Invalid Method")
