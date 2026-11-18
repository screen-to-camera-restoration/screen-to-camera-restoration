"""Perspective-skew correction for the shared OCR experiment pipeline.

The public function in this module deliberately accepts and returns OpenCV
images. ``pipeline.py`` owns file discovery, output reporting, and OCR, while
this module only performs the image transformation.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _order_corners(points: np.ndarray) -> np.ndarray:
    """Return points ordered top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.empty((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()
    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]
    return ordered


def _edge_map(image: np.ndarray) -> np.ndarray:
    """Keep the display boundary while suppressing small camera noise."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)


def _find_contour_corners(edges: np.ndarray) -> Optional[np.ndarray]:
    """Find the largest plausible four-sided contour in an edge map."""
    image_area = edges.shape[0] * edges.shape[1]
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 0.10 * image_area:
            break
        quadrilateral = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(quadrilateral) == 4 and cv2.isContourConvex(quadrilateral):
            return _order_corners(quadrilateral)
    return None


def _find_hough_corners(edges: np.ndarray) -> Optional[np.ndarray]:
    """Use long Hough segments when a closed contour is absent.

    This fallback fits the minimum-area rectangle around endpoints from the
    longest straight edges, handling screen borders broken by glare or blur.
    """
    min_line_length = max(40, int(min(edges.shape[:2]) * 0.25))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=80,
        minLineLength=min_line_length, maxLineGap=30,
    )
    if lines is None or len(lines) < 4:
        return None
    segments = lines.reshape(-1, 4)
    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    points = segments[np.argsort(lengths)[-12:]].reshape(-1, 2).astype(np.float32)
    rectangle = cv2.minAreaRect(points)
    width, height = rectangle[1]
    if width < 2 or height < 2:
        return None
    return _order_corners(cv2.boxPoints(rectangle))


def find_screen_corners(image: np.ndarray) -> Optional[np.ndarray]:
    """Return detected screen corners, or ``None`` when detection is unreliable."""
    if image is None or image.size == 0:
        return None
    edges = _edge_map(image)
    corners = _find_contour_corners(edges)
    return corners if corners is not None else _find_hough_corners(edges)


def _warp_from_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Rectify ``image`` so the detected quadrilateral becomes a rectangle."""
    top_left, top_right, bottom_right, bottom_left = _order_corners(corners)
    width = int(round(max(
        np.linalg.norm(bottom_right - bottom_left),
        np.linalg.norm(top_right - top_left),
    )))
    height = int(round(max(
        np.linalg.norm(top_right - bottom_right),
        np.linalg.norm(top_left - bottom_left),
    )))
    if width < 2 or height < 2:
        return image.copy()
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(
        np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32),
        destination,
    )
    return cv2.warpPerspective(
        image, transform, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def correct_perspective(image: np.ndarray) -> np.ndarray:
    """Return a front-facing screen view, or an unchanged copy on detection failure."""
    if image is None or image.size == 0:
        raise ValueError("correct_perspective received an empty image")
    corners = find_screen_corners(image)
    return image.copy() if corners is None else _warp_from_corners(image, corners)
