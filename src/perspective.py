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


# --- Method 1: edge + contour detection ----------------------------------------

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


# --- Method 2: Hough line transform -----------------------------------------
#
# Instead of tracing a closed outline, find the four straight screen borders as
# infinite lines in (rho, theta) form, then intersect them to get the corners.
# Because each border only needs enough edge pixels *somewhere* along it to win
# votes, this tolerates borders that are broken by glare, blur, or occlusion.

_ANGLE_TOLERANCE = np.deg2rad(30)  # How far a border may tilt under perspective
_LINES_PER_FAMILY = 10             # Strongest distinct lines kept per orientation
_MIN_SIDE_SUPPORT = 0.5            # Fraction of each side that must lie on edges


def _line_intercept(rho: float, theta: float, horizontal: bool, shape) -> float:
    """Where a line crosses the image's centre column (horizontal lines) or centre row (vertical lines)."""
    height, width = shape
    if horizontal:
        return (rho - (width / 2) * np.cos(theta)) / np.sin(theta)
    return (rho - (height / 2) * np.sin(theta)) / np.cos(theta)


def _distinct_lines(lines: np.ndarray, horizontal: bool, shape) -> list:
    """Collapse near-duplicate Hough lines; input is ordered strongest first."""
    min_gap = 0.02 * (shape[0] if horizontal else shape[1])
    kept = []
    for rho, theta in lines:
        intercept = _line_intercept(rho, theta, horizontal, shape)
        if all(abs(intercept - other[2]) > min_gap for other in kept):
            kept.append((rho, theta, intercept))
        if len(kept) == _LINES_PER_FAMILY:
            break
    return sorted(kept, key=lambda line: line[2])  # top→bottom or left→right


def _intersect(line_a, line_b) -> Optional[np.ndarray]:
    """Intersection point of two (rho, theta) lines."""
    a = np.array([[np.cos(line_a[1]), np.sin(line_a[1])],
                  [np.cos(line_b[1]), np.sin(line_b[1])]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([line_a[0], line_b[0]]))


def _side_support(edges: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Fraction of points sampled along a segment that land on an edge pixel."""
    count = max(2, int(np.linalg.norm(end - start)))
    xs = np.linspace(start[0], end[0], count).round().astype(int)
    ys = np.linspace(start[1], end[1], count).round().astype(int)
    inside = (xs >= 0) & (xs < edges.shape[1]) & (ys >= 0) & (ys < edges.shape[0])
    if not inside.any():
        return 0.0
    return float(np.count_nonzero(edges[ys[inside], xs[inside]])) / count


def _find_hough_corners(edges: np.ndarray) -> Optional[np.ndarray]:
    """Find the screen as the best-supported quadrilateral formed by Hough lines."""
    shape = edges.shape[:2]
    height, width = shape
    image_area = height * width

    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.15 * min(shape)))
    if lines is None:
        return None
    lines = lines[:, 0, :]  # OpenCV returns them ordered by votes, strongest first

    # Split lines into near-horizontal (theta ≈ 90°) and near-vertical (theta ≈ 0° or 180°)
    theta = lines[:, 1]
    is_horizontal = np.abs(theta - np.pi / 2) < _ANGLE_TOLERANCE
    is_vertical = (theta < _ANGLE_TOLERANCE) | (theta > np.pi - _ANGLE_TOLERANCE)
    horizontals = _distinct_lines(lines[is_horizontal], True, shape)
    verticals = _distinct_lines(lines[is_vertical], False, shape)

    # Thicken edges slightly so sampling along a side tolerates 1-2 px of error
    support_map = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    margin = 0.05 * max(shape)

    best_corners, best_score = None, 0.0
    for i, top in enumerate(horizontals):
        for bottom in horizontals[i + 1:]:
            for j, left in enumerate(verticals):
                for right in verticals[j + 1:]:
                    corners = [_intersect(top, left), _intersect(top, right),
                               _intersect(bottom, right), _intersect(bottom, left)]
                    if any(corner is None for corner in corners):
                        continue
                    corners = np.array(corners, dtype=np.float32)

                    # Reject quads that leave the frame, are small, or aren't convex
                    if (corners[:, 0].min() < -margin or corners[:, 0].max() > width + margin
                            or corners[:, 1].min() < -margin or corners[:, 1].max() > height + margin):
                        continue
                    area = cv2.contourArea(corners)
                    if area < 0.10 * image_area or not cv2.isContourConvex(corners):
                        continue

                    # Every side must be backed by real edge pixels, not just a stray line
                    supports = [_side_support(support_map, corners[k], corners[(k + 1) % 4])
                                for k in range(4)]
                    if min(supports) < _MIN_SIDE_SUPPORT:
                        continue

                    # Squaring support stops a bigger but poorly-backed quad
                    # (e.g. an app window around the screen content) from winning
                    score = float(np.mean(supports)) ** 2 * area
                    if score > best_score:
                        best_corners, best_score = corners, score

    return None if best_corners is None else _order_corners(best_corners)


# --- Method selection ----------------------------------------------------------

METHODS = {
    "contour": _find_contour_corners,  # Method 1: edge + contour detection
    "hough": _find_hough_corners,      # Method 2: Hough line transform
}


def find_screen_corners(image: np.ndarray, method: str = "contour") -> Optional[np.ndarray]:
    """Return detected screen corners, or ``None`` when detection is unreliable."""
    if method not in METHODS:
        raise ValueError(f"Unknown perspective method {method!r}; choose from {list(METHODS)}")
    if image is None or image.size == 0:
        return None
    return METHODS[method](_edge_map(image))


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


def correct_perspective(image: np.ndarray, method: str = "contour") -> np.ndarray:
    """Return a front-facing screen view, or an unchanged copy on detection failure.

    method: "contour" (Method 1, edge + contour detection) or "hough" (Method 2, Hough lines)
    """
    if image is None or image.size == 0:
        raise ValueError("correct_perspective received an empty image")
    corners = find_screen_corners(image, method)
    return image.copy() if corners is None else _warp_from_corners(image, corners)
