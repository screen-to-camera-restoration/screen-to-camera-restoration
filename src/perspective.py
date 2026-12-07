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
    """Return points ordered top-left, top-right, bottom-right, bottom-left.

    Points are sorted clockwise around their centre, then rotated so the one
    nearest the photo's top-left comes first. Unlike picking each corner by
    x+y / y-x, this can never return the same point twice on rotated quads.
    """
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    clockwise = points[np.argsort(angles)]  # Image y points down, so increasing angle is clockwise
    return np.roll(clockwise, -int(np.argmin(clockwise.sum(axis=1))), axis=0)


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

_LINES_PER_FAMILY = 10             # Strongest distinct lines kept per orientation
_MIN_SIDE_SUPPORT = 0.5            # Fraction of each side that must lie on edges
_MIN_SIDE_CONTRAST = 15            # Grey levels the screen must be brighter than just outside it
_MIN_BRIGHT_INSIDE = 0.7           # Fraction of each side that must show that contrast
_MIN_IN_FRAME = 0.5                # Fraction of each side that must be inside the photo
_MIN_BRIGHT_AREA = 0.85            # Fraction of the quad's interior that must be bright screen


def _orientation_gap(theta_a: float, theta_b: float) -> float:
    """Angle between two lines' directions, in [0, pi/2] (lines have no direction sign)."""
    gap = abs(theta_a - theta_b) % np.pi
    return min(gap, np.pi - gap)


def _line_family(lines: np.ndarray, reference_theta: float, shape) -> list:
    """Strongest distinct lines roughly parallel to the reference, ordered across the image.

    Each line is rewritten so its normal points the same way as the reference's,
    which makes its signed offset from the image centre comparable across lines
    (e.g. top border negative, bottom border positive).
    """
    centre_x, centre_y = shape[1] / 2, shape[0] / 2
    min_gap = 0.02 * min(shape)
    kept = []
    for rho, theta in lines:
        if abs(theta - reference_theta) > np.pi / 2:  # Same line, opposite normal
            rho, theta = -rho, theta - np.pi if theta > reference_theta else theta + np.pi
        offset = rho - (centre_x * np.cos(theta) + centre_y * np.sin(theta))
        if all(abs(offset - other[2]) > min_gap or _orientation_gap(theta, other[1]) > np.deg2rad(5)
               for other in kept):
            kept.append((rho, theta, offset))
        if len(kept) == _LINES_PER_FAMILY:
            break
    return sorted(kept, key=lambda line: line[2])


def _intersect(line_a, line_b) -> Optional[np.ndarray]:
    """Intersection point of two (rho, theta) lines."""
    a = np.array([[np.cos(line_a[1]), np.sin(line_a[1])],
                  [np.cos(line_b[1]), np.sin(line_b[1])]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([line_a[0], line_b[0]]))


def _sample_side(start: np.ndarray, end: np.ndarray, shape, offset: np.ndarray = None):
    """Integer pixel coordinates along a segment (optionally shifted), keeping those inside the photo."""
    count = max(2, int(np.linalg.norm(end - start)))
    points = np.linspace(start, end, count)
    if offset is not None:
        points = points + offset
    xs, ys = points[:, 0].round().astype(int), points[:, 1].round().astype(int)
    inside = (xs >= 0) & (xs < shape[1]) & (ys >= 0) & (ys < shape[0])
    return xs[inside], ys[inside], count


def _side_support(edges: np.ndarray, start: np.ndarray, end: np.ndarray) -> Optional[float]:
    """Fraction of a side's in-frame points that land on an edge pixel.

    Only the visible part of a side is judged, so a screen whose corner is cut
    off by the photo frame can still be found. Returns ``None`` if too little of
    the side is visible to judge.
    """
    xs, ys, count = _sample_side(start, end, edges.shape)
    if len(xs) < _MIN_IN_FRAME * count:
        return None
    return float(np.count_nonzero(edges[ys, xs])) / len(xs)


def _side_bright_inside(gray: np.ndarray, start: np.ndarray, end: np.ndarray, centroid: np.ndarray) -> Optional[float]:
    """Fraction of a side where the pixel just inside is clearly brighter than the pixel just outside.

    A lit display is brighter than its bezel along its whole border, while the
    bezel's own outline, a window frame behind the monitor, or a line that runs
    past the screen's corner onto the bezel is not. Returns ``None`` if too
    little of the side is in the photo to judge.
    """
    direction = (end - start) / max(np.linalg.norm(end - start), 1e-6)
    inward = np.array([-direction[1], direction[0]])
    if np.dot(inward, centroid - (start + end) / 2) < 0:
        inward = -inward
    step = inward * max(3.0, 0.015 * min(gray.shape))

    # Skip the ends of the side, where the strips would run into neighbouring sides
    start, end = start + 0.1 * (end - start), end - 0.1 * (end - start)
    count = max(2, int(np.linalg.norm(end - start)))
    points = np.linspace(start, end, count)
    inner = (points + step).round().astype(int)
    outer = (points - step).round().astype(int)
    visible = np.all((inner >= 0) & (inner < gray.shape[::-1]) & (outer >= 0) & (outer < gray.shape[::-1]), axis=1)
    if visible.sum() < _MIN_IN_FRAME * count:
        return None
    inner, outer = inner[visible], outer[visible]
    difference = gray[inner[:, 1], inner[:, 0]].astype(int) - gray[outer[:, 1], outer[:, 0]].astype(int)
    return float(np.mean(difference >= _MIN_SIDE_CONTRAST))


def _find_hough_corners(edges: np.ndarray, gray: np.ndarray) -> Optional[np.ndarray]:
    """Find the screen as the best-supported bright quadrilateral formed by Hough lines."""
    shape = edges.shape[:2]
    height, width = shape
    image_area = height * width

    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=int(0.15 * min(shape)))
    if lines is None:
        return None
    lines = lines[:, 0, :]  # OpenCV returns them ordered by votes, strongest first

    # Split lines into two families relative to the strongest line rather than to
    # the photo's axes, so rotated shots and steep keystoning still work
    reference = lines[0, 1]
    gaps = np.array([_orientation_gap(theta, reference) for theta in lines[:, 1]])
    family_a = _line_family(lines[gaps < np.pi / 4], reference, shape)
    family_b = _line_family(lines[gaps >= np.pi / 4], reference + np.pi / 2, shape)

    # Thicken edges slightly so sampling along a side tolerates 1-2 px of error
    support_map = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    margin = 0.25 * max(shape)  # Corners may sit a little outside the photo

    # Split the photo into bright and dark pixels (Otsu picks the threshold), so a
    # candidate that takes in a strip of dark bezel or background can be rejected
    _, bright_mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_corners, best_score = None, 0.0
    for i, side_1 in enumerate(family_a):
        for side_3 in family_a[i + 1:]:
            for j, side_2 in enumerate(family_b):
                for side_4 in family_b[j + 1:]:
                    corners = [_intersect(side_1, side_2), _intersect(side_2, side_3),
                               _intersect(side_3, side_4), _intersect(side_4, side_1)]
                    if any(corner is None for corner in corners):
                        continue
                    corners = np.array(corners, dtype=np.float32)

                    # Reject quads that stray far from the photo, are small, or aren't convex
                    if (corners[:, 0].min() < -margin or corners[:, 0].max() > width + margin
                            or corners[:, 1].min() < -margin or corners[:, 1].max() > height + margin):
                        continue
                    area = cv2.contourArea(corners)
                    if area < 0.10 * image_area or not cv2.isContourConvex(corners):
                        continue

                    # Every visible side must be backed by real edge pixels...
                    sides = [(corners[k], corners[(k + 1) % 4]) for k in range(4)]
                    supports = [_side_support(support_map, *side) for side in sides]
                    if any(s is None or s < _MIN_SIDE_SUPPORT for s in supports):
                        continue

                    # ...and have the bright screen on its inner side
                    centroid = corners.mean(axis=0)
                    bright = [_side_bright_inside(gray, *side, centroid) for side in sides]
                    if any(b is not None and b < _MIN_BRIGHT_INSIDE for b in bright):
                        continue

                    # ...and the whole interior must be bright screen, which also covers
                    # sides along the photo's edge, where there is no "outside" to compare
                    interior = np.zeros(shape, np.uint8)
                    cv2.fillConvexPoly(interior, corners.round().astype(np.int32), 1)
                    if bright_mask[interior == 1].mean() < _MIN_BRIGHT_AREA:
                        continue

                    # Squaring support stops a bigger but poorly-backed quad
                    # (e.g. an app window around the screen content) from winning
                    score = float(np.mean(supports)) ** 2 * area
                    if score > best_score:
                        best_corners, best_score = corners, score

    return None if best_corners is None else _order_corners(best_corners)


# --- Method selection ----------------------------------------------------------

METHODS = ("contour", "hough")  # Method 1: edge + contour detection, Method 2: Hough line transform


def find_screen_corners(image: np.ndarray, method: str = "contour") -> Optional[np.ndarray]:
    """Return detected screen corners, or ``None`` when detection is unreliable."""
    if method not in METHODS:
        raise ValueError(f"Unknown perspective method {method!r}; choose from {list(METHODS)}")
    if image is None or image.size == 0:
        return None
    if method == "contour":
        return _find_contour_corners(_edge_map(image))
    # Hough votes on thin, unclosed Canny edges: the closing step that helps contours
    # join up thickens edges into bands, which smears the votes for each border
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return _find_hough_corners(cv2.Canny(blurred, 50, 150), blurred)


# The display images are 1920x1200 (see generate_screenshot.py). Foreshortening
# makes the far side of a skewed screen look short, so measuring the quad's sides
# squashes the output; warping to the screen's true shape keeps text proportions.
SCREEN_ASPECT_RATIO = 1920 / 1200


def _warp_from_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Rectify ``image`` so the detected quadrilateral becomes a 16:10 rectangle."""
    top_left, top_right, bottom_right, bottom_left = _order_corners(corners)
    # Size the output from whichever side is least foreshortened
    width = int(round(max(
        np.linalg.norm(bottom_right - bottom_left),
        np.linalg.norm(top_right - top_left),
        np.linalg.norm(top_right - bottom_right) * SCREEN_ASPECT_RATIO,
        np.linalg.norm(top_left - bottom_left) * SCREEN_ASPECT_RATIO,
    )))
    height = int(round(width / SCREEN_ASPECT_RATIO))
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
