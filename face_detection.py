"""Run YuNet at the original size and a second scale for large faces."""
import cv2
import numpy as np


def _overlap(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = max(0.0, a[2]) * max(0.0, a[3]) + max(0.0, b[2]) * max(0.0, b[3]) - intersection
    return intersection / union if union else 0.0


def detect_faces(detector, image):
    """Return YuNet rows in original-image pixels, suppressing duplicate boxes.

    The caller must serialize access when sharing a detector across threads.
    """
    height, width = image.shape[:2]
    images = [image]
    if max(width, height) > 480:
        ratio = 480 / max(width, height)
        small_width = max(1, round(width * ratio))
        small_height = max(1, round(height * ratio))
        images.append(cv2.resize(image, (small_width, small_height), interpolation=cv2.INTER_AREA))
    candidates = []
    for scaled in images:
        scaled_height, scaled_width = scaled.shape[:2]
        detector.setInputSize((scaled_width, scaled_height))
        _, rows = detector.detect(scaled)
        if rows is None:
            continue
        for row in rows:
            face = np.array(row, dtype=np.float32, copy=True)
            face[[0, 2, 4, 6, 8, 10, 12]] *= width / scaled_width
            face[[1, 3, 5, 7, 9, 11, 13]] *= height / scaled_height
            candidates.append(face)
    candidates.sort(key=lambda face: float(face[14]), reverse=True)
    result = []
    for candidate in candidates:
        if all(_overlap(candidate, face) < 0.3 for face in result):
            result.append(candidate)
    return result
