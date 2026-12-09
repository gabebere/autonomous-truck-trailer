"""Pose of the surveyed loading-bay marker in the camera optical frame."""

from dataclasses import dataclass

import cv2
import numpy as np

from .simulation import CameraFrame


MARKER_ID = 7
MARKER_SIZE = 0.8


@dataclass(frozen=True)
class MarkerPose:
    time: float
    marker_id: int
    rotation_vector: tuple[float, ...]
    translation: tuple[float, ...]
    reprojection_error_px: float


def detect_bay_marker(frame: CameraFrame) -> MarkerPose | None:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None:
        return None
    half = MARKER_SIZE / 2
    marker_corners = np.array([
        [-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0],
    ])
    for quad, marker_id in zip(corners, ids.flat):
        if marker_id != MARKER_ID:
            continue
        pixels = quad.reshape(4, 2)
        found, rotation, translation = cv2.solvePnP(
            marker_corners, pixels, frame.intrinsics, None, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not found or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            continue
        projected, _ = cv2.projectPoints(marker_corners, rotation, translation, frame.intrinsics, None)
        residual = projected.reshape(4, 2) - pixels
        error = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        if translation[2, 0] <= 0 or not 0 <= error <= 3:
            continue
        return MarkerPose(
            frame.time, int(marker_id), tuple(rotation.flat), tuple(translation.flat), error,
        )
    return None
