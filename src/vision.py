"""MediaPipe Hands wrapper and landmark rendering helpers."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from src.config import MediaPipeConfig
from src.gestures import Point2D

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass(frozen=True)
class DetectedHands:
    """Normalized 2D landmarks split into left (chord) and right (strum) hands."""

    left_landmarks: Optional[List[Point2D]]
    right_landmarks: Optional[List[Point2D]]
    all_hands: List[Tuple[str, List[Point2D]]]


def ensure_hand_landmarker_model(model_path: Path) -> Path:
    """Download the MediaPipe HandLandmarker model file if it is missing."""
    path = Path(model_path)
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, str(path))
    return path


class HandTracker:
    """Wraps MediaPipe HandLandmarker in VIDEO mode for real-time tracking."""

    def __init__(
        self,
        config: MediaPipeConfig,
        mirrored: bool = True,
        swap_hands: bool = False,
    ) -> None:
        model_path = ensure_hand_landmarker_model(Path(config.model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=config.max_num_hands,
            min_hand_detection_confidence=config.min_detection_confidence,
            min_hand_presence_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._mirrored = mirrored
        self.swap_hands = swap_hands
        self._last_timestamp_ms = -1

    def process_frame(
        self,
        rgb_frame: np.ndarray,
        timestamp_ms: int,
    ) -> DetectedHands:
        """Detect hands in an RGB frame and classify Left vs Right hands."""
        # MediaPipe VIDEO mode requires strictly increasing timestamps
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        left_landmarks: Optional[List[Point2D]] = None
        right_landmarks: Optional[List[Point2D]] = None
        all_hands: List[Tuple[str, List[Point2D]]] = []

        for idx, hand_lms in enumerate(result.hand_landmarks):
            points: List[Point2D] = [(float(lm.x), float(lm.y)) for lm in hand_lms]
            label = "Right"
            if idx < len(result.handedness) and result.handedness[idx]:
                label = result.handedness[idx][0].category_name

            # On mirrored selfie video, MediaPipe's anatomical label is inverted
            if self._mirrored:
                label = "Right" if label == "Left" else "Left"
            if self.swap_hands:
                label = "Right" if label == "Left" else "Left"

            all_hands.append((label, points))
            if label == "Left" and left_landmarks is None:
                left_landmarks = points
            elif label == "Right" and right_landmarks is None:
                right_landmarks = points

        return DetectedHands(
            left_landmarks=left_landmarks,
            right_landmarks=right_landmarks,
            all_hands=all_hands,
        )

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        self._landmarker.close()


def draw_hand_skeleton(
    bgr_frame: np.ndarray,
    all_hands: Sequence[Tuple[str, Sequence[Point2D]]],
) -> None:
    """Draw hand landmarks and bone connections onto a BGR OpenCV frame."""
    height, width = bgr_frame.shape[:2]
    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    for label, points in all_hands:
        color = (255, 200, 60) if label == "Left" else (80, 230, 140)
        pixel_pts = [(int(x * width), int(y * height)) for x, y in points]

        for conn in connections:
            if conn.start < len(pixel_pts) and conn.end < len(pixel_pts):
                cv2.line(
                    bgr_frame,
                    pixel_pts[conn.start],
                    pixel_pts[conn.end],
                    color,
                    2,
                    cv2.LINE_AA,
                )

        for px, py in pixel_pts:
            cv2.circle(bgr_frame, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(bgr_frame, (px, py), 2, color, -1, cv2.LINE_AA)
