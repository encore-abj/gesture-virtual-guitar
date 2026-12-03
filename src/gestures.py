"""Left-hand chord classification and right-hand downward strum detection."""

from collections import Counter, deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, Optional, Sequence, Tuple

from src.config import ChordsConfig, StrumConfig

Point2D = Tuple[float, float]

# MediaPipe 21-landmark indices
WRIST_IDX = 0
THUMB_IP_IDX = 3
THUMB_TIP_IDX = 4
INDEX_PIP_IDX = 6
INDEX_TIP_IDX = 8
MIDDLE_PIP_IDX = 10
MIDDLE_TIP_IDX = 12
RING_PIP_IDX = 14
RING_TIP_IDX = 16
PINKY_MCP_IDX = 17
PINKY_PIP_IDX = 19
PINKY_TIP_IDX = 20

FINGER_TIP_PIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (INDEX_TIP_IDX, INDEX_PIP_IDX),
    (MIDDLE_TIP_IDX, MIDDLE_PIP_IDX),
    (RING_TIP_IDX, RING_PIP_IDX),
    (PINKY_TIP_IDX, PINKY_PIP_IDX),
)


def _distance(a: Point2D, b: Point2D) -> float:
    """Euclidean distance between two normalized 2D landmarks."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def count_extended_fingers(landmarks: Sequence[Point2D]) -> int:
    """Count extended fingers (0-5) from 21 normalized hand landmarks.

    Index, middle, ring, and pinky fingers count as extended when their tip
    is higher on screen (smaller y) than their PIP knuckle. The thumb counts
    as extended when its tip sits farther from the pinky MCP joint than its IP
    joint, making thumb detection mirror-invariant.
    """
    if len(landmarks) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    count = 0

    # Thumb: compare distance from pinky base (index 17)
    pinky_mcp = landmarks[PINKY_MCP_IDX]
    thumb_tip_dist = _distance(landmarks[THUMB_TIP_IDX], pinky_mcp)
    thumb_ip_dist = _distance(landmarks[THUMB_IP_IDX], pinky_mcp)
    if thumb_tip_dist > thumb_ip_dist * 1.12:
        count += 1

    # Four fingers: tip above PIP joint in image coordinates (y grows downward)
    for tip_idx, pip_idx in FINGER_TIP_PIP_PAIRS:
        if landmarks[tip_idx][1] < landmarks[pip_idx][1]:
            count += 1

    return count


class ChordSelector:
    """Maps left-hand finger count to a chord name with temporal smoothing."""

    def __init__(self, config: ChordsConfig) -> None:
        self.mapping: Dict[int, str] = config.mapping
        self.history: Deque[int] = deque(maxlen=config.smoothing_window)
        self.current_chord: str = self.mapping.get(0, "MUTE")
        self.current_finger_count: int = 0

    def update(self, left_landmarks: Optional[Sequence[Point2D]]) -> str:
        """Update chord prediction from left-hand landmarks (or None if absent)."""
        if left_landmarks is None:
            return self.current_chord

        fingers = count_extended_fingers(left_landmarks)
        self.history.append(fingers)

        # Majority vote over recent frames prevents rapid chord flicker
        smoothed_count = Counter(self.history).most_common(1)[0][0]
        self.current_finger_count = smoothed_count
        self.current_chord = self.mapping.get(smoothed_count, "MUTE")
        return self.current_chord

    def reset(self) -> None:
        """Clear smoothing history and revert to default chord."""
        self.history.clear()
        self.current_finger_count = 0
        self.current_chord = self.mapping.get(0, "MUTE")


@dataclass(frozen=True)
class StrumStatus:
    """Output of a single right-hand strum detection step."""

    triggered: bool
    velocity_y: float
    position_y: Optional[float]
    in_zone: bool
    direction: Optional[str] = None


class StrumDetector:
    """Detects downward and upward right-hand strums from vertical velocity."""

    def __init__(self, config: StrumConfig) -> None:
        self.velocity_threshold: float = config.velocity_threshold
        self.allow_up_strum: bool = config.allow_up_strum
        self.cooldown_sec: float = config.cooldown_sec
        self.zone_min_y: float = config.zone_min_y
        self.zone_max_y: float = config.zone_max_y
        self.require_rearm: bool = config.require_rearm
        self.landmark_idx: int = (
            WRIST_IDX if config.track_landmark == "wrist" else INDEX_TIP_IDX
        )

        self._prev_y: Optional[float] = None
        self._prev_t: Optional[float] = None
        self._last_strum_t: float = -1e9
        self._last_direction: Optional[str] = None
        self._armed: bool = True

    def apply_calibration(
        self,
        velocity_threshold: float,
        zone_min_y: float,
        zone_max_y: float,
    ) -> None:
        """Update runtime thresholds after user calibration."""
        self.velocity_threshold = velocity_threshold
        self.zone_min_y = zone_min_y
        self.zone_max_y = zone_max_y

    def update(
        self,
        right_landmarks: Optional[Sequence[Point2D]],
        timestamp_sec: float,
    ) -> StrumStatus:
        """Compute downward velocity and detect whether a strum occurred."""
        if right_landmarks is None:
            self._prev_y = None
            self._prev_t = None
            return StrumStatus(
                triggered=False,
                velocity_y=0.0,
                position_y=None,
                in_zone=False,
            )

        if len(right_landmarks) <= self.landmark_idx:
            raise ValueError("Right-hand landmarks incomplete")

        y = float(right_landmarks[self.landmark_idx][1])
        in_zone = self.zone_min_y <= y <= self.zone_max_y

        if self._prev_y is None or self._prev_t is None:
            self._prev_y = y
            self._prev_t = timestamp_sec
            return StrumStatus(
                triggered=False,
                velocity_y=0.0,
                position_y=y,
                in_zone=in_zone,
            )

        dt = timestamp_sec - self._prev_t
        if dt <= 1e-4 or dt > 0.35:
            # Ignore invalid or stale time gaps (e.g., hand re-entering frame)
            self._prev_y = y
            self._prev_t = timestamp_sec
            return StrumStatus(
                triggered=False,
                velocity_y=0.0,
                position_y=y,
                in_zone=in_zone,
            )

        velocity_y = (y - self._prev_y) / dt
        self._prev_y = y
        self._prev_t = timestamp_sec

        direction: Optional[str] = None
        if velocity_y >= self.velocity_threshold:
            direction = "DOWN"
        elif self.allow_up_strum and velocity_y <= -self.velocity_threshold:
            direction = "UP"

        # Rearm when hand reverses direction or settles near rest
        if self.require_rearm and (
            abs(velocity_y) < 0.25
            or (direction is not None and direction != self._last_direction)
        ):
            self._armed = True

        cooldown_elapsed = (timestamp_sec - self._last_strum_t) >= self.cooldown_sec
        triggered = (
            in_zone
            and direction is not None
            and cooldown_elapsed
            and (self._armed if self.require_rearm else True)
        )

        if triggered:
            self._last_strum_t = timestamp_sec
            self._last_direction = direction
            if self.require_rearm:
                self._armed = False

        return StrumStatus(
            triggered=triggered,
            velocity_y=velocity_y,
            position_y=y,
            in_zone=in_zone,
            direction=direction if triggered else None,
        )
