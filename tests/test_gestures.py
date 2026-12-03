"""Unit tests for left-hand chord classification and right-hand strum detection."""

from typing import List

import pytest

from src.config import ChordsConfig, DEFAULT_CHORD_MAPPING, StrumConfig
from src.gestures import (
    INDEX_PIP_IDX,
    INDEX_TIP_IDX,
    MIDDLE_PIP_IDX,
    MIDDLE_TIP_IDX,
    PINKY_MCP_IDX,
    PINKY_PIP_IDX,
    PINKY_TIP_IDX,
    RING_PIP_IDX,
    RING_TIP_IDX,
    THUMB_IP_IDX,
    THUMB_TIP_IDX,
    ChordSelector,
    Point2D,
    StrumDetector,
    count_extended_fingers,
)


def make_hand(
    thumb_up: bool = False,
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    base_y: float = 0.5,
) -> List[Point2D]:
    """Build a synthetic 21-landmark hand for deterministic unit testing."""
    pts: List[Point2D] = [(0.5, base_y + 0.25) for _ in range(21)]
    pts[PINKY_MCP_IDX] = (0.60, base_y + 0.05)

    # Thumb: farther from pinky MCP when extended
    pts[THUMB_IP_IDX] = (0.45, base_y + 0.05)
    pts[THUMB_TIP_IDX] = (0.35, base_y + 0.02) if thumb_up else (0.55, base_y + 0.06)

    finger_flags = [
        (INDEX_PIP_IDX, INDEX_TIP_IDX, 0.45, index_up),
        (MIDDLE_PIP_IDX, MIDDLE_TIP_IDX, 0.50, middle_up),
        (RING_PIP_IDX, RING_TIP_IDX, 0.55, ring_up),
        (PINKY_PIP_IDX, PINKY_TIP_IDX, 0.60, pinky_up),
    ]
    for pip_idx, tip_idx, x, is_up in finger_flags:
        pts[pip_idx] = (x, base_y)
        pts[tip_idx] = (x, base_y - 0.12 if is_up else base_y + 0.08)

    return pts


def test_count_extended_fingers_cases() -> None:
    """Finger counter accurately counts 0 through 5 extended fingers."""
    assert count_extended_fingers(make_hand()) == 0
    assert count_extended_fingers(make_hand(index_up=True)) == 1
    assert count_extended_fingers(make_hand(index_up=True, middle_up=True)) == 2
    assert count_extended_fingers(make_hand(index_up=True, middle_up=True, ring_up=True)) == 3
    assert count_extended_fingers(
        make_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True)
    ) == 4
    assert count_extended_fingers(
        make_hand(thumb_up=True, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
    ) == 5


def test_count_extended_fingers_rejects_short_input() -> None:
    """Fewer than 21 landmarks raises ValueError."""
    with pytest.raises(ValueError):
        count_extended_fingers([(0.5, 0.5)] * 10)


def test_chord_selector_smoothing_filters_glitch() -> None:
    """Single-frame misdetection does not override steady chord selection."""
    selector = ChordSelector(ChordsConfig(mapping=DEFAULT_CHORD_MAPPING, smoothing_window=5))
    one_finger = make_hand(index_up=True)
    three_fingers = make_hand(index_up=True, middle_up=True, ring_up=True)

    assert selector.update(one_finger) == "C"
    assert selector.update(one_finger) == "C"
    assert selector.update(one_finger) == "C"
    # Glitch frame with 3 fingers should keep C via majority vote
    assert selector.update(three_fingers) == "C"


def test_strum_detector_triggers_downward_and_respects_cooldown() -> None:
    """Fast downward motion triggers once, then enforces cooldown."""
    detector = StrumDetector(
        StrumConfig(
            velocity_threshold=1.0,
            cooldown_sec=0.30,
            track_landmark="index_tip",
            zone_min_y=0.25,
            zone_max_y=0.85,
        )
    )

    h1 = make_hand(index_up=True, base_y=0.42)  # index_tip y = 0.30
    h2 = make_hand(index_up=True, base_y=0.57)  # index_tip y = 0.45 -> dy=0.15 in 0.1s => v=1.5
    h3 = make_hand(index_up=True, base_y=0.72)  # index_tip y = 0.60 -> v=1.5 inside cooldown
    h4 = make_hand(index_up=True, base_y=0.82)  # index_tip y = 0.70 -> after cooldown

    s1 = detector.update(h1, timestamp_sec=1.00)
    assert s1.triggered is False

    s2 = detector.update(h2, timestamp_sec=1.10)
    assert s2.triggered is True
    assert s2.direction == "DOWN"
    assert s2.velocity_y == pytest.approx(1.5, rel=1e-3)

    s3 = detector.update(h3, timestamp_sec=1.20)
    assert s3.triggered is False  # Blocked by 0.30s cooldown

    # Move back up slightly then downward after cooldown
    detector.update(make_hand(index_up=True, base_y=0.62), timestamp_sec=1.40)
    s4 = detector.update(h4, timestamp_sec=1.50)
    assert s4.triggered is True
    assert s4.direction == "DOWN"


def test_strum_detector_supports_upward_strum_when_enabled() -> None:
    """Fast upward swipe inside zone triggers an UP strum when enabled."""
    detector = StrumDetector(
        StrumConfig(
            velocity_threshold=1.0,
            allow_up_strum=True,
            cooldown_sec=0.2,
            track_landmark="index_tip",
            zone_min_y=0.30,
            zone_max_y=0.80,
        )
    )

    detector.update(make_hand(index_up=True, base_y=0.72), timestamp_sec=0.0)
    up_status = detector.update(make_hand(index_up=True, base_y=0.52), timestamp_sec=0.1)
    assert up_status.triggered is True
    assert up_status.direction == "UP"
    assert up_status.velocity_y == pytest.approx(-2.0, rel=1e-3)


def test_strum_detector_ignores_upward_when_disabled_and_out_of_zone() -> None:
    """Upward swipes (when disabled) and out-of-zone motion never trigger."""
    detector = StrumDetector(
        StrumConfig(
            velocity_threshold=1.0,
            allow_up_strum=False,
            cooldown_sec=0.2,
            track_landmark="index_tip",
            zone_min_y=0.30,
            zone_max_y=0.80,
        )
    )

    # Upward swipe inside zone (negative vy) ignored when allow_up_strum=False
    detector.update(make_hand(index_up=True, base_y=0.72), timestamp_sec=0.0)
    up_status = detector.update(make_hand(index_up=True, base_y=0.52), timestamp_sec=0.1)
    assert up_status.triggered is False
    assert up_status.velocity_y < 0

    # Downward swipe outside zone (y=0.15 < zone_min_y=0.30)
    detector.update(make_hand(index_up=True, base_y=0.20), timestamp_sec=0.5)
    out_status = detector.update(make_hand(index_up=True, base_y=0.27), timestamp_sec=0.55)
    assert out_status.triggered is False
    assert out_status.in_zone is False
