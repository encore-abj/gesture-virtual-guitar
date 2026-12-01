"""Unit tests for startup strum calibration."""

import json
from pathlib import Path

from src.calibration import StrumCalibrator
from src.config import CalibrationConfig, StrumConfig
from tests.test_gestures import make_hand


def test_calibration_adapts_zone_and_writes_profile(tmp_path: Path) -> None:
    """Calibration collects samples, centers zone, and saves JSON profile."""
    profile_path = tmp_path / "calibration.json"
    cal_cfg = CalibrationConfig(
        enabled_on_startup=True,
        duration_sec=1.0,
        min_samples=5,
        jitter_multiplier=3.0,
        profile_path=str(profile_path),
    )
    strum_cfg = StrumConfig(
        velocity_threshold=1.0,
        zone_min_y=0.25,
        zone_max_y=0.85,
        track_landmark="index_tip",
    )

    calibrator = StrumCalibrator(cal_cfg, strum_cfg)
    calibrator.start(now_sec=0.0)

    # Hold hand steady around index_tip y = 0.48
    result = None
    for i in range(12):
        t = i * 0.1
        hand = make_hand(index_up=True, base_y=0.60 + (0.005 if i % 2 else 0.0))
        step_result = calibrator.update(hand, now_sec=t)
        if step_result is not None:
            result = step_result
            break

    assert result is not None
    assert result.used_defaults is False
    assert result.sample_count >= 10
    assert 0.45 <= result.neutral_y <= 0.52
    assert profile_path.exists()

    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    assert saved["velocity_threshold"] == result.velocity_threshold


def test_calibration_falls_back_when_hand_absent(tmp_path: Path) -> None:
    """Too few samples during calibration falls back cleanly to config defaults."""
    profile_path = tmp_path / "calibration_default.json"
    cal_cfg = CalibrationConfig(
        duration_sec=0.5,
        min_samples=10,
        profile_path=str(profile_path),
    )
    strum_cfg = StrumConfig(velocity_threshold=1.25, zone_min_y=0.2, zone_max_y=0.8)

    calibrator = StrumCalibrator(cal_cfg, strum_cfg)
    calibrator.start(now_sec=0.0)
    calibrator.update(None, now_sec=0.2)
    result = calibrator.update(None, now_sec=0.6)

    assert result is not None
    assert result.used_defaults is True
    assert result.velocity_threshold == 1.25
    assert result.zone_min_y == 0.2
    assert result.zone_max_y == 0.8
