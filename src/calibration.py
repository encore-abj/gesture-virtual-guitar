"""Startup calibration to adapt strum zone and noise floor to the user."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List, Optional, Sequence

from src.config import CalibrationConfig, StrumConfig
from src.gestures import INDEX_TIP_IDX, WRIST_IDX, Point2D


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated strum thresholds and zone bounds."""

    velocity_threshold: float
    zone_min_y: float
    zone_max_y: float
    baseline_jitter: float
    neutral_y: float
    sample_count: int
    used_defaults: bool = False


class StrumCalibrator:
    """Collects steady-hand baseline samples to calibrate strum detection."""

    def __init__(
        self,
        cal_config: CalibrationConfig,
        strum_config: StrumConfig,
    ) -> None:
        self.cal_config = cal_config
        self.strum_config = strum_config
        self.landmark_idx = (
            WRIST_IDX if strum_config.track_landmark == "wrist" else INDEX_TIP_IDX
        )

        self.active: bool = False
        self.start_time: Optional[float] = None
        self.y_samples: List[float] = []
        self.vel_samples: List[float] = []
        self._prev_y: Optional[float] = None
        self._prev_t: Optional[float] = None

    def start(self, now_sec: float) -> None:
        """Begin or restart a calibration window."""
        self.active = True
        self.start_time = now_sec
        self.y_samples.clear()
        self.vel_samples.clear()
        self._prev_y = None
        self._prev_t = None

    def progress(self, now_sec: float) -> float:
        """Return calibration progress in [0.0, 1.0]."""
        if not self.active or self.start_time is None:
            return 1.0
        elapsed = max(0.0, now_sec - self.start_time)
        return min(1.0, elapsed / self.cal_config.duration_sec)

    def update(
        self,
        right_landmarks: Optional[Sequence[Point2D]],
        now_sec: float,
    ) -> Optional[CalibrationResult]:
        """Record a frame during calibration; returns CalibrationResult when done."""
        if not self.active:
            return None
        if self.start_time is None:
            self.start(now_sec)

        if right_landmarks is not None and len(right_landmarks) > self.landmark_idx:
            y = float(right_landmarks[self.landmark_idx][1])
            self.y_samples.append(y)
            if self._prev_y is not None and self._prev_t is not None:
                dt = now_sec - self._prev_t
                if 1e-4 < dt <= 0.35:
                    self.vel_samples.append(abs(y - self._prev_y) / dt)
            self._prev_y = y
            self._prev_t = now_sec

        if (now_sec - self.start_time) >= self.cal_config.duration_sec:
            return self.finish()

        return None

    def finish(self, force_defaults: bool = False) -> CalibrationResult:
        """Finalize calibration and persist result to JSON."""
        self.active = False

        if force_defaults or len(self.y_samples) < self.cal_config.min_samples:
            result = CalibrationResult(
                velocity_threshold=self.strum_config.velocity_threshold,
                zone_min_y=self.strum_config.zone_min_y,
                zone_max_y=self.strum_config.zone_max_y,
                baseline_jitter=0.0,
                neutral_y=0.5 * (
                    self.strum_config.zone_min_y + self.strum_config.zone_max_y
                ),
                sample_count=len(self.y_samples),
                used_defaults=True,
            )
        else:
            neutral_y = sum(self.y_samples) / len(self.y_samples)
            if self.vel_samples:
                sorted_v = sorted(self.vel_samples)
                p90_idx = min(len(sorted_v) - 1, int(0.90 * len(sorted_v)))
                baseline_jitter = sorted_v[p90_idx]
            else:
                baseline_jitter = 0.0

            adapted_threshold = max(
                self.strum_config.velocity_threshold,
                baseline_jitter * self.cal_config.jitter_multiplier,
            )
            # Cap threshold so noisy webcams never lock out normal strums
            adapted_threshold = round(min(adapted_threshold, 3.5), 3)

            band_half = 0.5 * (
                self.strum_config.zone_max_y - self.strum_config.zone_min_y
            )
            zone_min = max(0.05, round(neutral_y - band_half, 3))
            zone_max = min(0.95, round(neutral_y + band_half, 3))
            if zone_max - zone_min < 0.20:
                zone_min = self.strum_config.zone_min_y
                zone_max = self.strum_config.zone_max_y

            result = CalibrationResult(
                velocity_threshold=adapted_threshold,
                zone_min_y=zone_min,
                zone_max_y=zone_max,
                baseline_jitter=round(baseline_jitter, 4),
                neutral_y=round(neutral_y, 3),
                sample_count=len(self.y_samples),
                used_defaults=False,
            )

        save_calibration(Path(self.cal_config.profile_path), result)
        return result


def save_calibration(path: Path, result: CalibrationResult) -> None:
    """Persist calibration profile to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(result), handle, indent=2)
