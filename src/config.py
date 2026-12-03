"""Configuration loader and typed dataclasses for the virtual guitar."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import yaml


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture settings."""

    device_index: int = 0
    width: int = 1280
    height: int = 720
    flip_horizontal: bool = True


@dataclass(frozen=True)
class MediaPipeConfig:
    """MediaPipe Hands detector thresholds."""

    max_num_hands: int = 2
    model_complexity: int = 1
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    model_path: str = "data/models/hand_landmarker.task"


@dataclass(frozen=True)
class ChordsConfig:
    """Left-hand chord mapping and temporal smoothing."""

    mapping: Dict[int, str]
    smoothing_window: int = 5


@dataclass(frozen=True)
class StrumConfig:
    """Right-hand strum velocity and cooldown settings."""

    velocity_threshold: float = 1.15
    allow_up_strum: bool = True
    pose_gated: bool = True
    cooldown_sec: float = 0.30
    track_landmark: str = "index_tip"
    zone_min_y: float = 0.25
    zone_max_y: float = 0.85
    require_rearm: bool = False


@dataclass(frozen=True)
class CalibrationConfig:
    """Startup baseline calibration parameters."""

    enabled_on_startup: bool = True
    duration_sec: float = 2.5
    min_samples: int = 20
    jitter_multiplier: float = 3.5
    profile_path: str = "data/calibration.json"


@dataclass(frozen=True)
class AudioConfig:
    """Guitar synthesis and pygame mixer settings."""

    sample_rate: int = 44100
    duration_sec: float = 1.8
    strum_spread_sec: float = 0.028
    volume: float = 0.85
    sounds_dir: str = "data/sounds"


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    camera: CameraConfig
    mediapipe: MediaPipeConfig
    chords: ChordsConfig
    strum: StrumConfig
    calibration: CalibrationConfig
    audio: AudioConfig


DEFAULT_CHORD_MAPPING: Dict[int, str] = {
    0: "MUTE",
    1: "C",
    2: "G",
    3: "D",
    4: "Em",
    5: "Am",
}


def load_config(config_path: Path = Path("config.yaml")) -> AppConfig:
    """Load configuration from YAML and validate key thresholds.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated AppConfig instance.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If threshold values are outside valid bounds.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    cam_raw = raw.get("camera", {})
    mp_raw = raw.get("mediapipe", {})
    chords_raw = raw.get("chords", {})
    strum_raw = raw.get("strum", {})
    cal_raw = raw.get("calibration", {})
    audio_raw = raw.get("audio", {})

    raw_mapping = chords_raw.get("mapping", DEFAULT_CHORD_MAPPING)
    chord_mapping = {int(k): str(v) for k, v in raw_mapping.items()}

    config = AppConfig(
        camera=CameraConfig(**cam_raw),
        mediapipe=MediaPipeConfig(**mp_raw),
        chords=ChordsConfig(
            mapping=chord_mapping,
            smoothing_window=int(chords_raw.get("smoothing_window", 5)),
        ),
        strum=StrumConfig(**strum_raw),
        calibration=CalibrationConfig(**cal_raw),
        audio=AudioConfig(**audio_raw),
    )

    _validate_config(config)
    return config


def _validate_config(config: AppConfig) -> None:
    """Validate critical configuration invariants."""
    if config.chords.smoothing_window < 1:
        raise ValueError("chords.smoothing_window must be >= 1")
    if config.strum.velocity_threshold <= 0:
        raise ValueError("strum.velocity_threshold must be > 0")
    if config.strum.cooldown_sec < 0:
        raise ValueError("strum.cooldown_sec must be >= 0")
    if not (0.0 <= config.strum.zone_min_y < config.strum.zone_max_y <= 1.0):
        raise ValueError("strum zone_min_y and zone_max_y must satisfy 0 <= min < max <= 1")
    if config.strum.track_landmark not in ("wrist", "index_tip"):
        raise ValueError("strum.track_landmark must be 'wrist' or 'index_tip'")
    if not (0.0 <= config.audio.volume <= 1.0):
        raise ValueError("audio.volume must be between 0.0 and 1.0")
    if config.calibration.duration_sec <= 0:
        raise ValueError("calibration.duration_sec must be > 0")
