"""Unit tests for configuration loading and validation."""

from pathlib import Path
import pytest

from src.config import load_config


def test_load_default_config() -> None:
    """Default config.yaml loads cleanly with expected chord mappings."""
    cfg = load_config(Path("config.yaml"))
    assert cfg.camera.width == 1280
    assert cfg.chords.mapping[1] == "C"
    assert cfg.chords.mapping[0] == "MUTE"
    assert cfg.strum.velocity_threshold > 0
    assert cfg.audio.sample_rate == 44100


def test_missing_config_raises(tmp_path: Path) -> None:
    """Missing config path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_invalid_strum_zone_raises(tmp_path: Path) -> None:
    """Invalid strum zone bounds raise ValueError."""
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        "strum:\n  zone_min_y: 0.8\n  zone_max_y: 0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="zone_min_y"):
        load_config(bad_cfg)


def test_invalid_track_landmark_raises(tmp_path: Path) -> None:
    """Unsupported track_landmark raises ValueError."""
    bad_cfg = tmp_path / "bad_lm.yaml"
    bad_cfg.write_text(
        "strum:\n  track_landmark: elbow\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="track_landmark"):
        load_config(bad_cfg)
