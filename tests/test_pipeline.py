"""Integration tests for HUD overlay and headless pipeline smoke test."""

from pathlib import Path

import numpy as np

from src.config import load_config
from src.gestures import StrumStatus
from src.main import run_smoke_test
from src.overlay import HudOverlay, HudState


def test_hud_overlay_renders_without_error() -> None:
    """HUD overlay draws onto a blank 720p frame without altering shape."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    overlay = HudOverlay()
    state = HudState(
        chord="G",
        finger_count=2,
        chord_mapping={0: "MUTE", 1: "C", 2: "G"},
        strum_status=StrumStatus(
            triggered=True, velocity_y=1.8, position_y=0.5, in_zone=True
        ),
        velocity_threshold=1.15,
        zone_min_y=0.25,
        zone_max_y=0.85,
        fps=29.8,
        left_detected=True,
        right_detected=True,
        calibrating=True,
        calibration_progress=0.5,
        strum_flash_active=True,
        hands_swapped=False,
    )
    out = overlay.render(frame, state)
    assert out.shape == (720, 1280, 3)
    assert int(out.sum()) > 0


def test_smoke_test_pipeline() -> None:
    """Headless smoke test executes cleanly with default config."""
    cfg = load_config(Path("config.yaml"))
    run_smoke_test(cfg)
