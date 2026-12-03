"""OpenCV HUD overlay for chord display, strum indicator, FPS, and calibration."""

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np

from src.gestures import StrumStatus


@dataclass(frozen=True)
class HudState:
    """Snapshot of application state rendered onto the webcam frame."""

    chord: str
    finger_count: int
    chord_mapping: Dict[int, str]
    strum_status: StrumStatus
    velocity_threshold: float
    zone_min_y: float
    zone_max_y: float
    fps: float
    left_detected: bool
    right_detected: bool
    calibrating: bool
    calibration_progress: float
    strum_flash_active: bool
    hands_swapped: bool
    last_strum_direction: str = "DOWN"
    allow_up_strum: bool = True
    pose_gated: bool = True
    stop_flash_active: bool = False


class HudOverlay:
    """Draws the virtual guitar heads-up display onto BGR video frames."""

    def render(self, frame: np.ndarray, state: HudState) -> np.ndarray:
        """Render HUD elements in-place on a copy-safe frame and return it."""
        height, width = frame.shape[:2]

        self._draw_strum_zone(frame, width, height, state)
        self._draw_chord_card(frame, state)
        self._draw_status_badge(frame, width, state)
        self._draw_velocity_meter(frame, width, height, state)

        if state.calibrating:
            self._draw_calibration_banner(frame, width, state.calibration_progress)

        self._draw_controls_bar(frame, width, height, state.hands_swapped)
        return frame

    def _draw_strum_zone(
        self,
        frame: np.ndarray,
        width: int,
        height: int,
        state: HudState,
    ) -> None:
        """Draw virtual guitar strings and flash effect on the right half."""
        x1 = int(width * 0.52)
        x2 = int(width * 0.92)
        y1 = int(height * state.zone_min_y)
        y2 = int(height * state.zone_max_y)

        overlay = frame.copy()
        if state.stop_flash_active:
            zone_color = (60, 70, 220)
            alpha = 0.28
            border_color = (100, 120, 255)
        elif state.strum_flash_active:
            zone_color = (50, 210, 120)
            alpha = 0.28
            border_color = (80, 255, 160)
        else:
            zone_color = (55, 65, 80)
            alpha = 0.16
            border_color = (140, 160, 180)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), zone_color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)

        # Six virtual guitar strings across the strum zone
        for i in range(6):
            sy = y1 + int(((i + 1) / 7.0) * max(1, y2 - y1))
            string_color = (120, 255, 190) if state.strum_flash_active else (180, 195, 210)
            thickness = 2 if state.strum_flash_active else 1
            cv2.line(frame, (x1 + 10, sy), (x2 - 10, sy), string_color, thickness)

        if state.stop_flash_active:
            label = "STOPPED (FIST)"
        elif state.strum_flash_active:
            label = f"{state.last_strum_direction} STRUM!"
        elif state.pose_gated:
            label = "STRUM ZONE (2F: DOWN | 4F: UP | Fist: STOP)"
        elif state.allow_up_strum:
            label = "STRUM ZONE (Up / Down)"
        else:
            label = "STRUM ZONE (Downward)"
        cv2.putText(
            frame,
            label,
            (x1 + 10, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if state.pose_gated and not state.strum_flash_active and not state.stop_flash_active else 0.65,
            border_color,
            2,
            cv2.LINE_AA,
        )

        if state.pose_gated:
            pose_colors = {
                "DOWN": (80, 255, 160),
                "UP": (80, 220, 255),
                "STOP": (100, 120, 255),
                "NEUTRAL": (175, 185, 195),
            }
            pose = state.strum_status.pose
            pose_color = pose_colors.get(pose, (175, 185, 195))
            cv2.putText(
                frame,
                f"Strum Pose: {pose}",
                (x1 + 10, min(height - 44, y2 + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                pose_color,
                2,
                cv2.LINE_AA,
            )

    def _draw_chord_card(self, frame: np.ndarray, state: HudState) -> None:
        """Draw top-left current chord display and finger-to-chord legend."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (16, 16), (340, 165), (20, 24, 32), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (16, 16), (340, 165), (90, 180, 255), 2)

        cv2.putText(
            frame,
            "CURRENT CHORD",
            (30, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (170, 195, 220),
            1,
            cv2.LINE_AA,
        )

        chord_color = (140, 140, 160) if state.chord == "MUTE" else (80, 235, 255)
        cv2.putText(
            frame,
            state.chord,
            (30, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.9,
            chord_color,
            4,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"Fingers: {state.finger_count}",
            (205, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (230, 235, 245),
            2,
            cv2.LINE_AA,
        )

        legend = "  ".join(
            f"{k}:{v}" for k, v in sorted(state.chord_mapping.items())
        )
        cv2.putText(
            frame,
            legend[:42],
            (26, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (190, 200, 215),
            1,
            cv2.LINE_AA,
        )

    def _draw_status_badge(
        self,
        frame: np.ndarray,
        width: int,
        state: HudState,
    ) -> None:
        """Draw FPS counter and left/right hand tracking status."""
        x1 = max(360, width - 270)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, 16), (width - 16, 98), (20, 24, 32), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        cv2.putText(
            frame,
            f"FPS: {state.fps:4.1f}",
            (x1 + 14, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (120, 245, 160),
            2,
            cv2.LINE_AA,
        )

        left_txt = "L: OK" if state.left_detected else "L: --"
        right_txt = "R: OK" if state.right_detected else "R: --"
        left_col = (255, 205, 80) if state.left_detected else (130, 135, 145)
        right_col = (80, 235, 140) if state.right_detected else (130, 135, 145)

        cv2.putText(
            frame, left_txt, (x1 + 14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, left_col, 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, right_txt, (x1 + 125, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, right_col, 2, cv2.LINE_AA
        )

    def _draw_velocity_meter(
        self,
        frame: np.ndarray,
        width: int,
        height: int,
        state: HudState,
    ) -> None:
        """Draw vertical downward-velocity meter next to the strum zone."""
        bar_x1 = int(width * 0.94)
        bar_x2 = int(width * 0.965)
        bar_y1 = int(height * state.zone_min_y)
        bar_y2 = int(height * state.zone_max_y)
        bar_h = max(20, bar_y2 - bar_y1)

        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (90, 100, 115), 2)

        max_vel = max(state.velocity_threshold * 1.6, 0.1)
        speed_y = abs(state.strum_status.velocity_y)
        ratio = min(1.0, speed_y / max_vel)
        fill_h = int(ratio * bar_h)

        fill_color = (
            (80, 255, 140)
            if speed_y >= state.velocity_threshold
            else (60, 185, 255)
        )
        if fill_h > 0:
            cv2.rectangle(
                frame,
                (bar_x1 + 2, bar_y2 - fill_h),
                (bar_x2 - 2, bar_y2 - 2),
                fill_color,
                -1,
            )

        # Threshold marker line across meter
        thresh_ratio = min(1.0, state.velocity_threshold / max_vel)
        thresh_y = bar_y2 - int(thresh_ratio * bar_h)
        cv2.line(frame, (bar_x1 - 6, thresh_y), (bar_x2 + 6, thresh_y), (0, 220, 255), 2)

    def _draw_calibration_banner(
        self,
        frame: np.ndarray,
        width: int,
        progress: float,
    ) -> None:
        """Show calibration countdown and progress bar."""
        bx1 = int(width * 0.28)
        bx2 = int(width * 0.72)
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx1, 16), (bx2, 92), (25, 45, 70), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (bx1, 16), (bx2, 92), (90, 210, 255), 2)

        pct = int(progress * 100)
        cv2.putText(
            frame,
            f"CALIBRATING: Hold strum hand steady ({pct}%) [S] Skip",
            (bx1 + 14, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )

        bar_x1, bar_x2 = bx1 + 16, bx2 - 16
        fill_x = bar_x1 + int(progress * (bar_x2 - bar_x1))
        cv2.rectangle(frame, (bar_x1, 58), (bar_x2, 76), (70, 90, 115), -1)
        if fill_x > bar_x1:
            cv2.rectangle(frame, (bar_x1, 58), (fill_x, 76), (80, 230, 160), -1)

    def _draw_controls_bar(
        self,
        frame: np.ndarray,
        width: int,
        height: int,
        hands_swapped: bool,
    ) -> None:
        """Draw bottom keyboard shortcut legend."""
        swap_tag = "ON" if hands_swapped else "OFF"
        text = (
            f"[Q/ESC] Quit  |  [C] Recalibrate  |  [Space] Test Strum  |  "
            f"[H] Swap Hands ({swap_tag})"
        )
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, height - 34), (width, height), (15, 18, 24), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(
            frame,
            text,
            (16, height - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (205, 215, 225),
            1,
            cv2.LINE_AA,
        )
