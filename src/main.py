"""CLI entrypoint for the Gesture-Controlled Virtual Guitar."""

import argparse
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from src.audio import GuitarAudioEngine
from src.calibration import StrumCalibrator
from src.config import AppConfig, load_config
from src.gestures import ChordSelector, StrumDetector, StrumStatus
from src.overlay import HudOverlay, HudState
from src.vision import HandTracker, draw_hand_skeleton


def run_smoke_test(config: AppConfig) -> None:
    """Verify the audio, gesture, calibration, and HUD pipeline without a webcam."""
    audio = GuitarAudioEngine(
        config.audio,
        chord_names=config.chords.mapping.values(),
        enable_playback=False,
    )
    selector = ChordSelector(config.chords)
    detector = StrumDetector(config.strum)
    calibrator = StrumCalibrator(config.calibration, config.strum)
    overlay = HudOverlay()

    blank = np.zeros((config.camera.height, config.camera.width, 3), dtype=np.uint8)
    calibrator.start(now_sec=0.0)
    cal_result = calibrator.finish(force_defaults=True)
    detector.apply_calibration(
        cal_result.velocity_threshold,
        cal_result.zone_min_y,
        cal_result.zone_max_y,
    )

    state = HudState(
        chord=selector.current_chord,
        finger_count=selector.current_finger_count,
        chord_mapping=config.chords.mapping,
        strum_status=StrumStatus(False, 0.0, None, False),
        velocity_threshold=detector.velocity_threshold,
        zone_min_y=detector.zone_min_y,
        zone_max_y=detector.zone_max_y,
        fps=30.0,
        left_detected=False,
        right_detected=False,
        calibrating=False,
        calibration_progress=1.0,
        strum_flash_active=False,
        hands_swapped=False,
        last_strum_direction="DOWN",
        allow_up_strum=config.strum.allow_up_strum,
        pose_gated=config.strum.pose_gated,
        stop_flash_active=False,
    )
    rendered = overlay.render(blank, state)
    audio.close()
    print(
        f"Smoke test OK | frame={rendered.shape} | "
        f"chords={sorted(audio.wav_paths.keys())}"
    )


def run_live(config: AppConfig, skip_calibration: bool = False) -> None:
    """Run the real-time webcam virtual guitar loop."""
    cap = cv2.VideoCapture(config.camera.device_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {config.camera.device_index}. "
            "Check camera permissions or device_index in config.yaml."
        )

    audio = GuitarAudioEngine(
        config.audio,
        chord_names=config.chords.mapping.values(),
        enable_playback=True,
    )
    tracker = HandTracker(
        config.mediapipe,
        mirrored=config.camera.flip_horizontal,
    )
    selector = ChordSelector(config.chords)
    detector = StrumDetector(config.strum)
    calibrator = StrumCalibrator(config.calibration, config.strum)
    overlay = HudOverlay()

    now = time.perf_counter()
    if config.calibration.enabled_on_startup and not skip_calibration:
        calibrator.start(now)

    prev_frame_t = now
    fps = 0.0
    strum_flash_until = 0.0
    stop_flash_until = 0.0
    last_strum_direction = "DOWN"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if config.camera.flip_horizontal:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(1e-4, now - prev_frame_t)
            prev_frame_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hands = tracker.process_frame(rgb, timestamp_ms=int(now * 1000))
            draw_hand_skeleton(frame, hands.all_hands)

            chord = selector.update(hands.left_landmarks)

            strum_status = StrumStatus(False, 0.0, None, False)
            if calibrator.active:
                cal_result = calibrator.update(hands.right_landmarks, now)
                if cal_result is not None:
                    detector.apply_calibration(
                        cal_result.velocity_threshold,
                        cal_result.zone_min_y,
                        cal_result.zone_max_y,
                    )
            else:
                strum_status = detector.update(hands.right_landmarks, now)
                if strum_status.stop_triggered:
                    audio.stop()
                    stop_flash_until = now + 0.30
                elif strum_status.triggered:
                    last_strum_direction = strum_status.direction or "DOWN"
                    audio.play_chord(chord, direction=last_strum_direction)
                    strum_flash_until = now + 0.22

            state = HudState(
                chord=chord,
                finger_count=selector.current_finger_count,
                chord_mapping=config.chords.mapping,
                strum_status=strum_status,
                velocity_threshold=detector.velocity_threshold,
                zone_min_y=detector.zone_min_y,
                zone_max_y=detector.zone_max_y,
                fps=fps,
                left_detected=hands.left_landmarks is not None,
                right_detected=hands.right_landmarks is not None,
                calibrating=calibrator.active,
                calibration_progress=calibrator.progress(now),
                strum_flash_active=now < strum_flash_until,
                hands_swapped=tracker.swap_hands,
                last_strum_direction=last_strum_direction,
                allow_up_strum=detector.allow_up_strum,
                pose_gated=detector.pose_gated,
                stop_flash_active=now < stop_flash_until,
            )
            overlay.render(frame, state)
            cv2.imshow("Gesture Virtual Guitar", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key == ord("c"):
                calibrator.start(now)
            elif key == ord("s") and calibrator.active:
                cal_result = calibrator.finish(force_defaults=True)
                detector.apply_calibration(
                    cal_result.velocity_threshold,
                    cal_result.zone_min_y,
                    cal_result.zone_max_y,
                )
            elif key == ord(" "):
                audio.play_chord(chord)
                strum_flash_until = now + 0.22
            elif key == ord("h"):
                tracker.swap_hands = not tracker.swap_hands
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        audio.close()


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Gesture-Controlled Virtual Guitar (OpenCV + MediaPipe)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Skip the startup calibration step.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a headless pipeline verification without opening a webcam.",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Load config and launch the virtual guitar."""
    args = parse_args()
    config = load_config(args.config)
    if args.smoke_test:
        run_smoke_test(config)
    else:
        run_live(config, skip_calibration=args.no_calibration)


if __name__ == "__main__":
    main()
