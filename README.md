# Gesture-Controlled Virtual Guitar

A real-time computer vision air-guitar instrument built with **OpenCV**, **MediaPipe Hands**, **NumPy**, and **Pygame**. Use your left hand to fret chords by finger count and your right hand to strum downward across virtual guitar strings—complete with Karplus-Strong plucked-string audio synthesis, startup calibration, live HUD overlays, and a YAML configuration file.

---

## Problem Statement

Learning or prototyping musical interfaces often requires physical hardware (MIDI controllers, guitars, or motion sensors). This project turns any standard laptop webcam into a responsive, touchless virtual guitar by translating real-time 21-point hand landmarks into chord voicings and velocity-triggered strums.

---

## Features

- **Left-Hand Chord Selection:** Maps raised finger count (`0`–`5`) to open guitar chords (`MUTE`, `C`, `G`, `D`, `Em`, `Am`) using mirror-invariant thumb geometry and a sliding-window majority vote to prevent frame-to-frame flicker.
- **Right-Hand Pose-Gated Strumming:** Tracks vertical landmark velocity (`dy / dt`) inside the strum zone while gating direction by right-hand finger pose (**2 fingers** = `DOWN` strum, **4 fingers** = `UP` strum, **Fist** = `STOP / MUTE`), preventing accidental triggers when resetting your hand.
- **Realistic Karplus-Strong Guitar Synthesis:** Synthesizes 16-bit mono chord `.wav` files offline using a damped delay-line string model with staggered string onsets (`28 ms` strum roll), played with low latency via `pygame.mixer`.
- **Interactive Startup Calibration:** Measures your natural hand height and ambient tracking jitter over a 2.5-second baseline window, dynamically adapting the strum zone and velocity threshold (`data/calibration.json`).
- **Real-Time OpenCV HUD:** Displays the active chord, finger legend, animated virtual strings & `"STRUM!"` flash, live vertical velocity meter, FPS counter, and hand-tracking status.
- **Externalized Threshold Config:** Tune camera resolution, MediaPipe confidences, chord mappings, strum sensitivity, and audio settings in `config.yaml` without touching Python code.

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| Computer Vision | `opencv-python` (`5.1.0.95`) | Webcam capture, mirroring, HUD & skeleton rendering |
| Hand Tracking | `mediapipe` (`1.2.3`, Tasks `HandLandmarker`) | 21-point 2D hand landmark detection & handedness |
| DSP & Audio | `numpy` (`2.0.2`), `pygame` (`2.6.1`) | Karplus-Strong string synthesis & low-latency playback |
| Configuration | `PyYAML` (`6.0.3`) | Typed YAML config loading & invariant validation |
| Testing | `pytest` (`8.4.2`) | Unit and headless integration tests |

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam Feed (OpenCV)"] --> MP["MediaPipe HandLandmarker"]
    MP --> Left["Left Hand Landmarks"]
    MP --> Right["Right Hand Landmarks"]
    Left --> Chord["ChordSelector (Finger Count + Smoothing)"]
    Right --> Cal["StrumCalibrator (Baseline Noise & Zone)"]
    Cal --> Strum["StrumDetector (Velocity + Cooldown)"]
    Chord --> Audio["GuitarAudioEngine (Karplus-Strong + Pygame)"]
    Strum --> Audio
    Chord --> HUD["HudOverlay (Chord, Strings, Velocity, FPS)"]
    Strum --> HUD
    Cfg["config.yaml"] --> Chord
    Cfg --> Strum
    Cfg --> Cal
    Cfg --> Audio
```

---

## Project Structure

```text
gesture-virtual-guitar/
├── config.yaml              # Gesture thresholds, chord map, camera & audio settings
├── requirements.txt         # Pinned Python dependencies
├── .gitignore
├── README.md
├── data/
│   ├── models/              # MediaPipe hand_landmarker.task (auto-downloaded)
│   └── sounds/              # Generated Karplus-Strong chord .wav files
├── src/
│   ├── __init__.py
│   ├── config.py            # YAML loader & typed dataclasses with validation
│   ├── audio.py             # Karplus-Strong string synthesis & pygame engine
│   ├── gestures.py          # Finger counter, ChordSelector, StrumDetector
│   ├── calibration.py       # Startup baseline calibrator & JSON persistence
│   ├── vision.py            # MediaPipe HandLandmarker VIDEO-mode wrapper
│   ├── overlay.py           # OpenCV HUD renderer
│   └── main.py              # CLI & real-time webcam loop
└── tests/
    ├── test_config.py
    ├── test_audio.py
    ├── test_gestures.py
    ├── test_calibration.py
    └── test_pipeline.py
```

---

## Setup Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/encore-abj/gesture-virtual-guitar.git
   cd gesture-virtual-guitar
   ```

2. **Create and activate a Python virtual environment** *(tested on Python 3.9; compatible with Python 3.9–3.12)*
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install pinned dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run tests & headless smoke test**
   ```bash
   pytest -v
   python -m src.main --smoke-test
   ```

---

## Usage

Launch the live webcam virtual guitar (auto-downloads `hand_landmarker.task` on first run):

```bash
python -m src.main
```

Optional flags:
- `--config path/to/config.yaml` — use a custom threshold config file
- `--no-calibration` — skip the startup calibration step
- `--smoke-test` — verify audio synthesis, calibration, and HUD rendering without a webcam

### Controls

| Key | Action |
| :--- | :--- |
| `Q` / `ESC` | Quit application |
| `C` | Start/restart calibration (hold strumming hand steady for 2.5s) |
| `S` | Skip active calibration and apply defaults |
| `Space` | Test strum the currently selected chord |
| `H` | Swap Left/Right hand assignments if camera mirroring differs |

### Default Left-Hand Chord Map (`config.yaml`)

| Extended Fingers | Chord |
| :---: | :--- |
| `0` (Fist) | `MUTE` (fade out active chord) |
| `1` (Index) | `C` Major |
| `2` | `G` Major |
| `3` | `D` Major |
| `4` | `Em` (E Minor) |
| `5` (Open Palm) | `Am` (A Minor) |

---

## Screenshots

> Add screenshots after running locally with your webcam:
>
> - `docs/screenshots/calibration.png` — *Startup calibration progress banner*
> - `docs/screenshots/playing_chord.png` — *Active chord detection & downward strum flash*

---

## Results & Verification

- **Automated Test Suite:** `21/21` `pytest` tests passing across config validation, Karplus-Strong down/up synthesis & WAV verification, finger counting & chord smoothing, pose-gated strum velocity/cooldown/fist-stop logic, calibration adaptation, and HUD rendering.
- **Headless Pipeline Smoke Test:** Verified end-to-end execution (`python -m src.main --smoke-test`) producing `720x1280x3` rendered HUD frames and 5 synthesized chord banks (`Am`, `C`, `D`, `Em`, `G` with both down-stroke and up-stroke WAVs).
- **Low-Latency Design:** Audio assets are pre-synthesized once and cached in `data/sounds/` so runtime strums trigger preloaded `pygame.mixer.Sound` buffers (`512`-sample buffer) without synthesis stalls.

---

## Future Improvements

- **Rhythm Pattern & Palm-Mute Detection:** Detect muted palm-chop gestures and dynamic strum velocity-to-volume mapping.
- **Chord Shape Classification:** Train a lightweight MLP or k-NN classifier on normalized relative hand landmarks to recognize real guitar chord shapes (e.g., power chords, barre chords, 7th chords) beyond finger count.
- **Individual String Picking:** Split the strum zone into 6 horizontal string hitboxes so individual notes can be plucked for arpeggios.
- **MIDI Output:** Emit live MIDI events (`mido` / `python-rtmidi`) to drive DAWs and virtual instruments.
