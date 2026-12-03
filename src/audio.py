"""Guitar chord synthesis (Karplus-Strong) and pygame playback engine."""

from pathlib import Path
from typing import Dict, Iterable, List, Optional
import wave

import numpy as np
import pygame

from src.config import AudioConfig

# Standard guitar open chord voicings (frequencies in Hz, low string to high string)
CHORD_FREQUENCIES: Dict[str, List[float]] = {
    "C": [130.81, 164.81, 196.00, 261.63, 329.63],
    "G": [98.00, 123.47, 146.83, 196.00, 246.94, 392.00],
    "D": [146.83, 220.00, 293.66, 369.99],
    "Em": [82.41, 123.47, 164.81, 196.00, 246.94, 329.63],
    "Am": [110.00, 164.81, 220.00, 261.63, 329.63],
    "F": [87.31, 130.81, 174.61, 220.00, 261.63, 349.23],
}


def synthesize_string(
    frequency_hz: float,
    sample_rate: int = 44100,
    duration_sec: float = 1.8,
    decay: float = 0.996,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize a single plucked guitar string using Karplus-Strong.

    A delay line of length N = sample_rate / frequency_hz is initialized with
    white noise and repeatedly low-pass filtered (averaged with adjacent
    samples) to simulate string harmonics decaying naturally over time.
    """
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")

    total_samples = int(sample_rate * duration_sec)
    period = max(2, int(round(sample_rate / frequency_hz)))
    generator = rng or np.random.default_rng(seed=42)

    # Initial pluck excitation: zero-mean white noise burst
    ring = generator.uniform(-1.0, 1.0, size=period).astype(np.float64)
    ring -= ring.mean()

    output = np.zeros(total_samples, dtype=np.float64)
    output[:period] = ring

    # Process one period block at a time in NumPy for fast synthesis
    for start in range(period, total_samples, period):
        end = min(start + period, total_samples)
        block_len = end - start
        shifted = np.roll(ring, -1)
        ring = decay * 0.5 * (ring + shifted)
        output[start:end] = ring[:block_len]

    return output


def synthesize_chord(
    frequencies: Iterable[float],
    sample_rate: int = 44100,
    duration_sec: float = 1.8,
    strum_spread_sec: float = 0.028,
    direction: str = "DOWN",
) -> np.ndarray:
    """Synthesize a full strummed chord by staggering string onsets."""
    freq_list = list(frequencies)
    if direction.upper() == "UP":
        freq_list.reverse()
    if not freq_list:
        raise ValueError("Chord must contain at least one frequency")

    total_samples = int(sample_rate * duration_sec)
    mix = np.zeros(total_samples, dtype=np.float64)
    spread_samples = int(sample_rate * strum_spread_sec)

    for idx, freq in enumerate(freq_list):
        offset = idx * spread_samples
        if offset >= total_samples:
            break
        remaining_sec = (total_samples - offset) / sample_rate
        rng = np.random.default_rng(seed=100 + idx)
        plucked = synthesize_string(
            freq,
            sample_rate=sample_rate,
            duration_sec=remaining_sec,
            rng=rng,
        )
        usable = min(len(plucked), total_samples - offset)
        mix[offset : offset + usable] += plucked[:usable]

    # Smooth 40ms fade-out tail to prevent click artifacts
    fade_len = min(int(0.04 * sample_rate), total_samples)
    if fade_len > 0:
        mix[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

    peak = np.max(np.abs(mix))
    if peak > 0:
        mix = (mix / peak) * 0.90

    return mix


def save_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Write normalized float samples [-1, 1] to a 16-bit mono WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def generate_chord_bank(
    sounds_dir: Path,
    chord_names: Iterable[str],
    sample_rate: int = 44100,
    duration_sec: float = 1.8,
    strum_spread_sec: float = 0.028,
    overwrite: bool = False,
) -> Dict[str, Path]:
    """Generate and cache WAV files for all configured playable chords."""
    sounds_dir = Path(sounds_dir)
    sounds_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    for chord in chord_names:
        if chord.upper() == "MUTE":
            continue
        if chord not in CHORD_FREQUENCIES:
            continue
        wav_path = sounds_dir / f"{chord}.wav"
        if overwrite or not wav_path.exists():
            samples = synthesize_chord(
                CHORD_FREQUENCIES[chord],
                sample_rate=sample_rate,
                duration_sec=duration_sec,
                strum_spread_sec=strum_spread_sec,
                direction="DOWN",
            )
            save_wav(wav_path, samples, sample_rate=sample_rate)

        up_wav_path = sounds_dir / f"{chord}_up.wav"
        if overwrite or not up_wav_path.exists():
            up_samples = synthesize_chord(
                CHORD_FREQUENCIES[chord],
                sample_rate=sample_rate,
                duration_sec=duration_sec,
                strum_spread_sec=strum_spread_sec,
                direction="UP",
            )
            save_wav(up_wav_path, up_samples, sample_rate=sample_rate)

        paths[chord] = wav_path

    return paths


class GuitarAudioEngine:
    """Manages chord sample loading and low-latency playback via pygame.mixer."""

    def __init__(
        self,
        config: AudioConfig,
        chord_names: Iterable[str],
        enable_playback: bool = True,
    ) -> None:
        self.config = config
        self.sounds_dir = Path(config.sounds_dir)
        self.wav_paths = generate_chord_bank(
            sounds_dir=self.sounds_dir,
            chord_names=chord_names,
            sample_rate=config.sample_rate,
            duration_sec=config.duration_sec,
            strum_spread_sec=config.strum_spread_sec,
        )
        self.sounds: Dict[str, pygame.mixer.Sound] = {}
        self.up_sounds: Dict[str, pygame.mixer.Sound] = {}
        self.mixer_ready = False

        if enable_playback:
            self._init_mixer()

    def _init_mixer(self) -> None:
        """Initialize pygame mixer and preload Sound objects."""
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(
                    frequency=self.config.sample_rate,
                    size=-16,
                    channels=1,
                    buffer=512,
                )
            for chord, wav_path in self.wav_paths.items():
                sound = pygame.mixer.Sound(str(wav_path))
                sound.set_volume(self.config.volume)
                self.sounds[chord] = sound

                up_wav_path = self.sounds_dir / f"{chord}_up.wav"
                if up_wav_path.exists():
                    up_sound = pygame.mixer.Sound(str(up_wav_path))
                    up_sound.set_volume(self.config.volume)
                    self.up_sounds[chord] = up_sound
            self.mixer_ready = True
        except pygame.error:
            self.mixer_ready = False

    def stop(self) -> None:
        """Fade out any currently ringing guitar chords."""
        if self.mixer_ready:
            pygame.mixer.fadeout(80)

    def play_chord(self, chord_name: str, direction: str = "DOWN") -> bool:
        """Play a chord (down or up stroke) or mute active strings."""
        if chord_name.upper() == "MUTE":
            self.stop()
            return False

        sound_bank = self.up_sounds if direction.upper() == "UP" else self.sounds
        sound = sound_bank.get(chord_name) or self.sounds.get(chord_name)
        if not self.mixer_ready or sound is None:
            return False

        sound.play()
        return True

    def close(self) -> None:
        """Cleanly shut down pygame mixer if initialized by this engine."""
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        self.mixer_ready = False
