"""Unit tests for Karplus-Strong guitar synthesis and audio engine."""

from pathlib import Path
import wave

import numpy as np
import pytest

from src.audio import (
    CHORD_FREQUENCIES,
    GuitarAudioEngine,
    generate_chord_bank,
    synthesize_chord,
    synthesize_string,
)
from src.config import AudioConfig


def test_synthesize_string_length_and_decay() -> None:
    """Synthesized string has expected sample count and decays over time."""
    samples = synthesize_string(220.0, sample_rate=44100, duration_sec=1.0)
    assert len(samples) == 44100
    early_rms = float(np.sqrt(np.mean(samples[:4410] ** 2)))
    late_rms = float(np.sqrt(np.mean(samples[-4410:] ** 2)))
    assert early_rms > late_rms > 0.0


def test_synthesize_string_rejects_nonpositive_freq() -> None:
    """Zero or negative frequency raises ValueError."""
    with pytest.raises(ValueError):
        synthesize_string(0.0)


def test_synthesize_chord_normalized_and_bounded() -> None:
    """Chord waveform stays within [-1, 1] without clipping and differs by direction."""
    down = synthesize_chord(
        CHORD_FREQUENCIES["C"], sample_rate=44100, duration_sec=0.5, direction="DOWN"
    )
    up = synthesize_chord(
        CHORD_FREQUENCIES["C"], sample_rate=44100, duration_sec=0.5, direction="UP"
    )
    assert len(down) == 22050
    assert np.max(np.abs(down)) <= 0.91
    assert not np.allclose(down, up)


def test_generate_chord_bank_writes_valid_wavs(tmp_path: Path) -> None:
    """Chord bank skips MUTE and generates valid down/up 16-bit mono WAV files."""
    paths = generate_chord_bank(
        sounds_dir=tmp_path,
        chord_names=["MUTE", "C", "G"],
        sample_rate=22050,
        duration_sec=0.4,
    )
    assert set(paths.keys()) == {"C", "G"}
    for chord, wav_path in paths.items():
        assert wav_path.exists()
        assert (tmp_path / f"{chord}_up.wav").exists()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 22050
            assert wf.getnframes() > 0


def test_audio_engine_headless_mode(tmp_path: Path) -> None:
    """Audio engine generates WAVs even when playback is disabled."""
    cfg = AudioConfig(
        sample_rate=22050,
        duration_sec=0.3,
        sounds_dir=str(tmp_path),
    )
    engine = GuitarAudioEngine(cfg, chord_names=["MUTE", "C", "Am"], enable_playback=False)
    assert set(engine.wav_paths.keys()) == {"C", "Am"}
    assert engine.play_chord("MUTE") is False
    assert engine.play_chord("C") is False
