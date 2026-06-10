"""Audio loading and saving utilities."""

import numpy as np
import librosa
import soundfile as sf
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


def load_audio(file_path: str, sr: int = 16000, mono: bool = True) -> Tuple[np.ndarray, int]:
    """
    Load audio file.

    Args:
        file_path: Path to audio file
        sr: Target sample rate (None to use native)
        mono: Convert to mono if True

    Returns:
        Tuple of (audio, sample_rate)
    """
    try:
        audio, native_sr = librosa.load(file_path, sr=sr, mono=mono)
        logger.info(f"Loaded audio from {file_path} at {native_sr}Hz")
        return audio, native_sr
    except Exception as e:
        logger.error(f"Failed to load audio: {e}")
        raise


def save_audio(audio: np.ndarray, file_path: str, sr: int = 16000) -> None:
    """
    Save audio to file.

    Args:
        audio: Audio array
        file_path: Output file path
        sr: Sample rate
    """
    try:
        sf.write(file_path, audio, sr)
        logger.info(f"Saved audio to {file_path}")
    except Exception as e:
        logger.error(f"Failed to save audio: {e}")
        raise
