"""Audio preprocessing utilities."""

import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)


def normalize_audio(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """
    Normalize audio to target loudness.

    Args:
        audio: Input audio
        target_db: Target loudness in dB

    Returns:
        Normalized audio
    """
    # Compute current loudness
    S = librosa.feature.melspectrogram(y=audio)
    S_db = librosa.power_to_db(S, ref=np.max)
    current_db = np.mean(S_db)

    # Adjust gain
    gain_db = target_db - current_db
    gain_linear = 10 ** (gain_db / 20)

    normalized = audio * gain_linear

    # Prevent clipping
    max_val = np.max(np.abs(normalized))
    if max_val > 1.0:
        normalized = normalized / max_val

    logger.info(f"Normalized audio from {current_db:.1f}dB to {target_db:.1f}dB")
    return normalized


def resample_audio(audio: np.ndarray, sr_orig: int, sr_target: int) -> np.ndarray:
    """
    Resample audio.

    Args:
        audio: Input audio
        sr_orig: Original sample rate
        sr_target: Target sample rate

    Returns:
        Resampled audio
    """
    if sr_orig == sr_target:
        return audio

    resampled = librosa.resample(audio, orig_sr=sr_orig, target_sr=sr_target)
    logger.info(f"Resampled audio from {sr_orig}Hz to {sr_target}Hz")
    return resampled
