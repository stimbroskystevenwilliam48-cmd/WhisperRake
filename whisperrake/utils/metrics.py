"""Audio quality metrics and evaluation."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio in dB.

    Args:
        clean: Clean speech
        noisy: Noisy speech

    Returns:
        SNR in dB
    """
    noise = noisy - clean
    snr = 10 * np.log10(np.sum(clean**2) / (np.sum(noise**2) + 1e-8))
    return snr


def compute_pesq(clean: np.ndarray, enhanced: np.ndarray, sr: int = 16000) -> Optional[float]:
    """
    Compute PESQ (Perceptual Evaluation of Speech Quality).

    Args:
        clean: Reference clean speech
        enhanced: Enhanced speech
        sr: Sample rate

    Returns:
        PESQ score (1-5 scale, higher is better) or None if unavailable
    """
    try:
        from pesq import pesq
        score = pesq(sr, clean, enhanced, mode="wb" if sr == 16000 else "nb")
        return score
    except ImportError:
        logger.warning("pesq package not installed. Install with: pip install pesq")
        return None
    except Exception as e:
        logger.warning(f"PESQ computation failed: {e}")
        return None


def compute_stoi(clean: np.ndarray, enhanced: np.ndarray, sr: int = 16000) -> Optional[float]:
    """
    Compute STOI (Short-Time Objective Intelligibility).

    Args:
        clean: Reference clean speech
        enhanced: Enhanced speech
        sr: Sample rate

    Returns:
        STOI score (0-1, higher is better) or None if unavailable
    """
    try:
        from pystoi import stoi
        score = stoi(clean, enhanced, sr)
        return score
    except ImportError:
        logger.warning("pystoi package not installed. Install with: pip install pystoi")
        return None
    except Exception as e:
        logger.warning(f"STOI computation failed: {e}")
        return None
