"""Classical spectral subtraction noise reduction."""

import numpy as np
import logging
from scipy import signal

logger = logging.getLogger(__name__)


class SpectralExtractor:
    """Classical spectral subtraction for noise reduction."""

    def __init__(self, noise_duration: float = 1.0, alpha: float = 2.0):
        """
        Initialize Spectral Subtraction extractor.

        Args:
            noise_duration: Duration of initial noise to estimate (seconds)
            alpha: Over-subtraction factor (higher = more aggressive)
        """
        self.noise_duration = noise_duration
        self.alpha = alpha
        logger.info(f"Spectral Subtraction initialized (alpha={alpha})")

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Reduce noise using spectral subtraction.

        Args:
            audio: Input audio
            sr: Sample rate

        Returns:
            Denoised audio
        """
        # Ensure mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=0)

        # Normalize
        audio = audio.astype(np.float32)

        # STFT
        frequencies, times, Sxx = signal.spectrogram(audio, sr=sr, nperseg=512)

        # Estimate noise spectrum from initial segment
        noise_frames = int(self.noise_duration * sr / 512)
        noise_spectrum = np.mean(np.abs(Sxx[:, :noise_frames]), axis=1, keepdims=True)

        # Spectral subtraction
        magnitude = np.abs(Sxx)
        phase = np.angle(Sxx)

        subtracted = magnitude - self.alpha * noise_spectrum
        subtracted = np.maximum(subtracted, 0.1 * magnitude)  # Avoid over-subtraction

        # Reconstruct
        Sxx_clean = subtracted * np.exp(1j * phase)

        # Inverse STFT
        _, denoised = signal.istft(Sxx_clean, sr=sr, nperseg=512)

        logger.info(f"Denoised audio with Spectral Subtraction")
        return denoised
