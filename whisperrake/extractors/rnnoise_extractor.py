"""RNNoise-based real-time noise suppression."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class RNNoiseExtractor:
    """RNNoise real-time noise suppression."""

    def __init__(self):
        """
        Initialize RNNoise extractor.
        """
        try:
            import rnnoise
        except ImportError:
            raise ImportError(
                "RNNoise not installed. "
                "Install via: pip install rnnoise-python or build from source"
            )

        self.rnnoise = rnnoise
        logger.info("RNNoise loaded")

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Suppress noise using RNNoise.

        Args:
            audio: Input audio (mono, 16kHz)
            sr: Sample rate (must be 16000)

        Returns:
            Denoised audio
        """
        if sr != 16000:
            logger.warning(f"RNNoise requires 16kHz audio. Got {sr}Hz. Resampling required.")

        # Ensure mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=0)

        # Convert to float32 if needed
        audio = audio.astype(np.float32)

        # Process in frames
        frame_size = 480  # RNNoise frame size
        denoised = np.zeros_like(audio)

        state = self.rnnoise.DenoiseState()

        for i in range(0, len(audio) - frame_size, frame_size):
            frame = audio[i : i + frame_size]
            denoised_frame = state.process_frame(frame)
            denoised[i : i + frame_size] = denoised_frame

        logger.info(f"Denoised audio with RNNoise")
        return denoised
