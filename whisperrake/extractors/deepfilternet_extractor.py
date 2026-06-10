"""DeepFilterNet-based neural network noise filtering."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DeepFilterNetExtractor:
    """DeepFilterNet neural network noise suppression."""

    def __init__(self, device: str = "cpu"):
        """
        Initialize DeepFilterNet extractor.

        Args:
            device: 'cpu' or 'cuda'
        """
        try:
            from df.enhance import enhance, init_df
        except ImportError:
            raise ImportError(
                "DeepFilterNet not installed. Run: pip install deepfilternet"
            )

        self.enhance_func = enhance
        self.init_df_func = init_df
        self.device = device
        self.model, self.df_state, _ = self.init_df_func()
        logger.info(f"DeepFilterNet loaded on {device}")

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Enhance speech using DeepFilterNet.

        Args:
            audio: Input audio (mono, 16kHz preferred)
            sr: Sample rate

        Returns:
            Enhanced speech audio
        """
        # Ensure mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=0)

        # Normalize
        audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 1.0:
            audio = audio / np.max(np.abs(audio))

        # Enhance
        enhanced, _ = self.enhance_func(self.model, self.df_state, audio)

        logger.info(f"Enhanced speech with DeepFilterNet")
        return enhanced
