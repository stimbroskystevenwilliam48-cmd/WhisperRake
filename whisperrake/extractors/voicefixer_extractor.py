"""VoiceFixer-based speech enhancement."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VoiceFixerExtractor:
    """VoiceFixer speech enhancement and restoration."""

    def __init__(self, cuda: bool = False):
        """
        Initialize VoiceFixer extractor.

        Args:
            cuda: Use CUDA if available
        """
        try:
            from voicefixer import VoiceFixer
        except ImportError:
            raise ImportError("VoiceFixer not installed. Run: pip install voicefixer")

        self.voicefixer = VoiceFixer()
        self.cuda = cuda and self.voicefixer.device.type == "cuda"
        logger.info(f"VoiceFixer loaded (CUDA: {self.cuda})")

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Enhance speech using VoiceFixer.

        Args:
            audio: Input audio (mono)
            sr: Sample rate (typically 16000)

        Returns:
            Enhanced speech audio
        """
        # Ensure mono
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=0)

        # VoiceFixer processes in-place
        enhanced = self.voicefixer.restore(audio, sr=sr, cuda=self.cuda)

        logger.info(f"Enhanced speech with VoiceFixer")
        return enhanced
