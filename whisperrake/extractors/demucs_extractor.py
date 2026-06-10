"""Demucs-based audio extraction."""

import numpy as np
import torch
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DemucsExtractor:
    """Facebook AI's Demucs source separation."""

    def __init__(self, model_name: str = "demucs_quantized", device: str = "cpu"):
        """
        Initialize Demucs extractor.

        Args:
            model_name: Model to use (demucs, demucs_quantized, demucs_1, etc.)
            device: 'cpu' or 'cuda'
        """
        try:
            from demucs.pretrained import get_model
        except ImportError:
            raise ImportError("Demucs not installed. Run: pip install demucs")

        self.device = device
        self.model = get_model(model_name)
        self.model.to(device)
        self.model.eval()
        logger.info(f"Demucs model '{model_name}' loaded on {device}")

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Extract clean speech from noisy audio using Demucs.

        Args:
            audio: Input audio (mono or stereo) shape (channels, samples)
            sr: Sample rate

        Returns:
            Clean speech audio
        """
        # Convert to tensor and move to device
        with torch.no_grad():
            # Ensure stereo format
            if len(audio.shape) == 1:
                audio = np.stack([audio, audio])
            elif audio.shape[0] > 2:
                audio = audio[:2]  # Keep only 2 channels

            audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self.device)

            # Run separation
            stems = self.model.separate(audio_tensor)

            # Extract vocals (typically index 0)
            vocals = stems[0, 0].cpu().numpy()  # Shape: (samples,)

        logger.info(f"Extracted vocals from audio of shape {audio.shape}")
        return vocals

    def extract_with_shifts(self, audio: np.ndarray, sr: int = 16000, shifts: int = 1) -> np.ndarray:
        """
        Extract with time-shifting for improved stability.

        Args:
            audio: Input audio
            sr: Sample rate
            shifts: Number of shifts to average

        Returns:
            Enhanced clean speech
        """
        results = []
        for shift in range(shifts):
            rotated = np.roll(audio, shift * sr // 2, axis=1)
            extracted = self.extract(rotated, sr)
            results.append(np.roll(extracted, -shift * sr // 2))

        return np.mean(np.array(results), axis=0)
