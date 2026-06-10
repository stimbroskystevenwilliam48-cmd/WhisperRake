"""Asteroid-based speech separation."""

import numpy as np
import torch
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class AsteroidExtractor:
    """Asteroid PyTorch speech separation framework."""

    def __init__(self, model_name: str = "conv_tasnet", device: str = "cpu"):
        """
        Initialize Asteroid extractor.

        Args:
            model_name: Model architecture (conv_tasnet, dprnn, etc.)
            device: 'cpu' or 'cuda'
        """
        try:
            from asteroid.models import ConvTasNet
        except ImportError:
            raise ImportError("Asteroid not installed. Run: pip install asteroid")

        self.device = device
        self.model_name = model_name

        # Load pretrained model
        if model_name == "conv_tasnet":
            self.model = ConvTasNet.from_pretrained("conv_tasnet_on_multispeaker_noisy")
        else:
            logger.warning(f"Using default Conv-TasNet. Model '{model_name}' not pre-configured.")
            self.model = ConvTasNet.from_pretrained("conv_tasnet_on_multispeaker_noisy")

        self.model.to(device)
        self.model.eval()
        logger.info(f"Asteroid model '{model_name}' loaded on {device}")

    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Extract clean speech using Asteroid.

        Args:
            audio: Input audio (mono or stereo)
            sr: Sample rate

        Returns:
            Clean speech audio
        """
        with torch.no_grad():
            # Ensure mono
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=0)

            audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self.device)

            # Separate sources
            separated = self.model.separate(audio_tensor)

            # Return first source (typically speech)
            clean_audio = separated[0, 0].cpu().numpy()

        logger.info(f"Extracted speech from audio of shape {audio.shape}")
        return clean_audio
