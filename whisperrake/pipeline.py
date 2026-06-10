"""Main pipeline for whisper extraction."""

import numpy as np
import logging
from typing import Optional, Dict, List
from pathlib import Path

from whisperrake.utils import load_audio, save_audio, compute_pesq, compute_stoi, compute_snr
from whisperrake.extractors import (
    DemucsExtractor,
    AsteroidExtractor,
    VoiceFixerExtractor,
    RNNoiseExtractor,
    DeepFilterNetExtractor,
    SpectralExtractor,
)

logger = logging.getLogger(__name__)


class WhisperExtractor:
    """Main interface for whisper extraction."""

    def __init__(self, method: str = "demucs", device: str = "cpu"):
        """
        Initialize WhisperExtractor.

        Args:
            method: Extraction method (demucs, asteroid, voicefixer, rnnoise, deepfilternet, spectral)
            device: 'cpu' or 'cuda'
        """
        self.method = method
        self.device = device
        self.extractor = self._initialize_extractor(method, device)

    def _initialize_extractor(self, method: str, device: str):
        """Initialize the appropriate extractor."""
        if method == "demucs":
            return DemucsExtractor(device=device)
        elif method == "asteroid":
            return AsteroidExtractor(device=device)
        elif method == "voicefixer":
            return VoiceFixerExtractor(cuda=device == "cuda")
        elif method == "rnnoise":
            return RNNoiseExtractor()
        elif method == "deepfilternet":
            return DeepFilterNetExtractor(device=device)
        elif method == "spectral":
            return SpectralExtractor()
        else:
            raise ValueError(f"Unknown method: {method}")

    def extract_file(
        self, input_path: str, output_path: Optional[str] = None, sr: int = 16000
    ) -> np.ndarray:
        """
        Extract whisper from audio file.

        Args:
            input_path: Input audio file
            output_path: Output audio file (optional)
            sr: Sample rate

        Returns:
            Extracted audio
        """
        # Load audio
        audio, native_sr = load_audio(input_path, sr=sr)

        # Extract
        extracted = self.extractor.extract(audio, sr=sr)

        # Save if output path provided
        if output_path:
            save_audio(extracted, output_path, sr=sr)

        return extracted

    def extract_array(
        self, audio: np.ndarray, sr: int = 16000
    ) -> np.ndarray:
        """
        Extract whisper from audio array.

        Args:
            audio: Input audio array
            sr: Sample rate

        Returns:
            Extracted audio
        """
        return self.extractor.extract(audio, sr=sr)


class ComparisonPipeline:
    """Compare multiple extraction methods."""

    def __init__(self, audio_file: str, sr: int = 16000):
        """
        Initialize comparison pipeline.

        Args:
            audio_file: Input audio file
            sr: Sample rate
        """
        self.audio_file = audio_file
        self.sr = sr
        self.audio, _ = load_audio(audio_file, sr=sr)
        self.results: Dict[str, np.ndarray] = {}
        self.metrics: Dict[str, Dict[str, float]] = {}

    def compare_all(self, methods: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Compare all extraction methods.

        Args:
            methods: List of methods to compare (None = all)

        Returns:
            Dictionary of extracted audio per method
        """
        if methods is None:
            methods = [
                "demucs",
                "asteroid",
                "voicefixer",
                "rnnoise",
                "deepfilternet",
                "spectral",
            ]

        for method in methods:
            try:
                logger.info(f"Running {method}...")
                extractor = WhisperExtractor(method=method)
                extracted = extractor.extract_array(self.audio, sr=self.sr)
                self.results[method] = extracted
            except Exception as e:
                logger.error(f"Failed to extract with {method}: {e}")

        return self.results

    def compute_metrics(
        self, reference: Optional[np.ndarray] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute quality metrics for extracted audio.

        Args:
            reference: Reference clean audio (optional)

        Returns:
            Dictionary of metrics per method
        """
        for method, extracted in self.results.items():
            self.metrics[method] = {}

            if reference is not None:
                self.metrics[method]["pesq"] = compute_pesq(reference, extracted, self.sr)
                self.metrics[method]["stoi"] = compute_stoi(reference, extracted, self.sr)

        return self.metrics

    def save_results(self, output_dir: str) -> None:
        """
        Save extracted audio for all methods.

        Args:
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for method, audio in self.results.items():
            output_path = output_dir / f"{method}_extracted.wav"
            save_audio(audio, str(output_path), sr=self.sr)
            logger.info(f"Saved {method} results to {output_path}")

    def plot_results(self) -> None:
        """
        Plot comparison of extracted audio.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not installed. Cannot plot results.")
            return

        n_methods = len(self.results)
        fig, axes = plt.subplots(n_methods + 1, 1, figsize=(12, 3 * (n_methods + 1)))

        # Plot original
        axes[0].plot(self.audio)
        axes[0].set_title("Original Audio")
        axes[0].set_ylabel("Amplitude")

        # Plot extracted
        for idx, (method, extracted) in enumerate(self.results.items()):
            axes[idx + 1].plot(extracted)
            axes[idx + 1].set_title(f"{method.upper()} Extracted")
            axes[idx + 1].set_ylabel("Amplitude")

        axes[-1].set_xlabel("Sample")
        plt.tight_layout()
        plt.savefig("comparison_results.png", dpi=150)
        logger.info("Saved comparison plot to comparison_results.png")
        plt.close()
