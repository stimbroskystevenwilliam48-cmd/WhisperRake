"""WhisperRake: Comprehensive toolkit for whisper speech extraction from noise."""

from whisperrake.pipeline import WhisperExtractor, ComparisonPipeline
from whisperrake.extractors import (
    DemucsExtractor,
    AsteroidExtractor,
    VoiceFixerExtractor,
    RNNoiseExtractor,
    DeepFilterNetExtractor,
    SpectralExtractor,
)

__version__ = "0.1.0"
__all__ = [
    "WhisperExtractor",
    "ComparisonPipeline",
    "DemucsExtractor",
    "AsteroidExtractor",
    "VoiceFixerExtractor",
    "RNNoiseExtractor",
    "DeepFilterNetExtractor",
    "SpectralExtractor",
]
