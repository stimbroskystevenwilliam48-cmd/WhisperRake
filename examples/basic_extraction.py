#!/usr/bin/env python3
"""Basic extraction example."""

import argparse
import logging
from pathlib import Path

from whisperrake import WhisperExtractor
from whisperrake.utils import load_audio, save_audio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Extract whisper from noisy audio")
    parser.add_argument("--input", required=True, help="Input audio file")
    parser.add_argument("--output", help="Output audio file")
    parser.add_argument(
        "--method",
        default="demucs",
        choices=[
            "demucs",
            "asteroid",
            "voicefixer",
            "rnnoise",
            "deepfilternet",
            "spectral",
        ],
        help="Extraction method",
    )
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")

    args = parser.parse_args()

    # Set output path if not provided
    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.parent / f"{input_path.stem}_extracted.wav")

    logger.info(f"Extracting whisper using {args.method}...")

    # Create extractor
    extractor = WhisperExtractor(method=args.method)

    # Extract
    extracted = extractor.extract_file(args.input, args.output, sr=args.sr)

    logger.info(f"✓ Extraction complete. Output saved to {args.output}")


if __name__ == "__main__":
    main()
