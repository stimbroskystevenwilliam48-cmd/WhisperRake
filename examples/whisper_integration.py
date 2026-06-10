#!/usr/bin/env python3
"""Integration with OpenAI Whisper ASR."""

import argparse
import logging
from pathlib import Path

from whisperrake import WhisperExtractor
from whisperrake.utils import load_audio, save_audio

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser(
        description="Extract whisper and transcribe with OpenAI Whisper"
    )
    parser.add_argument("--input", required=True, help="Input audio file")
    parser.add_argument(
        "--method",
        default="demucs",
        help="Extraction method",
    )
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")
    parser.add_argument(
        "--whisper_model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size",
    )

    args = parser.parse_args()

    try:
        import whisper
    except ImportError:
        logger.error(
            "OpenAI Whisper not installed. Run: pip install openai-whisper"
        )
        return

    logger.info("Step 1: Extracting whisper from noise...")
    extractor = WhisperExtractor(method=args.method)
    extracted = extractor.extract_file(args.input, sr=args.sr)

    # Save temporary file for Whisper
    temp_path = "/tmp/whisper_temp.wav"
    save_audio(extracted, temp_path, sr=args.sr)

    logger.info(f"Step 2: Transcribing with Whisper ({args.whisper_model})...")
    model = whisper.load_model(args.whisper_model)
    result = model.transcribe(temp_path)

    logger.info("\n" + "=" * 60)
    logger.info("TRANSCRIPTION RESULT:")
    logger.info("=" * 60)
    logger.info(result["text"])
    logger.info("=" * 60)

    # Clean up
    Path(temp_path).unlink()


if __name__ == "__main__":
    main()
