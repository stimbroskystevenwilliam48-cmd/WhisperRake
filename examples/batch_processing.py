#!/usr/bin/env python3
"""Batch process multiple audio files."""

import argparse
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time

from whisperrake import WhisperExtractor
from whisperrake.utils import load_audio, save_audio

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def process_single_file(input_path, output_path, method='demucs', sr=16000):
    """Process a single audio file."""
    try:
        logger.info(f"Processing: {input_path}")
        extractor = WhisperExtractor(method=method)
        extracted = extractor.extract_file(input_path, output_path, sr=sr)
        logger.info(f"Saved: {output_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to process {input_path}: {e}")
        return False


def batch_process(input_dir, output_dir, method='demucs', sr=16000, max_workers=4):
    """Process all audio files in a directory."""
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all audio files
    audio_files = list(input_dir.glob('*.wav')) + list(input_dir.glob('*.mp3'))
    
    if not audio_files:
        logger.warning(f"No audio files found in {input_dir}")
        return
    
    logger.info(f"Found {len(audio_files)} files to process")
    
    # Process in parallel
    start_time = time.time()
    completed = 0
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        
        for audio_file in audio_files:
            output_path = output_dir / f"{audio_file.stem}_extracted.wav"
            future = executor.submit(
                process_single_file, str(audio_file), str(output_path), method, sr
            )
            futures[future] = audio_file
        
        # Monitor progress
        for future in futures:
            if future.result():
                completed += 1
    
    elapsed = time.time() - start_time
    logger.info(
        f"Batch processing complete: {completed}/{len(audio_files)} files "
        f"in {elapsed:.1f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process audio files")
    parser.add_argument("--input_dir", required=True, help="Input directory")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument(
        "--method", default="demucs", help="Extraction method"
    )
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel workers"
    )
    
    args = parser.parse_args()
    
    batch_process(
        args.input_dir, args.output_dir, args.method, args.sr, args.workers
    )
