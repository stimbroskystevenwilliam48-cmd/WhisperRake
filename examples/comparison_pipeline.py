#!/usr/bin/env python3
"""Compare all extraction methods."""

import argparse
import logging
from pathlib import Path

from whisperrake import ComparisonPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Compare all whisper extraction methods"
    )
    parser.add_argument("--input", required=True, help="Input audio file")
    parser.add_argument(
        "--output_dir", default="./comparison_results", help="Output directory"
    )
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")
    parser.add_argument("--plot", action="store_true", help="Plot results")

    args = parser.parse_args()

    logger.info("Starting comparison pipeline...")

    # Initialize pipeline
    pipeline = ComparisonPipeline(args.input, sr=args.sr)

    # Compare all methods
    logger.info("Comparing all extraction methods...")
    results = pipeline.compare_all()

    # Save results
    logger.info(f"Saving results to {args.output_dir}...")
    pipeline.save_results(args.output_dir)

    # Plot if requested
    if args.plot:
        logger.info("Generating comparison plot...")
        pipeline.plot_results()

    logger.info("✓ Comparison complete")


if __name__ == "__main__":
    main()
