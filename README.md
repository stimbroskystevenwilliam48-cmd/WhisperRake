# WhisperRake

A comprehensive toolkit for extracting whisper speech from background noise using state-of-the-art audio source separation and enhancement models.

## Overview

WhisperRake integrates multiple cutting-edge tools for whisper extraction:

- **Demucs** - Facebook AI's deep learning source separation
- **Asteroid** - PyTorch speech separation framework
- **VoiceFixer** - Speech enhancement and restoration
- **RNNoise** - Real-time noise suppression
- **DeepFilterNet** - Modern neural network noise filtering
- **Spectral Subtraction** - Classical noise reduction
- **OpenAI Whisper** - ASR for transcription

## Quick Start

```bash
git clone https://github.com/stimbroskystevenwilliam48-cmd/WhisperRake.git
cd WhisperRake
pip install -r requirements.txt
python examples/basic_extraction.py --input audio.wav --method demucs
```

## Directory Structure

```
WhisperRake/
├── README.md
├── requirements.txt
├── setup.py
├── docs/
│   ├── tool_comparison.md
│   ├── setup_guide.md
│   └── finetuning_guide.md
├── examples/
│   ├── basic_extraction.py
│   ├── comparison_pipeline.py
│   ├── batch_processing.py
│   └── whisper_integration.py
├── whisperrake/
│   ├── __init__.py
│   ├── extractors/
│   │   ├── __init__.py
│   │   ├── demucs_extractor.py
│   │   ├── asteroid_extractor.py
│   │   ├── voicefixer_extractor.py
│   │   ├── rnnoise_extractor.py
│   │   ├── deepfilternet_extractor.py
│   │   └── spectral_extractor.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── audio_loader.py
│   │   ├── metrics.py
│   │   └── preprocessing.py
│   └── pipeline.py
├── finetuning/
│   ├── train_demucs.py
│   ├── train_asteroid.py
│   ├── dataset_builder.py
│   └── config.yaml
├── tests/
│   ├── test_extractors.py
│   └── test_pipeline.py
└── sample_data/
    └── .gitkeep
```

## Features

✨ **Multi-Tool Support** - Use one interface for multiple extraction methods

⚡ **Comparison Pipeline** - Benchmark all tools on the same audio

🧠 **Fine-tuning Scripts** - Train models on custom noise types

📊 **Metrics & Evaluation** - PESQ, STOI, SNR, and more

🔗 **Whisper Integration** - Direct pipeline to OpenAI Whisper ASR

📦 **Batch Processing** - Handle multiple files efficiently

🐳 **Docker Support** - Containerized environments

## Tool Comparison

See [docs/tool_comparison.md](docs/tool_comparison.md) for detailed comparison of all tools.

## Installation

See [docs/setup_guide.md](docs/setup_guide.md) for detailed setup instructions.

## Usage Examples

See [examples/](examples/) directory for complete working examples.

### Basic Usage

```python
from whisperrake import WhisperExtractor

# Initialize extractor
extractor = WhisperExtractor(method='demucs')

# Extract whisper
clean_audio = extractor.extract('noisy_audio.wav')
extractor.save(clean_audio, 'output.wav')
```

### Comparison Pipeline

```python
from whisperrake import ComparisonPipeline

pipeline = ComparisonPipeline(audio_file='test.wav')
results = pipeline.compare_all()
pipeline.plot_results()
```

## Fine-tuning

See [docs/finetuning_guide.md](docs/finetuning_guide.md) for training custom models.

## API Reference

### Extractors

All extractors inherit from `BaseExtractor`:

- `DemucsExtractor` - Facebook AI Demucs
- `AsteroidExtractor` - Asteroid speech separation
- `VoiceFixerExtractor` - Speech enhancement
- `RNNoiseExtractor` - Real-time noise suppression
- `DeepFilterNetExtractor` - Neural network filtering
- `SpectralExtractor` - Classical spectral subtraction

### Pipeline

`WhisperExtractor` - Unified interface for extraction

`ComparisonPipeline` - Compare multiple tools

## Contributing

Contributions welcome! Please open issues or PRs.

## License

MIT License

## Citation

If you use WhisperRake in research, please cite:

```bibtex
@software{whisperrake2024,
  title={WhisperRake: Comprehensive Toolkit for Whisper Speech Extraction},
  author={Your Name},
  year={2024},
  url={https://github.com/stimbroskystevenwilliam48-cmd/WhisperRake}
}
```

## References

- [Demucs](https://github.com/facebookresearch/demucs)
- [Asteroid](https://github.com/asteroid-team/asteroid)
- [VoiceFixer](https://github.com/voicefixer/voicefixer)
- [RNNoise](https://github.com/xiph/rnnoise)
- [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)
- [Whisper](https://github.com/openai/whisper)
