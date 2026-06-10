# Setup Guide for WhisperRake

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/stimbroskystevenwilliam48-cmd/WhisperRake.git
cd WhisperRake
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. GPU Setup (Optional)

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Or CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Tool-Specific Setup

### Demucs
```bash
pip install demucs
python -c "import demucs; print('OK')"
```

### Asteroid
```bash
pip install asteroid
python -c "import asteroid; print('OK')"
```

### VoiceFixer
```bash
pip install voicefixer
python -c "import voicefixer; print('OK')"
```

### RNNoise
```bash
# Python package
pip install rnnoise-python

# Or build from source
git clone https://github.com/xiph/rnnoise.git
cd rnnoise && ./autogen.sh && ./configure && make && sudo make install
```

### DeepFilterNet
```bash
pip install deepfilternet
python -c "from df.enhance import init_df; init_df()"
```

### OpenAI Whisper
```bash
pip install openai-whisper
whisper --help
```

## System Requirements

### Minimum
- CPU: Intel i5
- RAM: 8GB
- Storage: 10GB

### Recommended
- CPU: Intel i7
- GPU: NVIDIA RTX 2080+
- RAM: 16GB
- CUDA: 11.8+

### Optimal
- CPU: Ryzen 5950X
- GPU: RTX 4090
- RAM: 32GB
- CUDA: 12.0+

## Troubleshooting

### CUDA Out of Memory
```python
extractor = WhisperExtractor(method='demucs', device='cpu')
import torch
torch.cuda.empty_cache()
```

### Missing Audio Libraries
```bash
# Ubuntu/Debian
sudo apt-get install libsndfile1

# macOS
brew install libsndfile
```

## Quick Test

```python
from whisperrake import WhisperExtractor
import numpy as np

test_audio = np.random.randn(16000)

for method in ['demucs', 'spectral', 'rnnoise']:
    try:
        extractor = WhisperExtractor(method=method)
        output = extractor.extract_array(test_audio)
        print(f"✓ {method}: OK")
    except Exception as e:
        print(f"✗ {method}: {e}")
```
