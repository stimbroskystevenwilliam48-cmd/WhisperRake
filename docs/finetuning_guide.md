# Fine-tuning Guide

## Dataset Preparation

### Structure

```
dataset/
├── train/
│   ├── clean/
│   │   ├── speech_001.wav
│   │   └── ...
│   └── noisy/
│       ├── speech_001_noisy.wav
│       └── ...
├── val/
│   ├── clean/
│   └── noisy/
└── test/
    ├── clean/
    └── noisy/
```

## Creating Synthetic Data

```python
import numpy as np
from scipy import signal
import librosa
import soundfile as sf
from pathlib import Path

def create_noisy_speech(clean_audio, noise_type='gaussian', snr_db=10):
    """
    Create noisy version of clean speech.
    """
    # Generate noise
    if noise_type == 'gaussian':
        noise = np.random.randn(len(clean_audio))
    elif noise_type == 'pink':
        white = np.random.randn(len(clean_audio))
        noise = signal.lfilter([0.049922035], [1, -0.950177994], white)
    
    # Calculate SNR
    signal_power = np.mean(clean_audio ** 2)
    noise_power = np.mean(noise ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_scaling = np.sqrt(signal_power / (snr_linear * noise_power))
    
    return clean_audio + noise_scaling * noise

# Example usage
clean_dir = Path('dataset/train/clean')
noisy_dir = Path('dataset/train/noisy')
noisy_dir.mkdir(parents=True, exist_ok=True)

for audio_file in clean_dir.glob('*.wav'):
    clean_audio, sr = librosa.load(audio_file, sr=16000)
    
    for noise_type in ['gaussian', 'pink']:
        for snr in [5, 10, 15, 20]:
            noisy = create_noisy_speech(clean_audio, noise_type, snr)
            output_name = f"{audio_file.stem}_{noise_type}_snr{snr}.wav"
            sf.write(noisy_dir / output_name, noisy, sr)
```

## Fine-tuning Demucs

```yaml
# config_demucs.yaml
model:
  name: "demucs"
  pretrained: true

training:
  epochs: 100
  batch_size: 4
  learning_rate: 1e-4
  weight_decay: 1e-5

dataset:
  sample_rate: 16000
  segment_length: 65536
  num_workers: 4
```

## Fine-tuning Asteroid

```yaml
# config_asteroid.yaml
model:
  name: "conv_tasnet"
  n_src: 1

training:
  epochs: 100
  batch_size: 8
  learning_rate: 1e-3
  loss: "sdr"

data:
  sample_rate: 16000
  segment_length: 16000
```

## Tips

1. **Data Quality**: Use high-quality clean/noisy pairs
2. **Augmentation**: Add pitch shift, time stretch
3. **Learning Rate**: Use scheduling
4. **Early Stopping**: Monitor validation loss
5. **Checkpoints**: Save best model
6. **Regularization**: Use weight decay

## Resources

- [Demucs Training](https://github.com/facebookresearch/demucs)
- [Asteroid Training](https://github.com/asteroid-team/asteroid)
