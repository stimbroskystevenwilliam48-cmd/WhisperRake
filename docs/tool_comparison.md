# Tool Comparison for Whisper Extraction

## Overview

This document provides a detailed comparison of all tools integrated into WhisperRake for extracting whisper speech from background noise.

## Quick Comparison Table

| Tool | Architecture | Speed | Real-time | Quality | Custom Training | Best For |
|------|---|---|---|---|---|---|
| **Demucs** | Conv-RNN U-Net | Medium | No | Excellent | Yes (fine-tuning) | Heavy noise, general use |
| **Asteroid** | Conv-TasNet/DPRNN | Medium | No | Excellent | Yes (full) | Research, custom tasks |
| **VoiceFixer** | Variational Autoencoder | Slow | No | Very Good | Limited | Degraded speech, restoration |
| **RNNoise** | RNN (GRU) | Very Fast | Yes | Good | Limited | Live calls, real-time |
| **DeepFilterNet** | Conformer-based | Fast | Yes | Very Good | Limited | Real-time processing |
| **Spectral Sub.** | Classical DSP | Very Fast | Yes | Fair | No | Simple noise, lightweight |

## Detailed Tool Profiles

### 1. Demucs (Facebook AI)
- **Best For**: Production use, heavy noise
- **Quality**: Excellent
- **Speed**: ~2-3 min per min of audio (GPU recommended)
- **Model Size**: 500MB-1GB

### 2. Asteroid
- **Best For**: Research, custom models
- **Quality**: Excellent
- **Speed**: ~2-3 min per min of audio
- **Model Size**: 200-500MB

### 3. VoiceFixer
- **Best For**: Degraded/old speech
- **Quality**: Very Good
- **Speed**: ~5-10 min per min of audio
- **Model Size**: 1-2GB

### 4. RNNoise
- **Best For**: Real-time, embedded
- **Quality**: Good
- **Speed**: <0.1 min per min (real-time)
- **Model Size**: 1-2MB

### 5. DeepFilterNet
- **Best For**: Real-time, balance of speed/quality
- **Quality**: Very Good
- **Speed**: 0.5-2 min per min of audio
- **Model Size**: 10-50MB

### 6. Spectral Subtraction
- **Best For**: Prototyping, simple noise
- **Quality**: Fair
- **Speed**: <0.01 min (extremely fast)
- **Model Size**: None (algorithmic)

## Recommended Workflows

### Production - High Quality
```
Demucs (4 shifts) → VoiceFixer → Whisper ASR
Time: ~15 min per min audio
Quality: Best
```

### Real-Time Processing
```
DeepFilterNet/RNNoise → Live Whisper
Time: Faster than real-time
Quality: Very Good/Good
```

### Research/Custom
```
Asteroid (custom model) → Metrics
Time: Variable
Quality: Excellent
```

## Performance Metrics

### PESQ Scores (1-5, higher better)
- Demucs: 3.5-4.2
- Asteroid: 3.4-4.0
- VoiceFixer: 3.2-3.8
- DeepFilterNet: 3.1-3.7
- RNNoise: 2.8-3.4
- Spectral: 2.0-2.8

### STOI Scores (0-1, higher better)
- Demucs: 0.85-0.92
- Asteroid: 0.84-0.90
- VoiceFixer: 0.82-0.88
- DeepFilterNet: 0.80-0.86
- RNNoise: 0.75-0.82
- Spectral: 0.65-0.75

## Combining Tools

For best results:

```python
from whisperrake import WhisperExtractor

# Step 1: Demucs (heavy lifting)
extractor1 = WhisperExtractor(method='demucs')
step1 = extractor1.extract_array(audio)

# Step 2: VoiceFixer (enhancement)
extractor2 = WhisperExtractor(method='voicefixer')
step2 = extractor2.extract_array(step1)

# Step 3: Whisper (transcription)
import whisper
model = whisper.load_model('base')
result = model.transcribe(step2)  # after saving
```
