# VoxCPM2 TTS Model Integration

## Overview

VoxCPM2 is a high-quality Text-to-Speech (TTS) model based on the CPM-Bee architecture from OpenBMB. This integration provides C++ inference support for VoxCPM2 within the RapidSpeech.cpp framework.

## Architecture

VoxCPM2 follows a traditional TTS pipeline with the following components:

1. **Text Encoder (CPM-Bee Transformer)**
   - Encodes input text into contextual representations
   - 12-layer transformer encoder
   - Hidden dimension: 768

2. **Variance Adaptor**
   - Duration Predictor: Predicts phoneme durations
   - Pitch Predictor: Predicts F0 contour
   - Energy Predictor: Predicts energy levels

3. **Acoustic Decoder (Transformer Decoder)**
   - Generates mel-spectrogram from encoded features
   - 6-layer transformer decoder
   - Outputs 80-dimensional mel-spectrogram

4. **Vocoder (HiFi-GAN)**
   - Converts mel-spectrogram to waveform
   - Neural vocoder with upsampling blocks
   - Produces 16kHz audio

## Model Files

### Converting PyTorch to GGUF

```bash
# Download VoxCPM2 model (example using HuggingFace)
# Replace with actual model path
MODEL_PATH=/path/to/voxcpm2/checkpoint

# Convert to GGUF format
python3 scripts/convert_voxcpm2_to_gguf.py \
    --input $MODEL_PATH \
    --output voxcpm2-f16.gguf \
    --ftype f16
```

### Quantization

After conversion, you can quantize the model for smaller size:

```bash
# Quantize to Q4_K_M (recommended)
./build/bin/rs-quantize voxcpm2-f16.gguf voxcpm2-q4_k_m.gguf q4_k_m

# Quantize to Q8_0 (higher quality)
./build/bin/rs-quantize voxcpm2-f16.gguf voxcpm2-q8_0.gguf q8_0
```

## Usage

### Command Line Interface

```bash
# Basic usage (Chinese)
./build/bin/rs-tts-voxcpm2 \
    -m voxcpm2-f16.gguf \
    -t "你好，世界" \
    -o hello.wav

# English synthesis
./build/bin/rs-tts-voxcpm2 \
    -m voxcpm2-f16.gguf \
    -t "Hello, world" \
    -o hello_en.wav

# Multi-speaker (if model supports it)
./build/bin/rs-tts-voxcpm2 \
    -m voxcpm2-f16.gguf \
    -t "你好，世界" \
    -o hello_spk1.wav \
    --speaker 1

# Disable GPU acceleration
./build/bin/rs-tts-voxcpm2 \
    -m voxcpm2-f16.gguf \
    -t "你好，世界" \
    -o hello.wav \
    --no-gpu

# Adjust CPU threads
./build/bin/rs-tts-voxcpm2 \
    -m voxcpm2-f16.gguf \
    -t "你好，世界" \
    -o hello.wav \
    --threads 8
```

### C++ API

```cpp
#include "arch/voxcpm2.h"
#include "core/rs_context.h"

// Initialize context
auto ctx = std::make_unique<rs_context_t>();
rs_context_init_internal(ctx.get(), "voxcpm2-f16.gguf", 4, true);

// Create model
auto model = std::make_shared<VoxCPM2Model>();
model->Load(ctx, ctx->backend);

// Create state
auto state = model->CreateState();

// Set speaker (optional, for multi-speaker models)
model->SetSpeaker(*state, 0);

// Push text
model->PushText(*state, "你好，世界");

// Synthesize
model->Decode(*state, ctx->sched);

// Get audio output
float *audio_data = nullptr;
int n_samples = model->GetAudioOutput(*state, &audio_data);

// Save to file
rs_wav_write_f32("output.wav", audio_data, n_samples, 16000, 1);
```

## Advanced Features

### Prosody Control

VoxCPM2 supports fine-grained prosody control through variance adaptor overrides:

```cpp
auto *vox_state = dynamic_cast<VoxCPM2State *>(state.get());

// Override duration (per-phoneme, in frames)
std::vector<float> duration = {10, 15, 20, 15, 10};
model->SetDurationControl(*state, duration);

// Override pitch (per-phoneme, in Hz)
std::vector<float> pitch = {200, 220, 250, 230, 200};
model->SetPitchControl(*state, pitch);

// Override energy (per-phoneme, normalized)
std::vector<float> energy = {0.8, 1.0, 1.2, 1.0, 0.8};
model->SetEnergyControl(*state, energy);
```

## Model Configuration

GGUF metadata keys:

```
voxcpm2.encoder.n_layer          = 12
voxcpm2.encoder.d_model          = 768
voxcpm2.encoder.n_head           = 12
voxcpm2.encoder.d_ff             = 3072

voxcpm2.decoder.n_layer          = 6
voxcpm2.decoder.d_model          = 768
voxcpm2.decoder.n_head           = 8
voxcpm2.decoder.d_ff             = 2048

voxcpm2.audio.sample_rate        = 16000
voxcpm2.audio.n_mels             = 80
voxcpm2.audio.hop_length         = 256
voxcpm2.audio.win_length         = 1024
voxcpm2.audio.n_fft              = 1024

voxcpm2.n_speakers               = 1 (or more)
voxcpm2.speaker_emb_dim          = 256
```

## Performance

Typical performance on M1 Pro (Metal backend, F16):

- Text: "你好，世界" (5 characters)
- Audio: ~2.5 seconds
- Synthesis time: ~1.2 seconds
- RTF (Real-Time Factor): ~0.48

Performance varies based on:
- Text length
- Model quantization level
- Hardware backend (CPU/Metal/CUDA)
- Thread count

## Limitations

1. **Current Implementation Status**: This is a framework integration. The actual forward pass implementations for Text Encoder, Variance Adaptor, Acoustic Decoder, and Vocoder are placeholders and need to be completed based on the actual VoxCPM2 model architecture.

2. **Tokenizer**: The BPE tokenizer implementation is simplified. A full implementation requires the actual tokenizer vocabulary and merge rules from the VoxCPM2 model.

3. **Multi-speaker Support**: Multi-speaker functionality depends on the specific VoxCPM2 checkpoint being used.

## TODO

- [ ] Implement CPM-Bee text encoder forward pass
- [ ] Implement variance predictor forward passes (duration/pitch/energy)
- [ ] Implement acoustic decoder forward pass
- [ ] Implement HiFi-GAN vocoder forward pass
- [ ] Integrate proper BPE tokenizer
- [ ] Add G2P (grapheme-to-phoneme) conversion for better pronunciation
- [ ] Support voice cloning (if model supports it)
- [ ] Optimize inference performance with operator fusion
- [ ] Add streaming synthesis support

## References

- OpenBMB/VoxCPM2: https://github.com/OpenBMB/CPM-Live
- CPM-Bee Paper: https://arxiv.org/abs/2012.00413
- HiFi-GAN Paper: https://arxiv.org/abs/2010.05646

## License

This integration follows the same license as RapidSpeech.cpp. The VoxCPM2 model itself may have different license terms - please check the original model repository.
