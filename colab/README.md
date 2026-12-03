# RapidSpeech.cpp — Colab Quickstart

Open the notebook in Colab and run the cells top to bottom. Covers building
the C++ CLI from source on a free T4 GPU, running ASR + TTS from the CLI, and
using the Python bindings (both the prebuilt wheel and the example scripts).

| Notebook | Open in Colab |
|----------|---------------|
| [`RapidSpeech_Quickstart.ipynb`](RapidSpeech_Quickstart.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RapidAI/RapidSpeech.cpp/blob/main/colab/RapidSpeech_Quickstart.ipynb) |

What it covers:

1. **Verify runtime** — `nvidia-smi`, CPU count.
2. **Build CLI from source** — clone, `cmake -DRS_CUDA=ON`, `make -j`.
3. **Download models** — FunASR-Nano + Silero VAD + OmniVoice from the Hub.
4. **Run CLI** — `rs-asr-offline`, `rs-asr-online --two-pass`, `rs-tts-offline` (EN + ZH).
5. **Python API** — `pip install rapidspeech-cuda`, direct API calls, plus the example scripts under [`python-api-examples/`](../python-api-examples).
6. **Voice cloning** — upload a reference WAV with its transcript, generate cloned speech.
7. **Quantization** — `rs-quantize` from fp16 → q8_0.

> Set `Runtime → Change runtime type → GPU` before running. CPU runtime works
> too but ASR/TTS will be noticeably slower without CUDA.

## See also

- Browser demo: [`../wasm-examples/README.md`](../wasm-examples/README.md)
- Native CLI / build options: [`../README.md`](../README.md)
- HuggingFace Space template: [`../huggingface-space/HOWTO.md`](../huggingface-space/HOWTO.md)
