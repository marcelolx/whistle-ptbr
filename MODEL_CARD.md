---
language:
- pt
license: apache-2.0
tags:
- automatic-speech-recognition
- speech-to-text
- cactus-compute
- whistle
- portuguese
- pt-br
- edge-ai
- on-device
- w4a8
base_model: Cactus-Compute/whistle
datasets:
- google/fleurs
- espnet/yodas-granary
- freds0/BRSpeech
- fsicoli/common_voice_17_0
- fsicoli/common_voice_22_0
- facebook/multilingual_librispeech
- falabrasil/cetuc
metrics:
- wer
- cer
model-index:
- name: whistle-ptbr
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS pt_br (test, 909 clips)
      type: google/fleurs
      config: pt_br
      split: test
    metrics:
    - type: wer
      value: 19.01
    - type: cer
      value: 7.94
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 22.49
    - type: cer
      value: 8.38
---

# Whistle PT-BR (`whistle-ptbr.cact`)

**Whistle PT-BR** is a `28.10 MiB` (`W4A8` CQ4-quantized) **Brazilian Portuguese (`pt-BR`)** on-device speech-to-text model built on [Cactus Compute's Whistle](https://huggingface.co/Cactus-Compute/whistle) architecture.

- **Full training code, benchmarks & replication guide:** [github.com/marcelolx/whistle-ptbr](https://github.com/marcelolx/whistle-ptbr)

Trained exclusively on **~622 hours of commercial-safe, permissively licensed Portuguese speech** (CC-BY 3.0 / CC-BY 4.0 / CC0 1.0 / MIT) with SpecAugment, simulated room reverb, speaker/mic EQ, colored ambient noise, CPU-RAM EMA, and linear Model Soup (`0.35 × v4 + 0.65 × v5`), it:
- Achieves **`19.01% WER`** on the full 909-clip `FLEURS pt_br` test set (**2.4 pts better** than official Whistle's 7-language FLEURS average of `21.4%`).
- **Beats `faster-whisper-base` (`138.5 MiB`) by `3.45` WER points on average across clean + speaker-playback benchmarks** while being **4.9× smaller** and running at **22–28× real-time on CPU**.

## Benchmarks (CPU, Greedy Decoding)

### Clean & Speaker-Playback Head-to-Head Comparison

| Model | Size (MiB) | Clean FLEURS (150) WER % | Clean CV17 (150) WER % | Speaker-Sim FLEURS (100) WER % | Speaker-Sim CV17 (100) WER % | **4-Bench Mean WER %** | CV17 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cactus-Compute/whistle` (zero-shot `es`) | 16.90 | 97.63 | 92.73 | — | — | — | 290.5 ms |
| `faster-whisper-tiny` (int8 CPU) | 72.04 | 25.21 | 40.86 | 35.99 | 51.60 | 38.42 | 367.8 ms |
| `faster-whisper-base` (int8 CPU) | 138.49 | **16.65** | 30.37 | **22.50** | 35.73 | 26.31 | 674.8 ms |
| **`whistle-ptbr.cact` (this model)** | **28.10** | **18.90** | **22.46** | **24.42** | **25.65** | **22.86** | **152.1 ms** |

### Full Held-Out Test Sets

- **FLEURS `pt_br` test (all 909 clips, 3.15h):** **19.01% WER**, **7.94% CER**, **0.0454 RTF** (~22× real-time, `p50 = 528.4 ms`), **100% (20/20)** automatic `pt` language detection.
- **Common Voice 17 `pt` test (all 300 clips):** **22.49% WER**, **8.38% CER**, **0.0359 RTF** (~28× real-time, `p50 = 162.9 ms`).

## Quick Usage

```bash
pip install cactus-compute huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
import cactus

weights = hf_hub_download("marcelolx/whistle-ptbr", "whistle-ptbr.cact")
result = cactus.transcribe("audio.wav", weights=weights, language="pt")
print(result["text"])
```

- **File:** `whistle-ptbr.cact` (`29,468,063` bytes)
- **SHA-256:** `0FA497E16A82ED80E6D9DB7C2E5A508C88FC887CC4B615A78BDE2C579EB77092`

## Training Summary

- **Base model:** `Cactus-Compute/whistle` (`checkpoints/whistle_cq4.safetensors`, 55.15M params, Apache-2.0)
- **Tokenizer extension:** +436 native Portuguese SentencePiece pieces (`pt_tokens.txt`) covering all accented characters (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`) and high-frequency Brazilian Portuguese words/morphemes + `<|pt|>` tag (`8,628` text tokens total), cutting PT-BR token count by ~45%.
- **Method:** Multi-stage Full-Model CQ W4A8 + KV8 Quantization-Aware Training (55.38M params) using a bit-exact PyTorch CUDA port of Whistle ([github.com/marcelolx/whistle-ptbr](https://github.com/marcelolx/whistle-ptbr)):
  - **Stage 1–2 (`v2 → v3`, 138h):** Full-model Portuguese adaptation + 100% cased/punctuated polish (`24.82%` FLEURS / `27.70%` CV17).
  - **Stage 3 (`v4`, 388h, 2 epochs):** Added 260h `YODAS-Granary ast/` + 45h `BRSpeech` + GPU SpecAugment + speaker/reverb/EQ/colored-noise/speed augmentation + label smoothing `0.05` + CPU-RAM EMA (`19.86%` FLEURS / `21.60%` CV17 / `24.97%` speaker-sim FLEURS).
  - **Stage 4 (`v5`, 588h, 1 epoch):** Added +200h fresh `YODAS-Granary ast/` (460h total) + unsmoothed (`0.0`) balanced cooldown (`18.34%` FLEURS / `24.42%` speaker-sim FLEURS).
  - **Final (`v5_soup`):** `0.35 × v4 + 0.65 × v5` linear Model Soup (`19.01%` full 909-clip FLEURS, `22.49%` full 300-clip CV17, `22.86%` 4-bench mean).
- **Hardware:** Single NVIDIA GeForce GTX 1650 (4 GB VRAM).
- **Scope note:** Dedicated Brazilian Portuguese fine-tune; original 7 European languages (`en, de, fr, es, it, nl, pl`) were not retained by design.

## License & Attribution

Released under **Apache-2.0**. Training data sourced exclusively from commercial-safe open datasets:
- `espnet/yodas-granary` (CC-BY 3.0)
- `freds0/BRSpeech` (CC-BY 4.0)
- `google/fleurs` (CC-BY 4.0)
- `facebook/multilingual_librispeech` (CC-BY 4.0)
- `fsicoli/common_voice_17_0` & `fsicoli/common_voice_22_0` (CC0 1.0)
- `falabrasil/cetuc` (MIT)
