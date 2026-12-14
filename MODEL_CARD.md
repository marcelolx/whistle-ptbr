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
      value: 17.33
    - type: cer
      value: 7.36
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 22.02
    - type: cer
      value: 8.27
---

# Whistle PT-BR (`whistle-ptbr.cact`)

**Whistle PT-BR** is a `28.10 MiB` (`W4A8` CQ4-quantized) **Brazilian Portuguese (`pt-BR`)** on-device speech-to-text model built on [Cactus Compute's Whistle](https://huggingface.co/Cactus-Compute/whistle) architecture.

- **Full training code, benchmarks & replication guide:** [github.com/marcelolx/whistle-ptbr](https://github.com/marcelolx/whistle-ptbr)

Trained exclusively on **~622 hours of commercial-safe, permissively licensed Portuguese speech** (CC-BY 3.0 / CC-BY 4.0 / CC0 1.0 / MIT) with SpecAugment, simulated room reverb, speaker/mic EQ, colored ambient noise, CPU-RAM EMA, linear Model Soup (`v5_soup`), and **Full-Epoch Hybrid Muon CQ W4A8 QAT (`v7_muon_full`)**, it:
- Achieves **`17.33% WER`** (`7.36% CER`) on the full 909-clip `FLEURS pt_br` test set (346 unique sentences) — improving **`-1.68 pp`** over `v5_soup` (`19.01%`, paired cluster-bootstrap 95% CI `[-2.12, -1.25]`, **`p < 0.0001`**) and **`-1.21 pp`** over `v6_muon_qat` (`18.54%`, **`p < 0.0001`**) at identical `28.10 MiB` size.
- Improves across clean and speaker-playback benchmarks (**`22.63%`** full 2,418-clip 4-bench mean vs `23.65%` `v5_soup` and `23.26%` `v6_muon_qat`; `22.02%` CV17 Clean; `22.04%` FLEURS Speaker-Sim, `-1.89 pp` vs `v5_soup`, **`p < 0.0001`**) while being **4.9× smaller than `faster-whisper-base` (`138.5 MiB`)** and running at **~20–25× real-time on CPU**.

## Benchmarks (CPU, Greedy Decoding)

### Subset Head-to-Head vs. Whisper Baselines (150 Clean / 100 Speaker-Sim Clips per Dataset)

*Subset protocol used to compare `v5_soup` against Whisper CPU baselines; see the Full 2,418-Clip Unified table below for the current `v7_muon_full` release.*

| Model | Size (MiB) | Clean FLEURS (150) WER % | Clean CV17 (150) WER % | Speaker-Sim FLEURS (100) WER % | Speaker-Sim CV17 (100) WER % | **Subset 4-Mean WER %** | CV17 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cactus-Compute/whistle` (zero-shot `es`) | 16.90 | 97.63 | 92.73 | — | — | — | 290.5 ms |
| `faster-whisper-tiny` (int8 CPU) | 72.04 | 25.21 | 40.86 | 35.99 | 51.60 | 38.42 | 367.8 ms |
| `faster-whisper-base` (int8 CPU) | 138.49 | **16.65** | 30.37 | **22.50** | 35.73 | 26.31 | 674.8 ms |
| `whistle-ptbr` (`v5_soup`, prior release) | 28.10 | 18.90 | 22.46 | 24.42 | 25.65 | 22.86 | 152.1 ms |

### Full Held-Out Test Sets — Unified Native Cactus CPU Eval (All 2,418 Clips, Current `v7_muon_full` Release)

- **FLEURS `pt_br` Clean (all 909 clips / 346 unique sentences):** **17.33% WER** (vs `19.01%` `v5_soup`, `19.03%` 2.8k AdamW+EMA control, `18.54%` `v6_muon_qat`; **`-1.68 pp` vs `v5_soup`, 95% CI `[-2.12, -1.25]`, `p < 0.0001`**), **7.36% CER**, **0.0494 RTF** (`p50 = 578.4 ms`).
- **Common Voice 17 `pt` Clean (all 300 clips):** **22.02% WER** (vs `22.49%` `v5_soup`, `22.33%` `v6_muon_qat`; `-0.47 pp`, within 300-clip noise), **8.27% CER**.
- **FLEURS `pt_br` Speaker-Sim (all 909 clips):** **22.04% WER** (vs `23.93%` `v5_soup`, `23.39%` `v6_muon_qat`; **`-1.89 pp` vs `v5_soup`, 95% CI `[-2.34, -1.45]`, `p < 0.0001`**), **9.64% CER**.
- **Common Voice 17 `pt` Speaker-Sim (all 300 clips):** **29.15% WER** (vs `29.15%` `v5_soup`, `28.79%` `v6_muon_qat`; within noise), **11.80% CER**.
- **Full 4-Benchmark Mean (2,418 clips across 2 independent test sets × 2 acoustic conditions):** **22.63% WER** (vs `23.65%` `v5_soup`, `23.72%` AdamW+EMA control, and `23.26%` `v6_muon_qat`).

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

- **File:** `whistle-ptbr.cact` (`29,468,063` bytes — **v7 Full-Epoch Hybrid Muon QAT**)
- **SHA-256:** `7E91BF8F2AE41F6317723851F249704F6F5A127D93FBEFACAEC40D8947095978`

## Training Summary

- **Base model:** `Cactus-Compute/whistle` (`checkpoints/whistle_cq4.safetensors`, 55.15M params, Apache-2.0)
- **Tokenizer extension:** +436 native Portuguese SentencePiece pieces (`pt_tokens.txt`) covering all accented characters (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`) and high-frequency Brazilian Portuguese words/morphemes + `<|pt|>` tag (`8,628` text tokens total), cutting PT-BR token count by ~45%.
- **Method:** Multi-stage Full-Model CQ W4A8 + KV8 Quantization-Aware Training (55.38M params) using a bit-exact PyTorch CUDA port of Whistle ([github.com/marcelolx/whistle-ptbr](https://github.com/marcelolx/whistle-ptbr)):
  - **Stage 1–2 (`v2 → v3`, 138h):** Full-model Portuguese adaptation + 100% cased/punctuated polish (`24.82%` FLEURS / `27.70%` CV17).
  - **Stage 3 (`v4`, 388h, 2 epochs):** Added 260h `YODAS-Granary ast/` + 45h `BRSpeech` + GPU SpecAugment + speaker/reverb/EQ/colored-noise/speed augmentation + label smoothing `0.05` + CPU-RAM EMA (`19.86%` FLEURS / `21.60%` CV17 / `24.97%` speaker-sim FLEURS).
  - **Stage 4 (`v5`, 588h, 1 epoch):** Added +200h fresh `YODAS-Granary ast/` (460h total) + unsmoothed (`0.0`) balanced cooldown (`18.34%` FLEURS / `24.42%` speaker-sim FLEURS).
  - **Stage 5 (`v5_soup`):** `0.35 × v4 + 0.65 × v5` linear Model Soup (`19.01%` full 909-clip FLEURS, `22.49%` full 300-clip CV17, `23.65%` full 2,418-clip 4-bench mean).
  - **Stage 6 (`v6_muon_qat`):** 2,800 steps of **Hybrid Muon CQ W4A8 QAT** (5-step Newton-Schulz orthogonalized updates on all 30.4M hidden 2D/3D kernels + AdamW on embeddings/Engram/1D + CPU EMA `0.998/5`), cutting validation loss `0.3669 → 0.3534` (**3.4× larger drop** than a matched-protocol 2,800-step AdamW+EMA control at `0.3629`) and significantly improving FLEURS Clean (`18.54%`, `p = 0.0018`) and FLEURS Speaker-Sim (`23.39%`, `p = 0.0020`).
  - **Stage 7 (`v7_muon_full`, current release):** 1 full 622h epoch (`8,527` steps, `lr_muon=9e-4`, `ema=0.9988/5` → ~87.1% new full-epoch Muon trajectory) of **Hybrid Muon CQ W4A8 QAT** from `v6_muon_qat`, cutting validation loss `0.3534 → 0.3315` (after a `+0.0004` tick during LR re-warmup at step 850) and pushing FLEURS Clean down to **`17.33%`** (`-1.68 pp` vs `v5_soup`, **`p < 1e-4`**), FLEURS Speaker-Sim to **`22.04%`** (`-1.89 pp`, **`p < 1e-4`**), CV17 Clean to **`22.02%`**, and full 4-bench mean to **`22.63%`**. See [github.com/marcelolx/math-for-llms](https://github.com/marcelolx/math-for-llms).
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
