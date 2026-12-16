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
      value: 16.26
    - type: cer
      value: 6.99
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17 pt (test, 300 clips)
      type: fsicoli/common_voice_17_0
      config: pt
      split: test
    metrics:
    - type: wer
      value: 20.67
    - type: cer
      value: 7.70
---

# Whistle PT-BR (`whistle-ptbr.cact`)

**Whistle PT-BR** is a `28.10 MiB` (`W4A8` CQ4-quantized) **Brazilian Portuguese (`pt-BR`)** on-device speech-to-text model built on [Cactus Compute's Whistle](https://huggingface.co/Cactus-Compute/whistle) architecture.

- **Full training code, benchmarks & replication guide:** [github.com/marcelolx/whistle-ptbr](https://github.com/marcelolx/whistle-ptbr)

Trained exclusively on **~622 hours of commercial-safe, permissively licensed Portuguese speech** (CC-BY 3.0 / CC-BY 4.0 / CC0 1.0 / MIT) with SpecAugment, simulated room reverb, speaker/mic EQ, colored ambient noise, CPU-RAM EMA, Hybrid Muon CQ W4A8 QAT, training-only **Auxiliary CTC encoder alignment**, and **Two-Stage Loss-Guided Corpus Denoising + `large-v3-turbo` Seq-KD Repair (`v10_clean_ctc_muon`)**, it:
- Achieves **`16.26% WER`** (`6.99% CER`) on the full 909-clip `FLEURS pt_br` test set (346 unique sentences) — improving **`-1.07 pp`** over `v7_muon_full` (`17.33%`, paired cluster-bootstrap 95% CI `[-1.41, -0.73]`, **`p < 0.0001`**) and **`-2.75 pp`** over `v5_soup` (`19.01%`) at identical `28.10 MiB` size.
- Improves significantly over `v7` across **all four** evaluated benchmarks (**`21.37%`** full 2,418-clip 4-bench mean vs `22.63%` `v7` and `23.65%` `v5_soup`; **`20.67%`** CV17 Clean `p = 0.0446`; **`20.92%`** FLEURS Speaker-Sim `p < 0.0001`; **`27.64%`** CV17 Speaker-Sim `p = 0.0422`) while being **4.9× smaller than `faster-whisper-base` (`138.5 MiB`)** and running at **~22–27× real-time on CPU**.

## Benchmarks (CPU, Greedy Decoding)

### Subset Head-to-Head vs. Whisper Baselines (150 Clean / 100 Speaker-Sim Clips per Dataset)

*Subset protocol used to compare `v5_soup` against Whisper CPU baselines; see the Full 2,418-Clip Unified table below for the current `v10_clean_ctc_muon` release.*

| Model | Size (MiB) | Clean FLEURS (150) WER % | Clean CV17 (150) WER % | Speaker-Sim FLEURS (100) WER % | Speaker-Sim CV17 (100) WER % | **Subset 4-Mean WER %** | CV17 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cactus-Compute/whistle` (zero-shot `es`) | 16.90 | 97.63 | 92.73 | — | — | — | 290.5 ms |
| `faster-whisper-tiny` (int8 CPU) | 72.04 | 25.21 | 40.86 | 35.99 | 51.60 | 38.42 | 367.8 ms |
| `faster-whisper-base` (int8 CPU) | 138.49 | **16.65** | 30.37 | **22.50** | 35.73 | 26.31 | 674.8 ms |
| `whistle-ptbr` (`v5_soup`, prior release) | 28.10 | 18.90 | 22.46 | 24.42 | 25.65 | 22.86 | 152.1 ms |

### Full Held-Out Test Sets — Unified Native Cactus CPU Eval (All 2,418 Clips, Current `v10_clean_ctc_muon` Release)

- **FLEURS `pt_br` Clean (all 909 clips / 346 unique sentences):** **16.26% WER** (vs `19.01%` `v5_soup`, `17.33%` `v7_muon_full`, `17.08%` `v9_wer_grpo`; **`-1.07 pp` vs `v7`, 95% CI `[-1.41, -0.73]`, `p < 0.0001`**), **6.99% CER**, **0.0452 RTF** (`p50 = 527.2 ms`).
- **Common Voice 17 `pt` Clean (all 300 clips):** **20.67% WER** (vs `22.49%` `v5_soup`, `22.02%` `v7_muon_full`; **`-1.35 pp` vs `v7`, 95% CI `[-2.65, -0.05]`, `p = 0.0446`**), **7.70% CER**, **0.0367 RTF** (`p50 = 167.1 ms`).
- **FLEURS `pt_br` Speaker-Sim (all 909 clips):** **20.92% WER** (vs `23.93%` `v5_soup`, `22.04%` `v7_muon_full`; **`-1.13 pp` vs `v7`, 95% CI `[-1.49, -0.78]`, `p < 0.0001`**), **9.27% CER**.
- **Common Voice 17 `pt` Speaker-Sim (all 300 clips):** **27.64% WER** (vs `29.15%` `v5_soup`, `29.15%` `v7_muon_full`; **`-1.51 pp` vs `v7`, 95% CI `[-2.91, -0.05]`, `p = 0.0422`**), **11.28% CER**.
- **Full 4-Benchmark Mean (2,418 clips across 2 test sets × 2 acoustic conditions):** **21.37% WER** (vs `23.65%` `v5_soup`, `22.63%` `v7_muon_full`, `22.03%` `v9_wer_grpo`). *(Note: `v10` combines an extra full clean epoch + Auxiliary CTC + corpus denoising/teacher repair; speaker-sim sets share reference sentences with the clean sets.)*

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

- **File:** `whistle-ptbr.cact` (`29,468,063` bytes — **v10 Denoised + Auxiliary CTC + Hybrid Muon QAT**) *(previous versions available via git tags `v5.0`, `v6.0`, `v7.0`)*
- **SHA-256:** `CDEB6B00A76A10BE3097DF9C241C5FC6F1BA17FE2C231A2240FE3F2373B23389`

## Training Summary

- **Base model:** `Cactus-Compute/whistle` (`checkpoints/whistle_cq4.safetensors`, 55.15M params, Apache-2.0)
- **Tokenizer extension:** +436 native Portuguese SentencePiece pieces (`pt_tokens.txt`) covering all accented characters (`áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ`) and high-frequency Brazilian Portuguese words/morphemes + `<|pt|>` tag (`8,628` text tokens total), cutting PT-BR token count by ~45%.
- **Method:** Multi-stage Full-Model CQ W4A8 + KV8 Quantization-Aware Training (55.38M params) using a bit-exact PyTorch CUDA port of Whistle ([github.com/marcelolx/whistle-ptbr](https://github.com/marcelolx/whistle-ptbr)):
  - **Stage 1–2 (`v2 → v3`, 138h):** Full-model Portuguese adaptation + 100% cased/punctuated polish (`24.82%` FLEURS / `27.70%` CV17).
  - **Stage 3 (`v4`, 388h, 2 epochs):** Added 260h `YODAS-Granary ast/` + 45h `BRSpeech` + GPU SpecAugment + speaker/reverb/EQ/colored-noise/speed augmentation + label smoothing `0.05` + CPU-RAM EMA (`19.86%` FLEURS / `21.60%` CV17 / `24.97%` speaker-sim FLEURS).
  - **Stage 4 (`v5`, 588h, 1 epoch):** Added +200h fresh `YODAS-Granary ast/` (460h total) + unsmoothed (`0.0`) balanced cooldown (`18.34%` FLEURS / `24.42%` speaker-sim FLEURS).
  - **Stage 5 (`v5_soup`):** `0.35 × v4 + 0.65 × v5` linear Model Soup (`19.01%` full 909-clip FLEURS, `22.49%` full 300-clip CV17, `23.65%` full 2,418-clip 4-bench mean).
  - **Stage 6 (`v6_muon_qat`):** 2,800 steps of **Hybrid Muon CQ W4A8 QAT** (5-step Newton-Schulz orthogonalized updates on all 30.4M hidden 2D/3D kernels + AdamW on embeddings/Engram/1D + CPU EMA `0.998/5`), cutting validation loss `0.3669 → 0.3534` (**3.4× larger drop** than a matched-protocol 2,800-step AdamW+EMA control at `0.3629`) and significantly improving FLEURS Clean (`18.54%`, `p = 0.0018`) and FLEURS Speaker-Sim (`23.39%`, `p = 0.0020`).
  - **Stage 7 (`v7_muon_full`):** 1 full 622h epoch (`8,527` steps) of Hybrid Muon CQ W4A8 QAT (`17.33%` FLEURS, `22.02%` CV17, `22.63%` 4-bench mean).
  - **Stage 8–9 (`v8_ctc_muon` → `v9_wer_grpo`):** 3,500 steps of training-only **Auxiliary CTC** encoder alignment (`ctc_head` discarded on export) + 400 steps of **Dr.GRPO WER-RL** (`17.08%` FLEURS, `21.08%` CV17, `22.03%` 4-bench mean).
  - **Stage 10 (`v10_clean_ctc_muon`, current release):** Two-stage loss-guided corpus denoising (`score_and_clean_corpus.py`) removed `2,435` conflicting duplicate-path YODAS WAV collisions + `87` exact duplicates + `1,044` toxic high-CE clips and repaired `1,664` noisy YODAS clips via student-CE-verified `faster-whisper large-v3-turbo` Seq-KD (keeping all `49,113` gold human clips untouched → `269,273` clean clips). One full clean epoch (`8,415` steps) of warm-started Auxiliary CTC + Hybrid Muon QAT pushed FLEURS Clean to **`16.26%`** (`6.99%` CER, **`p < 1e-4`** vs `v7`), CV17 Clean to **`20.67%`** (`p = 0.0446`), FLEURS Spk-Sim to **`20.92%`** (`p < 1e-4`), CV17 Spk-Sim to **`27.64%`** (`p = 0.0422`), and 4-bench mean to **`21.37%`**.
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
