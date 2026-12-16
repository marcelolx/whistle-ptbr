# Whistle PT-BR (`whistle-ptbr.cact`)

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-marcelolx%2Fwhistle--ptbr-yellow)](https://huggingface.co/marcelolx/whistle-ptbr)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

A dedicated **Brazilian Portuguese (`pt-BR`)** on-device speech-to-text model built on [Cactus Compute's Whistle](https://cactuscompute.com/blog/whistle) (`55.4M` parameters, `CQ W4A8` quantized, **`28.10 MiB`** `.cact` binary).

Trained end-to-end on a single **4 GB NVIDIA GTX 1650** using exclusively **commercial-safe, ungated datasets** (CC-BY 3.0 / CC-BY 4.0 / CC0 1.0 / MIT), `whistle-ptbr.cact` (**v10 — Denoised & Teacher-Repaired Corpus + Auxiliary CTC + Hybrid Muon QAT**):
- Achieves **`16.26% WER`** (`6.99% CER`) on the full 909-clip `FLEURS pt_br` test set (346 unique sentences) — improving **`-1.07 pp`** over `v7_muon_full` (`17.33%`, paired cluster-bootstrap 95% CI `[-1.41, -0.73]`, **`p < 0.0001`**) and **`-2.75 pp`** over `v5_soup` (`19.01%`) with **zero extra bytes or latency**.
- Achieves **`20.67% WER`** (`7.70% CER`) on the full 300-clip `CommonVoice 17 pt` test set (`-1.35 pp` vs `v7`, `p = 0.0446`), **`20.92% WER`** (`9.27% CER`) on FLEURS Speaker-Sim (`-1.13 pp` vs `v7`, **`p < 0.0001`**), **`27.64% WER`** (`11.28% CER`) on CV17 Speaker-Sim (`-1.51 pp` vs `v7`, `p = 0.0422`), and **`21.37%`** full 4-benchmark mean across all 2,418 clips (`-1.26 pp` vs `v7`, **`-2.28 pp`** vs `v5_soup`).
- **Beats `faster-whisper-base` (`138.5 MiB`)** across clean + speaker-playback benchmarks while being **4.9× smaller** and running **~22–27× real-time on CPU**.

---

## Quick Start (Download & Transcribe)

```bash
pip install cactus-compute huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
import cactus

model_path = hf_hub_download("marcelolx/whistle-ptbr", "whistle-ptbr.cact")
result = cactus.transcribe("audio.wav", weights=model_path, language="pt")
print(result["text"])
```

- **Pre-built model on Hugging Face:** [huggingface.co/marcelolx/whistle-ptbr](https://huggingface.co/marcelolx/whistle-ptbr) *(immutable version tags: `v5.0`, `v6.0`, `v7.0`, `v10.0`)*
- **File:** `whistle-ptbr.cact` (`29,468,063` bytes / `28.10 MiB`, W4A8, 681 tensors — **v10 Denoised + Auxiliary CTC + Hybrid Muon QAT**)
- **SHA-256:** `CDEB6B00A76A10BE3097DF9C241C5FC6F1BA17FE2C231A2240FE3F2373B23389`

### Live Browser Microphone Tester (Side-by-Side with Whisper)

```bash
uv sync
# Windows PowerShell:
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m whistle_ptbr.demo_server --port 8765 --preload-tiny

# Linux / macOS:
PYTHONPATH=src .venv/bin/python -m whistle_ptbr.demo_server --port 8765 --preload-tiny
```

Open `http://127.0.0.1:8765` in your browser to record live from your microphone (or drop `.wav`/`.mp3` files) and compare `whistle-ptbr.cact` side-by-side against `faster-whisper-tiny` and `faster-whisper-base`.

---

## Benchmarks (CPU Inference, Greedy Decoding)

### Subset Progression & Whisper Comparison (150 Clean / 100 Speaker-Sim Clips per Dataset)

*Note: This progression table uses the fast 150/100-clip subset protocol (`v1 → v5_soup`) for quick comparison against Whisper baselines. See the **Full 2,418-Clip Unified Evaluation** table directly below for `v6` through the current `v10_clean_ctc_muon` release.*

| Model | Size (MiB) | Clean FLEURS (150) WER % | Clean CV17 (150) WER % | Speaker-Sim FLEURS (100) WER % | Speaker-Sim CV17 (100) WER % | **Subset 4-Mean WER %** | CV17 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `whistle-base` (`es` zero-shot) | 16.90 | 97.63 | 92.73 | — | — | — | 290.5 ms |
| `faster-whisper-tiny-int8` | 72.04 | 25.21 | 40.86 | 35.99 | 51.60 | 38.42 | 367.8 ms |
| `faster-whisper-base-int8` | 138.49 | **16.65** | 30.37 | **22.50** | 35.73 | 26.31 | 674.8 ms |
| `whistle-ptbr-v1` (LoRA r=32, 34h) | 28.10 | 39.77 | 44.28 | — | — | — | 223.1 ms |
| `whistle-ptbr-v2` (Full QAT, 84h) | 28.10 | 28.00 | 29.63 | — | — | — | 154.6 ms |
| `whistle-ptbr-v3` (Clean stage-2, 138h) | 28.10 | 24.82 | 27.70 | 32.26 | 32.52 | 29.33 | 178.1 ms |
| `whistle-ptbr-v4` (Parakeet aug, 388h) | 28.10 | 19.86 | **21.60** | 24.97 | **25.65** | 23.02 | 151.7 ms |
| `whistle-ptbr-v5` (Cooldown, 588h) | 28.10 | 18.34 | 22.57 | **24.42** | 27.33 | 23.17 | 153.5 ms |
| `whistle-ptbr` (`v5_soup`, prior release) | 28.10 | 18.90 | 22.46 | 24.42 | 25.65 | 22.86 | 152.1 ms |

### Full Held-Out Test Sets — Unified Native Cactus CPU Eval (All 2,418 Clips, Current `v10_clean_ctc_muon` Release)

*Benchmarked in native `cactus.transcribe()` on CPU (`v10`: `RTF = 0.0452`, `p50 = 527 ms` on FLEURS; `RTF = 0.0367`, `p50 = 167 ms` on CV17). Speaker-Sim sets are deterministic acoustic transforms of the same 2 test datasets (so clean & speaker-sim share reference sentences). Transparency note: `v10_clean_ctc_muon` combines 1 full clean epoch (`8,415` steps) + warm-started Auxiliary CTC + corpus denoising/teacher repair (no separate noisy-data 1-epoch control was run); ~5–10% of the 1,664 teacher repairs have minor Whisper imperfections.*

| Model (`28.10 MiB` W4A8 `.cact`) | FLEURS Clean (909 / 346 sents) | CV17 Clean (300) | FLEURS Spk-Sim (909) | CV17 Spk-Sim (300) | **4-Bench Mean (2,418)** |
|---|---:|---:|---:|---:|---:|
| `v5_soup` (AdamW Model Soup) | 19.01% (`7.94%` CER) | 22.49% (`8.38%` CER) | 23.93% (`10.37%` CER) | 29.15% (`11.76%` CER) | 23.65% |
| `v6_adamw_ctrl` (+2.8k AdamW+EMA ctrl) | 19.03% (`+0.01 pp, p=0.914`) | 22.70% | 24.00% | 29.15% | 23.72% |
| `v6_muon_qat` (+2.8k Hybrid Muon+EMA) | 18.54% (`7.79%`, `p=0.0018` vs ctrl) | 22.33% (`8.39%`) | 23.39% (`10.16%`, `p=0.0020`) | 28.79% (`11.69%`) | 23.26% |
| `v7_muon_full` (+1 full 622h epoch Muon) | 17.33% (`7.36%`, `p<0.0001`) | 22.02% (`8.27%`) | 22.04% (`9.64%`, `p<0.0001`) | 29.15% (`11.80%`) | 22.63% |
| `v8_ctc_muon` (+3.5k Aux CTC + Muon) | 17.15% (`7.28%`) | 21.24% (`8.04%`) | 21.80% (`9.59%`) | 29.15% (`11.79%`) | 22.34% |
| `v9_wer_grpo` (+400 Dr.GRPO WER-RL) | 17.08% (`7.26%`) | 21.08% (`7.99%`) | 21.77% (`9.56%`) | 28.21% (`11.56%`) | 22.03% |
| **`whistle-ptbr.cact` (`v10_clean_ctc_muon`, current)** | **16.26%** (`6.99%` CER, **`p<0.0001`** vs `v7`) | **20.67%** (`7.70%` CER, **`p=0.0446`** vs `v7`) | **20.92%** (`9.27%` CER, **`p<0.0001`** vs `v7`) | **27.64%** (`11.28%` CER, **`p=0.0422`** vs `v7`) | **21.37%** (**-1.26 pp** vs `v7`, **-2.28 pp** vs `v5`) |

*Paired cluster-bootstrap 95% CIs (10,000 resamples, FLEURS clustered by 346 unique sentences, full per-utterance JSON in [results/v10_clean_paired_bootstrap.json](results/v10_clean_paired_bootstrap.json)): `v10_clean_ctc_muon` vs `v7_muon_full` = `[-1.41, -0.73]` pp (`p < 0.0001`) on FLEURS Clean, `[-2.65, -0.05]` pp (`p = 0.0446`) on CV17 Clean, `[-1.49, -0.78]` pp (`p < 0.0001`) on FLEURS Spk-Sim, and `[-2.91, -0.05]` pp (`p = 0.0422`) on CV17 Spk-Sim. Companion study & scripts: [github.com/marcelolx/math-for-llms](https://github.com/marcelolx/math-for-llms).*

---

## How It Works (Architecture & Training Design)

1. **Tokenizer Extension ([pt_tokens.txt](pt_tokens.txt) → `+436` pieces + `<|pt|>`):**
   - Whistle's base 8,192 SentencePiece vocabulary lacks native pieces for almost all Portuguese diacritics (`áàâãéêíóôõúç`), causing 2-byte UTF-8 fallbacks (`<0xC3><0xA3>`).
   - Adding 101 Portuguese tokens via `cactus.model.whistle_finetune.WhistleTokenizer` generates **436 native pieces** (0 split warnings) plus the `<|pt|>` language tag, cutting PT-BR token counts by **~45%** and speeding up CPU decoding by **~3×**.
2. **Bit-Exact PyTorch CUDA CQ4-STE QAT Port ([src/whistle_ptbr/whistle_torch.py](src/whistle_ptbr/whistle_torch.py)):**
   - `cactus-compute[train]` uses JAX/Flax, which is CPU-only on native Windows.
   - We ported the full Whistle architecture (3-stage strided Stem, 8-layer Encoder + 8-layer Decoder with 4-lane Sinkhorn mHC, HadamardMLP, RoPE, 3-tap causal QKV convs, uint32 FNV-hashed Engram tables, and CQ W4A8 + KV8 straight-through quantization) to PyTorch CUDA and verified numerical parity against JAX `Whistle.apply` (`5.4e-6` mean abs diff in FP32; 99.994% exact elementwise agreement on CQ4 Lloyd-Max Hadamard quantization).
   - To fit all **55.4M trainable parameters** inside **4 GB VRAM** (peak ~2.5 GB VRAM on a GTX 1650):
     - Dynamic length-bucketed batching (`LengthBucketBatchSampler`) avoids padding short clips to 30s (verified mathematically equivalent to 30s padding).
     - Fetched-only row-wise CQ4-STE on the two 9.44M-param Engram tables (exact, 100× faster).
     - Activation checkpointing + **CPU-RAM EMA** (`0 MB` extra VRAM) + atomic power-loss-safe `--auto-resume` (`resume_state.pt`).
3. **Parakeet-Ultra-Inspired Acoustic Robustness ([src/whistle_ptbr/augment.py](src/whistle_ptbr/augment.py)):**
   - GPU-native **SpecAugment** (2 frequency + 2 time masks inside `encode()`).
   - Waveform augmentations: speed perturbation (`0.92–1.08×`), synthetic room reverberation (`RT60 0.10–0.45s`), speaker/mic bandpass EQ + spectral tilt, colored ambient room noise (`12–34 dB` SNR), and dynamic soft-clipping.
4. **Why Full-Model QAT + Multi-Stage Curriculum + Model Soup?**
   - **LoRA (`v1`)** only adapts 6.5% of weights; frozen base embeddings and frozen 18.87M Engram n-gram tables bottleneck a brand-new language at ~40% WER.
   - **Full-Model W4A8 QAT (`v2 → v3`)** unlocks all 55.4M parameters, and dropping uncased datasets (`MLS`/`CETUC`) after Stage 1 restores clean capitalization, digits, and punctuation on long clips.
   - **Scale + Parakeet Aug (`v4`, 388h)** + **Unsmoothed Cooldown (`v5`, 588h)** + **`0.35 × v4 + 0.65 × v5` Model Soup** ([soup_export.py](src/whistle_ptbr/soup_export.py)) delivers the best accuracy across both clean and noisy benchmarks.

---

## Complete Replication Guide (From Scratch)

### Requirements
- **GPU:** Any NVIDIA CUDA GPU with **≥ 4 GB VRAM** (tested on a 4 GB GTX 1650; faster GPUs like RTX 3060/4090 will finish in a fraction of the time).
- **Disk space:** ~75 GB free for the full ~600h 16 kHz PCM16 WAV training corpus (or ~5 GB if you only run the quick `v1` 34h experiment).
- **Python:** 3.12 + [`uv`](https://docs.astral.sh/uv/).

### Step 0 — Clone & Install Environment

```bash
git clone https://github.com/marcelolx/whistle-ptbr.git
cd whistle-ptbr
uv sync
```

Set `PYTHONPATH=src` before running module commands:
- **Windows PowerShell:** `$env:PYTHONPATH = "src"; $py = ".venv\Scripts\python.exe"`
- **Linux / macOS:** `export PYTHONPATH=src; py=".venv/bin/python"`

*(On first run, `cactus-compute` automatically fetches the base Apache-2.0 `checkpoints/whistle_cq4.safetensors` from Hugging Face.)*

### Step 1 — Prepare Commercial-Safe PT-BR Datasets

All scripts enforce strict normalized-text deduplication against `val.jsonl`, `fleurs_test.jsonl`, and `cv_test.jsonl` (zero test leakage) and support resuming after network/power interruptions:

```bash
# 1a. Base 34h corpus + held-out validation & test sets (FLEURS, CV17, CETUC, MLS)
$py -m whistle_ptbr.prepare_data

# 1b. Expand to 84h (adds YODAS-Granary asr_only pt000+100 + extra MLS) -> data/train_v2.jsonl
$py -m whistle_ptbr.prepare_data_v2 --yodas-hours 85 --cv22-hours 15 --mls-extra-hours 12

# 1c. Build 100% cased & punctuated 110h Stage-2 corpus (adds CV22 tar + YODAS pt101-103) -> data/train_v3.jsonl
$py -m whistle_ptbr.prepare_data_v3 --yodas-v3-hours 45 --yodas-min-dur 2.5 --cv22-hours 20 --fleurs-repeat 2

# 1d. Build ~608h effective corpus (adds 45h BRSpeech + 460h long 3.5-24s YODAS-Granary ast/) -> data/train_v4.jsonl
# Note: for v4 we first ran with --yodas-ast-hours 260 (388h unique), then extended to --yodas-ast-hours 460 (588h unique) for v5.
$py -m whistle_ptbr.prepare_data_v4 --yodas-ast-hours 260 --brspeech-hours 45 --min-dur 3.5 --max-dur 24.0 --max-per-video 35 --fleurs-repeat 3 --workers 3
```

### Step 2 — Train Stages (`v2 → v3 → v4 → v5`)

All training runs support `--auto-resume` (atomically saving full model + EMA + optimizer + scheduler + batch cursor to `runs/<tag>/resume_state.pt` every `--eval-every-steps`).

```bash
# Stage 1 (v2): Full-Model 55.4M W4A8 QAT from base Whistle on 84h (3 epochs)
$py -m whistle_ptbr.train_cuda --tag v2_full_e3 --full-finetune \
  --train data/train_v2.jsonl --epochs 3 --batch-size 8 --grad-accum 3 \
  --lr 1.5e-4 --emb-lr-mult 2.5 --rows-lr-mult 3.5 --weight-decay 0.01 \
  --augment-mode basic --eval-every-steps 1565 --auto-resume

# Stage 2 (v3): Clean 100% cased & punctuated polish on 110h (2 epochs)
$py -m whistle_ptbr.train_cuda --tag v3_full_clean --full-finetune \
  --resume-full runs/v2_full_e3/best_full.pt --train data/train_v3.jsonl \
  --epochs 2 --batch-size 8 --grad-accum 3 \
  --lr 8e-5 --emb-lr-mult 2.0 --rows-lr-mult 2.5 --weight-decay 0.01 \
  --augment-mode basic --eval-every-steps 1806 --auto-resume

# Stage 3 (v4): Parakeet-style speaker/reverb/EQ/noise aug + SpecAugment + EMA on 408h (2 epochs)
$py -m whistle_ptbr.train_cuda --tag v4_parakeet --full-finetune \
  --resume-full runs/v3_full_clean/best_full.pt --train data/train_v4.jsonl \
  --epochs 2 --batch-size 8 --grad-accum 4 \
  --lr 8e-5 --emb-lr-mult 2.0 --rows-lr-mult 2.5 --weight-decay 0.01 \
  --augment-mode parakeet --spec-augment --label-smoothing 0.05 \
  --ema-decay 0.999 --ema-every 5 --eval-every-steps 1200 --auto-resume

# Expand YODAS-ast from 260h -> 460h (+200h fresh Brazilian YouTube) before Stage 4:
$py -m whistle_ptbr.prepare_data_v4 --yodas-ast-hours 460 --brspeech-hours 45 --min-dur 3.5 --max-dur 24.0 --max-per-video 35 --fleurs-repeat 3 --workers 3

# Stage 4 (v5): Unsmoothed balanced cooldown on 608h (1 epoch)
$py -m whistle_ptbr.train_cuda --tag v5_cooldown --full-finetune \
  --resume-full runs/v4_parakeet/best_full.pt --train data/train_v4.jsonl \
  --epochs 1 --batch-size 8 --grad-accum 4 \
  --lr 4e-5 --emb-lr-mult 1.8 --rows-lr-mult 2.0 --weight-decay 0.01 \
  --augment-mode parakeet_cool --spec-augment --label-smoothing 0.0 \
  --ema-decay 0.999 --ema-every 5 --eval-every-steps 1200 --auto-resume
```

*(PowerShell helper scripts [resume_v4.ps1](resume_v4.ps1) and [resume_v5.ps1](resume_v5.ps1) are also included for one-command Windows recovery.)*

### Step 3 — Model Soup & Export `.cact`

```bash
$py -m whistle_ptbr.soup_export \
  --checkpoints runs/v4_parakeet/best_full.pt runs/v5_cooldown/last_full.pt \
  --weights 0.35 0.65 \
  --out exports/whistle-ptbr.cact
```

### Step 4 — Reproduce Benchmarks

```bash
# 150-clip clean comparison against Base Whistle, faster-whisper-tiny, and faster-whisper-base
$py -m whistle_ptbr.benchmark --whistle-cact exports/whistle-ptbr.cact --whistle-lang pt --limit 150 --tag repro_clean

# 100-clip speaker-to-mic + room reverb robustness test
$py -m whistle_ptbr.benchmark --whistle-cact exports/whistle-ptbr.cact --whistle-lang pt --speaker-sim --skip-baselines --limit 100 --tag repro_speakersim

# Full held-out test sets (all 909 FLEURS pt_br clips + all 300 CommonVoice 17 pt clips)
$py -m whistle_ptbr.benchmark --whistle-cact exports/whistle-ptbr.cact --whistle-lang pt --skip-baselines --limit 0 --tag repro_fullset
```

---

## Commercial-Safe Training Data Attribution

All training and evaluation corpora are ungated and permissively licensed:

| Dataset | License | Hours Used | Role |
|---|---|---:|---|
| `espnet/yodas-granary` (`ast/`, `pt000`, `pt100–103`) | CC-BY 3.0 | 460.00 h | Long (`3.5–24s`) conversational BR YouTube (Whisper-large-v3 + Qwen-2.5 labeled) |
| `espnet/yodas-granary` (`asr_only/`, `pt000`, `pt100–103`) | CC-BY 3.0 | 48.40 h | Short/medium (`≥2.5s`) conversational BR YouTube |
| `freds0/BRSpeech` (`train`) | CC-BY 4.0 | 45.00 h | Clean formal/literary Brazilian Portuguese narration |
| `fsicoli/common_voice_17_0` + `22_0` (`pt` train) | CC0 1.0 | 24.82 h | Crowd-sourced PT mics (strictly disjoint from `cv_test`) |
| `google/fleurs` (`pt_br` train) | CC-BY 4.0 | 10.01 h | Clean Brazilian Portuguese prose (`val`/`test` strictly held out) |
| `facebook/multilingual_librispeech` (`portuguese`) | CC-BY 4.0 | 18.00 h | Stage-1 acoustic diversity |
| `falabrasil/cetuc` | MIT | 8.00 h | Stage-1 Brazilian Portuguese studio speech |

## Repository Layout

```
whistle-ptbr/
├── pt_tokens.txt                  # 101 Portuguese tokens (+436 SentencePiece pieces)
├── SHA256SUMS.txt                 # Checksum for whistle-ptbr.cact
├── MODEL_CARD.md                  # Hugging Face model card
├── CACTUS_FINDINGS.md             # Standalone Cactus Compute findings & issue draft
├── resume_v4.ps1 / resume_v5.ps1  # Power-loss-safe Windows launchers
├── results/                       # JSON & Markdown benchmark logs (v1..v6 paired bootstrap)
└── src/whistle_ptbr/
    ├── whistle_torch.py           # Bit-exact PyTorch CUDA Whistle + CQ4-STE + SpecAugment
    ├── muon.py                    # Hybrid Muon (5-step Newton-Schulz + decoupled AdamW)
    ├── train_muon.py              # Hybrid Muon CQ W4A8 QAT trainer + CPU EMA + auto-resume
    ├── augment.py                 # Speaker EQ, room reverb, colored noise, speed perturbation
    ├── train_cuda.py              # LoRA & Full-Model AdamW QAT trainer + CPU EMA + auto-resume
    ├── soup_export.py             # Linear Model Soup merger & native .cact exporter
    ├── prepare_data*.py           # Resumable, leak-free commercial-safe dataset builders
    ├── benchmark.py               # CPU benchmark harness (clean & --speaker-sim)
    └── demo_server.py             # Local browser live-mic tester vs faster-whisper
```

## License

Released under **Apache-2.0** (matching `Cactus-Compute/whistle`). See [LICENSE](LICENSE) and dataset attribution above.
