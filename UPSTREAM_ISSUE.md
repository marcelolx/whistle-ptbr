# [Contribution / Showcase] Brazilian Portuguese (`pt-BR`) Support for Whistle (`whistle-ptbr.cact`)

Hi Cactus Compute team!

We trained a dedicated **Brazilian Portuguese (`pt-BR`)** model on top of `Cactus-Compute/whistle` (`checkpoints/whistle_cq4.safetensors`) using **only commercial-safe, ungated datasets** (CC-BY 3.0 / CC-BY 4.0 / CC0 1.0 / MIT), and wanted to share the weights, benchmark results, tokenizer findings, and full reproduction code in case you'd like to bring Portuguese (`pt`) into an official Whistle release!

## Links
- **Hugging Face model & `.cact` binary (Apache-2.0):** https://huggingface.co/marcelolx/whistle-ptbr
- **Full training, replication & benchmark repository (Apache-2.0):** https://github.com/marcelolx/whistle-ptbr
- **`whistle-ptbr.cact` SHA-256:** `0FA497E16A82ED80E6D9DB7C2E5A508C88FC887CC4B615A78BDE2C579EB77092`

## Results (CPU Inference via `cactus.transcribe`)

### Clean & Speaker-Playback Benchmark Comparison

| Model | Size (MiB) | Clean FLEURS (150) WER % | Clean CV17 (150) WER % | Speaker-Sim FLEURS (100) WER % | Speaker-Sim CV17 (100) WER % | **4-Bench Mean WER %** | CV17 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `whistle` base (`es` zero-shot) | 16.90 | 97.63 | 92.73 | — | — | — | 290.5 ms |
| `faster-whisper-tiny-int8` | 72.04 | 25.21 | 40.86 | 35.99 | 51.60 | 38.42 | 367.8 ms |
| `faster-whisper-base-int8` | 138.49 | **16.65** | 30.37 | **22.50** | 35.73 | 26.31 | 674.8 ms |
| `whistle-ptbr` v1 (LoRA r=32, 34h) | 28.10 | 39.77 | 44.28 | — | — | — | 223.1 ms |
| `whistle-ptbr` v2 (Full QAT, 84h) | 28.10 | 28.00 | 29.63 | — | — | — | 154.6 ms |
| `whistle-ptbr` v3 (Clean stage-2, 138h) | 28.10 | 24.82 | 27.70 | 32.26 | 32.52 | 29.33 | 178.1 ms |
| `whistle-ptbr` v4 (Parakeet aug, 388h) | 28.10 | 19.86 | **21.60** | 24.97 | **25.65** | 23.02 | 151.7 ms |
| `whistle-ptbr` v5 (Cooldown, 588h) | 28.10 | 18.34 | 22.57 | **24.42** | 27.33 | 23.17 | 153.5 ms |
| **`whistle-ptbr.cact` (`v5_soup`, final)** | **28.10** | **18.90** | **22.46** | **24.42** | **25.65** | **22.86** | **152.1 ms** |

### Full Held-Out Test Sets (`whistle-ptbr.cact`)
- **FLEURS `pt_br` test (all 909 clips / 3.15h):** **`19.01% WER`**, **`7.94% CER`**, **`0.0454 RTF`** (~22× real-time, `p50 = 528.4 ms`), `20/20` auto-detected as `pt` — **2.4 WER points better than official Whistle's 7-language FLEURS average (`21.4%`)**.
- **Common Voice 17 `pt` test (all 300 clips):** **`22.49% WER`**, **`8.38% CER`**, **`0.0359 RTF`** (~28× real-time, `p50 = 162.9 ms`).

## Key Findings Useful for Upstream Whistle

1. **Portuguese Tokenizer Gap (`pt_tokens.txt` → `+436` pieces):**
   - In the base 8,192 SentencePiece vocabulary, almost all Portuguese diacritics (`á, à, â, ã, ê, í, ô, õ, ú, ç`) fall back to 2-byte UTF-8 pieces (`<0xC3><0xA3>`).
   - Adding 101 Portuguese tokens (436 pieces via `WhistleTokenizer`) cut PT-BR token count by **~45%** (e.g., 37 → 19 tokens) and sped up CPU inference by **~3×** over zero-shot base Whistle.
2. **LoRA vs. Full-Model CQ W4A8 QAT for Brand-New Languages:**
   - Standard 15-target attention LoRA (`r=32`, 3.6M params) plateaued at `39.77%` FLEURS / `44.28%` CV17 WER on 34h, mainly limited by frozen base embeddings and frozen 18.87M Engram n-gram tables.
   - Full-model CQ W4A8 QAT (including Engram tables via fetched-only row-wise CQ4-STE) + scaling to ~588h of clean cased/punctuated Brazilian Portuguese dropped WER all the way to **`19.01%` full FLEURS / `22.49%` full CV17** — beating `faster-whisper-base` across our 4-benchmark suite at 1/5th the size.
3. **Acoustic Robustness & Cooldown Soup:**
   - Adding GPU SpecAugment + simulated room reverb + speaker/mic bandpass EQ + colored ambient noise + speed perturbation (`v4`) cut speaker-playback WER by **-7.3 pts** and clean WER by **-5.0 pts**.
   - An unsmoothed cooldown epoch on 588h (`v5`) followed by a `0.35 × v4 + 0.65 × v5` linear Model Soup delivered the strongest overall model (**22.86% 4-bench mean WER**).
4. **Commercial-Safe Data Sources (~622h total):**
   - `espnet/yodas-granary` (`ast/` 460h + `asr_only/` 48h, CC-BY 3.0)
   - `freds0/BRSpeech` (45h, CC-BY 4.0)
   - `fsicoli/common_voice_17_0` + `22_0` (24.8h, CC0 1.0)
   - `google/fleurs` (`pt_br` train 10h, CC-BY 4.0)
   - Stage-1 also used `facebook/multilingual_librispeech` (18h, CC-BY 4.0) and `falabrasil/cetuc` (8h, MIT).
5. **Export Size Note:**
   - `cactus whistle build` outputs uniform W4 (`28.10 MiB`), whereas published base `whistle.cact` is `16.92 MiB` (mixed-bit CQ deployment map). If Cactus exposes its mixed-bit deployment map in `cactus whistle build`, this exact model can shrink to ~17 MiB too.
