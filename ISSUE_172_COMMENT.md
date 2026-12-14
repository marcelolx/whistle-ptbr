In case anyone needs Brazilian Portuguese (`pt-BR`) today while waiting for the next official Whistle release, I trained and released a dedicated **Apache-2.0** `whistle-ptbr.cact` (`28.10 MiB`, W4A8) on top of `Cactus-Compute/whistle` using exclusively commercial-safe datasets (CC-BY / CC0 / MIT):

- **Hugging Face (ready-to-use `.cact`):** https://huggingface.co/marcelolx/whistle-ptbr
- **Training code, benchmarks & full replication guide:** https://github.com/marcelolx/whistle-ptbr

### Quick Usage
```python
from huggingface_hub import hf_hub_download
import cactus

weights = hf_hub_download("marcelolx/whistle-ptbr", "whistle-ptbr.cact")
print(cactus.transcribe("audio.wav", weights=weights, language="pt")["text"])
```

### Benchmarks (CPU, Greedy Decoding)

| Model | Size (MiB) | FLEURS `pt_br` (150) WER % | CV17 `pt` (150) WER % | Speaker-Sim FLEURS (100) WER % | Speaker-Sim CV17 (100) WER % | 4-Bench Mean WER % | CV17 p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `whistle` base (`es` zero-shot) | 16.90 | 97.63 | 92.73 | — | — | — | 290.5 ms |
| `faster-whisper-tiny-int8` | 72.04 | 25.21 | 40.86 | 35.99 | 51.60 | 38.42 | 367.8 ms |
| `faster-whisper-base-int8` | 138.49 | **16.65** | 30.37 | **22.50** | 35.73 | 26.31 | 674.8 ms |
| **`whistle-ptbr.cact` (this model)** | **28.10** | **18.90** | **22.46** | **24.42** | **25.65** | **22.86** | **152.1 ms** |

**Full held-out test sets (`whistle-ptbr.cact`, CPU):**
- **FLEURS `pt_br` test (all 909 clips / 3.15h):** `19.01% WER`, `7.94% CER`, `0.0454 RTF` (~22× real-time, `p50 = 528 ms`), `20/20` auto-detected as `pt`
- **Common Voice 17 `pt` test (all 300 clips):** `22.49% WER`, `8.38% CER`, `0.0359 RTF` (~28× real-time, `p50 = 163 ms`)

### Notes that might be helpful for the official PT release
1. **Tokenizer diacritics (`pt_tokens.txt` → `+436` pieces):** Almost all Portuguese accented characters (`áàâãéêíóôõúç`) fall back to 2-byte UTF-8 tokens (`<0xC3><0xA3>`) in the base 8,192 SentencePiece vocab. Extending with 101 Portuguese tokens (436 native pieces via `WhistleTokenizer`) + `<|pt|>` cut PT-BR token lengths by ~45% and sped up CPU decode ~3×.
2. **LoRA vs. Full-Model CQ W4A8 QAT:** Standard 15-target attention LoRA (`r=32`) plateaued around `39.8%` FLEURS / `44.3%` CV17 WER on 34h, mainly bottlenecked by frozen base embeddings and frozen Engram tables. Unfreezing all 55.4M weights (including Engrams via fetched-only row-wise CQ4-STE) + scaling to ~622h of commercial-safe PT-BR (`espnet/yodas-granary`, `freds0/BRSpeech`, `CommonVoice 17/22`, `FLEURS`, `MLS`, `CETUC`) with SpecAugment, speaker/reverb/noise augmentation, CPU EMA, and a `0.35/0.65` weight soup brought FLEURS down to `19.01%` — all trained on a single 4 GB GTX 1650 using a bit-exact PyTorch CUDA port of `whistle.py` (since JAX is CPU-only on native Windows).
3. **Export size note:** `cactus whistle build` writes uniform W4 (`28.10 MiB`) rather than the mixed 2–4 bit deployment map used in the `16.92 MiB` base release; if mixed-bit export is exposed in `cactus whistle build` later, this same checkpoint could shrink to ~17 MiB too.

*(Note: this is a dedicated `pt-BR` fine-tune, so the original 7 European languages are not retained in this checkpoint.)*
