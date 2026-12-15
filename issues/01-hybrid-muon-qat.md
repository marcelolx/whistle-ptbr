<!--
Suggested Title for cactus-compute/cactus:
Hybrid Muon QAT for Whistle: -0.49 pp vs matched AdamW+EMA control (p=0.0018); full-epoch continuation reaches 17.33% FLEURS pt-BR WER
-->

> **Note:** Both the experiments/code and this write-up were developed with the assistance of LLMs. While we ran independent checks across the numbers and code, mistakes are still possible — all scripts, weights, and raw per-utterance bootstrap JSONs are linked below for verification.

While training our open-source Brazilian Portuguese Whistle model ([`marcelolx/whistle-ptbr`](https://huggingface.co/marcelolx/whistle-ptbr), context in [#172](https://github.com/cactus-compute/cactus/issues/172)), we tested **Hybrid Muon** (Jordan et al., 2024 — 5-step Newton-Schulz orthogonalized updates on Whistle's 30.4M hidden 2D/3D kernels + decoupled AdamW on embeddings, Engram tables, norms, and biases) inside full CQ W4A8 QAT.

Because this is purely a **training-side optimizer change**, it exports to the exact same `28.10 MiB` `.cact` binary format with **zero runtime, kernel, or latency overhead**.

---

### 1. Controlled 2,800-Step Comparison vs. AdamW+EMA Continuation (`v6`)

Starting from our published `v5_soup` AdamW checkpoint (`val_loss = 0.3669`), we ran two 2,800-step CQ W4A8 QAT continuations with matched data (`train_v4.jsonl`, `seed = 1337`), `parakeet_cool` + SpecAugment, cosine LR schedule, checkpoint selection (`val.jsonl`), and CPU EMA (`0.998` updated every 5 steps):

- **`v6_adamw_ctrl`** (AdamW `lr = 3.5e-5`, `betas = (0.9, 0.98)`)
- **`v6_muon_qat`** (Hybrid Muon `lr_muon = 1.2e-3`, Nesterov momentum `0.95` on 30.4M 2D/3D hidden kernels + AdamW `lr = 3.5e-5`, `betas = (0.9, 0.95)` on embeddings/Engram/1D)

*Transparency & confounds:*
- Both EMA checkpoints retain $0.998^{560} \approx 32.6\%$ `v5_soup` weight plus $67.4\%$ of their respective 2,800-step trajectories.
- The AdamW control used `betas = (0.9, 0.98)` (vs `(0.9, 0.95)` in HybridMuon's AdamW subgroup) and a single untuned LR (`3.5e-5`), while `lr_muon = 1.2e-3` was chosen a priori as a conservative fine-tune step size (not tuned on FLEURS test).
- Single training seed per arm (bootstrap CIs capture test-set variance, not training-seed variance).
- `v6_muon_qat` was produced by an equivalent original training script with identical data/schedule/EMA/grouping; [`whistle_control_train.py --opt muon`](https://github.com/marcelolx/math-for-llms/blob/v2.0/src/math_for_llms/whistle_control_train.py) provides the unified reproducible recipe.

### 2. Full 622-Hour Epoch Continuation (`v7`)

We then continued `v6_muon_qat` for 1 full epoch (`8,527` steps, `lr_muon = 9e-4`, `lr_adamw = 2.5e-5`, `ema = 0.9988/5` → `~12.9%` `v6` / `~87.1%` new full-epoch Muon trajectory; *no 8,527-step AdamW counterpart was run, so `v7`-vs-`v6`/`v5` measures additional training rather than optimizer choice alone*). Validation loss rose slightly by `+0.0004` during the 426-step LR re-warmup (step 850: `0.3537`), then fell at every checkpoint from step 1,700 onward to `0.3315` (step 8,527).

### 3. Native `cactus.transcribe()` CPU Evaluation (All 2,418 Full-Test Clips)

Evaluated on CPU with identical `cactus.transcribe()` settings (WER is deterministic; latency from the `v7` session: `RTF = 0.049`, `p50 = 578 ms` on FLEURS). Speaker-Sim sets are deterministic acoustic transforms (speaker EQ + reverb + colored noise) of the same 2 test sets.

| Model (`28.10 MiB` `.cact`) | Val Loss (EMA) | FLEURS Clean WER (CER) | CV17 Clean (300) | FLEURS Spk-Sim (909) | CV17 Spk-Sim (300) | 4-Bench Mean |
|---|---:|---:|---:|---:|---:|---:|
| `v5_soup` (AdamW baseline) | `0.3669` | `19.01%` (`7.94%`) | `22.49%` | `23.93%` | `29.15%` | `23.65%` |
| `v6_adamw_ctrl` (+2.8k AdamW+EMA) | `0.3629` | `19.03%` (`7.92%`) | `22.70%` | `24.00%` | `29.15%` | `23.72%` |
| `v6_muon_qat` (+2.8k Hybrid Muon+EMA) | `0.3534` | `18.54%` (`7.79%`) | `22.33%` | `23.39%` | **`28.79%`** | `23.26%` |
| **`v7_muon_full` (+1 full 622h epoch Muon)** | **`0.3315`** | **`17.33%`** (`7.36%`) | **`22.02%`** | **`22.04%`** | `29.15%` | **`22.63%`** |

**Cluster-level paired bootstrap 95% CIs** (10,000 resamples; FLEURS clustered by its 346 unique normalized reference sentences; two-sided CI-inversion $p$-values; `v6`-vs-control and `v7` come from two separate paired-bootstrap JSONs):
- **`v6_adamw_ctrl` vs `v5_soup`** (2,800-step matched control): `+0.01 pp` unrounded (`[-0.20, +0.23]`, `p = 0.914` — null effect; extra QAT + EMA alone did not explain the gain).
- **`v6_muon_qat` vs `v6_adamw_ctrl`** (2,800-step matched control):
  - FLEURS Clean: **`-0.49 pp`**, 95% CI **`[-0.80, -0.17]`**, **`p = 0.0018`** (survives conservative Bonferroni across all 4 tests: `0.0072`)
  - FLEURS Speaker-Sim: **`-0.61 pp`**, 95% CI **`[-0.98, -0.25]`**, **`p = 0.0020`** (Bonferroni `0.0080`)
  - CV17 Clean / Speaker-Sim: `-0.36 pp` (`p = 0.579` / `0.600`, directionally favourable within 300-clip noise)
- **`v7_muon_full` vs `v6_muon_qat` / `v5_soup`** (additional full-epoch training, not optimizer-controlled):
  - FLEURS Clean: **`-1.21 pp`** vs `v6` (`[-1.54, -0.88]`, **`p < 1e-4`**, 0 of 10,000 resamples crossed 0); **`-1.68 pp`** vs `v5_soup` (`[-2.12, -1.25]`, **`p < 1e-4`**)
  - FLEURS Speaker-Sim: **`-1.35 pp`** vs `v6` (`[-1.72, -0.98]`, **`p < 1e-4`**); **`-1.89 pp`** vs `v5_soup` (`[-2.34, -1.45]`, **`p < 1e-4`**)
  - CV17 Clean: `-0.31 pp` vs `v6` / `-0.47 pp` vs `v5_soup` (`[-1.92, +1.05]`, `p = 0.558`, n.s.)
  - CV17 Speaker-Sim: `+0.36 pp` vs `v6` (`p = 0.625`, n.s.) / `0.00 pp` vs `v5_soup` (`p = 1.000`, n.s.)

*(In companion 12.6M text Micro-LM ablations at a short 12.3M-token / ~1 tok-per-param budget on WikiText-103, Muon + QK-Norm [`43.52 ± 0.24 PPL`] also outperformed our best swept AdamW [`55.64 ± 3.21 PPL`, 3 seeds].)*

---

### Suggestion & Links

Our PyTorch reference is ~40 lines of Muon logic (5-step Newton-Schulz with `max(1, m/n)**0.5` scaling over the last two dimensions of 2D/3D hidden kernels — which naturally orthogonalizes 3D layer-stacked `nn.scan` kernels per-layer slice — while keeping embeddings/Engram/1D on AdamW). For Cactus's JAX/Flax pipeline, `optax.contrib.muon` (version-dependent) with the same 2D/3D parameter grouping could be tested directly with zero `.cact` or inference changes.

- PyTorch reference & trainers: [`whistle-ptbr/src/whistle_ptbr/muon.py`](https://github.com/marcelolx/whistle-ptbr/blob/v7.0/src/whistle_ptbr/muon.py), [`train_muon.py`](https://github.com/marcelolx/whistle-ptbr/blob/v7.0/src/whistle_ptbr/train_muon.py) (`v7`), [`whistle_control_train.py`](https://github.com/marcelolx/math-for-llms/blob/v2.0/src/math_for_llms/whistle_control_train.py) (`v6` control)
- Full study, editorial plots & per-utterance bootstrap JSONs: [`marcelolx.github.io/math-for-llms`](https://marcelolx.github.io/math-for-llms/) | [`github.com/marcelolx/math-for-llms` (`v2.0`)](https://github.com/marcelolx/math-for-llms/tree/v2.0)
- Published `v7` weights (`28.10 MiB`): [`huggingface.co/marcelolx/whistle-ptbr` (`v7.0`)](https://huggingface.co/marcelolx/whistle-ptbr/tree/v7.0)
