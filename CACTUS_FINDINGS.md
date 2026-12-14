<!--
Suggested GitHub Issue Title for cactus-compute/cactus:
"Whistle & CQ4 findings: Hybrid Muon QAT (-1.68 pp FLEURS WER to 17.33%, p<0.0001), single-stage Rudin-Shapiro D*H fix for plain-H DC clipping, and fixed-rate E8 lattice quantization"
-->

# Whistle & CQ4 Engineering Findings: Hybrid Muon QAT, Single-Stage Rudin-Shapiro `D·H`, and Fixed-Rate $E_8$ Quantization

While building and fine-tuning our open-source Brazilian Portuguese Whistle model ([`marcelolx/whistle-ptbr`](https://huggingface.co/marcelolx/whistle-ptbr), discussed in [#172](https://github.com/cactus-compute/cactus/issues/172)), we ran a broader controlled study ([`marcelolx/math-for-llms`](https://github.com/marcelolx/math-for-llms) | [interactive report](https://marcelolx.github.io/math-for-llms/)) testing optimizer, rotation, and quantization improvements directly applicable to **Whistle** and **Cactus CQ4** across all languages.

Everything below went through an independent skeptical code & math audit, with matched continuation controls, multi-seed ablations, and cluster-level paired bootstrap 95% confidence intervals.

---

## 1. Training-Only Win (Zero `.cact` Format Changes): Hybrid Muon CQ W4A8 QAT

Applying **Hybrid Muon** (Jordan et al., 2024 — 5-step Newton-Schulz orthogonalized updates on Whistle's 30.4M 2D/3D hidden kernels + AdamW on embeddings, Engram tables, norms, and biases) directly inside CQ W4A8 QAT significantly outperforms an AdamW+EMA continuation control (matched data, schedule, EMA, and selection) with **zero change to `.cact` size (`28.10 MiB`) or CPU latency (`RTF 0.049`)**.

### Controlled 2,800-Step Continuation from `v5_soup` (Unified Native `cactus.transcribe()` CPU Eval)

Starting from the exact same `v5_soup` checkpoint (`val_loss = 0.3669`), we ran 2,800 CQ W4A8 QAT steps with matched data, schedule, EMA, and selection (`train_v4.jsonl`, `seed=1337`, `parakeet_cool` + SpecAugment, cosine LR, CPU EMA `0.998` every 5 steps — so **both** models retain `0.998^560 ≈ 32.6%` `v5_soup` weight + `67.4%` trajectory average; note the AdamW control used a single untuned `lr=3.5e-5` and `betas=(0.9, 0.98)` vs `(0.9, 0.95)` in HybridMuon's AdamW subgroup) and benchmarked all three `.cact` binaries back-to-back in a single Cactus CPU run:

| Model (`28.10 MiB` `.cact`, RTF `0.049`) | Val Loss (EMA) | FLEURS Clean (909 clips / 346 sents) | CV17 Clean (300 clips) | FLEURS Speaker-Sim (909) | CV17 Speaker-Sim (300) | 4-Bench Mean |
|---|---:|---:|---:|---:|---:|---:|
| `v5_soup` (AdamW Model Soup baseline) | `0.3669` | `19.01%` | `22.49%` | `23.93%` | `29.15%` | `23.65%` |
| `v6_adamw_ctrl` (+2,800 steps AdamW+EMA) | `0.3629` (`-0.0040`) | `19.03%` (`+0.01 pp, p=0.914`) | `22.70%` | `24.00%` | `29.15%` | `23.72%` |
| `v6_muon_qat` (+2,800 steps Hybrid Muon+EMA) | `0.3534` (`-0.0136`, **3.4×**) | `18.54%` (`-0.49 pp` vs AdamW) | `22.33%` (`-0.36 pp`) | `23.39%` (`-0.61 pp` vs AdamW) | **`28.79%`** (`-0.36 pp`) | `23.26%` |
| **`v7_muon_full` (+1 full 622h epoch Hybrid Muon\*)** | **`0.3315`** (**`-0.0354`**) | **`17.33%`** (**`-1.68 pp`** vs `v5_soup`) | **`22.02%`** (`-0.47 pp`) | **`22.04%`** (**`-1.89 pp`** vs `v5_soup`) | `29.15%` (`0.00 pp`) | **`22.63%`** (**`-1.02 pp`**) |

*\*Note on `v7_muon_full`:* Full 1-epoch (`8,527` steps, `lr_muon=9e-4`, `ema=0.9988/5` → ~12.9% `v6` / ~87.1% new full-epoch Muon trajectory) continuation from `v6_muon_qat` without an 8,527-step AdamW counterpart (only the 2,800-step `v6_adamw_ctrl` matched control was run).

**Cluster-level paired bootstrap 95% CIs (10,000 resamples; FLEURS clustered by 346 unique reference sentences):**
- **`v6_adamw_ctrl` vs `v5_soup` (2,800-step matched control):** `+0.01 pp`, 95% CI `[-0.20, +0.23]`, `p = 0.914` (null effect — extra QAT + EMA alone does not explain the gain).
- **`v6_muon_qat` vs `v6_adamw_ctrl` (2,800-step matched control):**
  - **FLEURS Clean:** **`-0.49 pp`**, 95% CI **`[-0.80, -0.17]`**, **`p = 0.0018`** (statistically significant)
  - **FLEURS Speaker-Sim:** **`-0.61 pp`**, 95% CI **`[-0.98, -0.25]`**, **`p = 0.0020`** (statistically significant)
  - **CV17 Clean / Speaker-Sim:** `-0.36 pp` (95% CI `[-1.53, +0.83]`, `p = 0.579` — directionally positive, within 300-clip noise).
- **`v7_muon_full` vs `v6_muon_qat` (and vs `v5_soup`) — 0 of 10,000 resamples crossed zero on FLEURS:**
  - **FLEURS Clean:** **`18.54% → 17.33%`** (`-1.21 pp`, CI `[-1.54, -0.88]`, **`p < 0.0001`**; **`-1.68 pp`** vs `v5_soup`, CI `[-2.12, -1.25]`, **`p < 0.0001`**)
  - **FLEURS Speaker-Sim:** **`23.39% → 22.04%`** (`-1.35 pp`, CI `[-1.72, -0.98]`, **`p < 0.0001`**; **`-1.89 pp`** vs `v5_soup`, CI `[-2.34, -1.45]`, **`p < 0.0001`**)
  - **CV17 Clean:** `22.33% → 22.02%` (`-0.31 pp`, CI `[-1.75, +1.15]`, ns); **CV17 Speaker-Sim:** `28.79% → 29.15%` (`+0.36 pp`, ns).

This mirrors our controlled 12.6M Micro-LM ablations (WikiText-103, full 282k val split, 3 seeds), where **Muon + QK-Norm** (`43.52 ± 0.24 PPL`) beat the strongest AdamW in our 3-LR × branch-scale sweep (`lr=3e-3` + QK-Norm + GPT-2 `1/√(2L)` residual scaling: `55.64 ± 3.21 PPL`) by **−21.8%** with 13× lower seed variance.

**Actionable suggestion for Cactus:** Hybrid Muon is a drop-in optimizer change (`src/whistle_ptbr/muon.py` / `src/math_for_llms/optimizers.py`) that requires zero kernel or format changes and can be tested directly in Cactus's JAX/Flax pretraining/fine-tuning stack.

---

## 2. Single-Stage Rudin-Shapiro `D·H_128` Fixes Plain-`H` CQ4 DC-Clipping (1 WHT, 0 Extra Multiplies)

Plain Sylvester Hadamard $H_{128}$ (used in CQ4) has a real failure mode whenever quantized weight groups develop a non-zero group mean / DC component (common in tied embeddings/LM heads and in models paired with identity-initialized `HadamardMLP` + SiLU, which inject a positive-mean DC direction into the residual stream). Sylvester $H_{128}$ maps the DC vector $\mathbf{1}$ onto a **single coefficient** (`1.0`), which is clipped to `0.2415` by 16-level Gaussian Lloyd-Max (`2.7326 / √128`), causing a correlated error across rows.

- **Synthetic DC+1.0 stress test (`2048 × 128`):** Plain `H_128` collapses to **`6.48 dB`**, whereas single-stage Rudin-Shapiro **`RS1 = diag(s_RS) @ H_128`** recovers **`20.60 dB`** (beating single-stage random signs `20.23 dB` and 2-stage `R2` `20.28 dB`).
- **3-seed `5.57M` `WhistleHadamardMLP` + Muon (`FP32 = 55.92 ± 0.75 PPL`, full 282k val; Kronecker MLP factors unquantized, only `tok_emb` + attention quantized):**
  - **All quantized tensors:** Plain `H` = **`74.48 PPL`** (`+18.56`) → **Single-stage `RS1 = D·H`** = **`57.79 PPL`** (`+1.87`, eliminating **90.0%** of the collapse; matching/edging random signs `57.82` and 2-stage `R2` `57.82`).
  - **Per-tensor breakdown:** Quantizing `tok_emb_only` alone under plain `H` spikes to **`72.12 PPL`** (**87.3%** of the entire collapse!) vs **`56.72 PPL`** under `RS1 (D·H)`. Attention-only drops from `57.36 → 56.96`.

This sits in the established randomized-Hadamard family (**QuIP#**, **QuaRot**, **SpinQuant**), with one crisp engineering advantage for **Rudin-Shapiro signs** over random $\pm 1$ signs: at $n=128$, random $\pm 1$ sign draws exceed Lloyd-Max's `0.2415` DC ceiling **58% of the time**, whereas Rudin-Shapiro's quadratic Boolean plateaued Walsh spectrum deterministically guarantees $\max_j |(D_{\mathrm{RS}} H_{128} \mathbf{1})_j| = 1/8 = 0.125 < 0.2415$ with zero RNG seed state:

```python
# Exact single-stage RS1 = diag(s_RS) @ H_128 evaluated above (1 WHT, 0 extra multiplies, 128 sign flips)
rs_signs = torch.tensor([1.0 if ((k & (k >> 1)).bit_count() % 2 == 0) else -1.0 for k in range(128)])
R1 = rs_signs[:, None] * H_128
```

---

## 3. Strictly Fixed-Rate $E_8$ Lattice Quantization for Future 2-Bit / 3-Bit Compression

If Cactus explores sub-4-bit (3-bit / 2-bit) weight formats in the future, we benchmarked strictly fixed-rate spherical lattice codebooks ($A_2$, $D_4$, $E_8$, verified zero bit-budget overflow; cf. **QuIP# E8P** and **Conway & Sloane**) under `RS1 = D·H` across all **54.9M Whistle PT-BR weights** and the full **385-clip FLEURS-val** split (`val.jsonl`, weight-only quantization with FP32 activations):

| Method (`RS1 = D·H`, Group-128 Scale) | Exact bpw | Est. Weight MiB | Whistle Weight SNR | FLEURS-val NLL (385 clips) |
|---|---:|---:|---:|---:|
| FP32 Unquantized (Oracle) | 32.000 | 209.49 | $\infty$ | `0.38144` |
| Whistle-CQ4 (Plain $H$, QAT-matched\*) | 4.125 | 27.00 | 20.55 dB | `0.37335`\* |
| 1D Lloyd-Max 4-bit | 4.125 | 27.00 | 20.32 dB | `0.39931` |
| **$E_8$ Lattice 4-bit** | **4.125** | **27.00** | **21.18 dB** (`+0.86 dB`) | `0.39718` |
| 1D Lloyd-Max 3-bit | 3.125 | 20.46 | 14.63 dB | `0.46087` |
| **$E_8$ Lattice 3-bit** | **3.125** | **20.46** | **15.71 dB** (`+1.08 dB`) | **`0.44052`** (`-25.6%` penalty) |
| 1D Lloyd-Max 2-bit | 2.125 | 13.91 | 9.33 dB | `1.16573` |
| $A_2$ Hexagonal 2-bit (exact 16 pts) | 2.125 | 13.91 | 9.36 dB | `1.42917` |
| **$E_8$ Lattice 2-bit** | **2.125** | **13.91** | **10.17 dB** (`+0.84 dB`) | **`0.96808`** (`-25.2%` penalty) |

*\*Caveats:* (1) On weights already trained with plain-$H$ CQ4 QAT, matched plain-$H$ CQ4 still beats zero-shot $E_8$; $E_8$'s advantage is for zero-shot PTQ (winning on 100% of our non-CQ4-QAT Micro-LMs) or future 2/3-bit formats. (2) While Conway-Sloane nearest-point decoding is $O(1)$, fixed-rate indexing into a $4.16 \times 10^9$-point 4-bit $E_8$ ball is non-trivial and not implemented here; 2-bit LUT codebooks (such as QuIP# E8P) are much simpler for SIMD/NEON kernels.

---

## 4. Honest Negative Result Worth Sharing: 4-Lane mHC at Small Scale

In our 12.6M Micro-LM testbed (3 seeds, full 282k val), once 4-lane symmetry is properly broken (`lane_divergence = 0.39–0.83`), **both** 4-lane Sinkhorn mHC (`44.54 ± 0.41` Muon; `84.89 ± 3.73` AdamW) and 4-lane Cayley $SO(4)$ (`45.03 ± 1.22` Muon; `114.56 ± 42.66` AdamW) underperformed their matched 1-lane controls (`43.52 ± 0.24` Muon; `64.21 ± 1.95` AdamW `0.5×` RMSNorm) at ~35% lower training throughput. At Whistle's 55M scale / larger token budgets this trade-off may differ, so we are not suggesting removing mHC from Whistle — just sharing that at ~12M scale, multi-lane mixers were net negative compared to simple residual scaling + Muon.

---

## Links & Reproducibility

- Full peer-reviewed report, all 43 Micro-LM JSONs, Suite 1 & Suite 3 paired-bootstrap scripts: [`github.com/marcelolx/math-for-llms`](https://github.com/marcelolx/math-for-llms)
- Interactive charts: [`marcelolx.github.io/math-for-llms`](https://marcelolx.github.io/math-for-llms/)
- Whistle PT-BR v6 weights & PyTorch CUDA QAT / Muon code: [`github.com/marcelolx/whistle-ptbr`](https://github.com/marcelolx/whistle-ptbr) | [`huggingface.co/marcelolx/whistle-ptbr`](https://huggingface.co/marcelolx/whistle-ptbr) (PT-BR context in [#172](https://github.com/cactus-compute/cactus/issues/172))
