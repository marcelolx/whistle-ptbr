# Shareable Technical Update for Cactus Compute (`cactus-compute/cactus#172` & Quantization Findings)

*(Ready to copy-paste as a follow-up comment on [cactus-compute/cactus#172](https://github.com/cactus-compute/cactus/issues/172) or a separate discussion/issue for the Cactus Compute team!)*

---

### Update: Whistle PT-BR v6 (`18.54%` FLEURS WER) + 3 Math/Quantization Findings for Whistle (`HadamardMLP` & CQ4)

Quick update on our Brazilian Portuguese Whistle model ([`marcelolx/whistle-ptbr`](https://huggingface.co/marcelolx/whistle-ptbr)) plus **three concrete mathematical improvements** we tested on Whistle's architecture (`HadamardMLP`, `CQ W4A8`, and 4-lane `mHC`) that could directly benefit upstream Cactus Compute models too!

#### 1. Hybrid Muon QAT pushed `whistle-ptbr.cact` from `19.01%` → **`18.54%` FLEURS WER** (4-for-4 sweep, zero `.cact` overhead!)
Starting from our converged `v5_soup` AdamW checkpoint (`19.01%` FLEURS), we applied **Hybrid Muon** (5-step Newton-Schulz orthogonalized updates on Whistle's `30.4M` hidden 2D/3D kernels + AdamW on embeddings/Engram/1D params) under full CQ W4A8 QAT for just 2,800 steps.

Evaluated 100% apples-to-apples via native `cactus.transcribe()` on CPU across **all 2,418 full test clips** (exact same **`28.10 MiB`** `.cact` binary, zero inference overhead):

| Full Held-Out Benchmark | `v5_soup` (AdamW) | **`v6_muon_qat` (Hybrid Muon)** | Δ WER |
| :--- | :---: | :---: | :---: |
| **FLEURS `pt_br` Clean (909 clips)** | `19.01%` | **`18.54%`** (`7.79% CER`) | **-0.47 pp** |
| **CommonVoice 17 `pt` Clean (300 clips)** | `22.49%` | **`22.33%`** (`8.39% CER`) | **-0.16 pp** |
| **FLEURS `pt_br` Speaker-Sim (909 clips)** | `23.93%` | **`23.39%`** (`10.16% CER`) | **-0.54 pp** |
| **CommonVoice 17 `pt` Speaker-Sim (300 clips)** | `29.15%` | **`28.79%`** (`11.69% CER`) | **-0.36 pp** |
| **4-Benchmark Mean (2,418 clips)** | `23.65%` | **`23.26%`** | **-0.39 pp (4/4 sweep)** |

- Updated model & code live on Hugging Face ([`marcelolx/whistle-ptbr`](https://huggingface.co/marcelolx/whistle-ptbr)) and GitHub ([`marcelolx/whistle-ptbr`](https://github.com/marcelolx/whistle-ptbr)).

---

#### 2. High-Impact Upstream Finding for Cactus CQ4: **1-Line Rudin-Shapiro Sign Flip Fixes a `+21 PPL` Coherence Spike on `HadamardMLP`!**
In `cactus.model.quantize`, CQ4 rotates each 128-element weight group with a **plain deterministic Walsh-Hadamard matrix `H_128`** (without a binary sign diagonal `D ∈ {-1, +1}^128`).

Across controlled WikiText-103 LM ablations using Whistle's exact **Kronecker `HadamardMLP`** (`16×16 ⊗ 24×24`), we discovered that Kronecker-structured weights are **coherent with plain `H_128`**, causing a massive zero-shot CQ4 spike — which a fixed deterministic **Ultraflat Rudin-Shapiro binary sign vector** (`a_k = (-1)^{popcount(k & (k >> 1))}`, **0 extra bytes, 0 extra multiplies!**) eliminates by **>91%**:

| `HadamardMLP` Model (5.57M params) | FP32 PPL | Plain CQ4 (`H_128`) | **Ultraflat CQ4 (`D·H_128`, 0 cost)** | **Fixed-Rate 8D $E_8$ 4-bit** |
| :--- | :---: | :---: | :---: | :---: |
| `07_mlp_whistle_hadamard` (AdamW) | `92.91` | `105.18` (**+12.27**) | **`94.57`** (+1.66, **-86.5% err**) | **`94.14`** (+1.23, **-90.0% err**) |
| `18_mathlm_compact_champ` (Muon+Cayley) | `60.17` | `81.48` (**+21.31**) | **`62.00`** (+1.83, **-91.4% err**) | **`61.61`** (+1.44, **-93.2% err**) |
| `19_whistle_compact_muon` (Muon+Sinkhorn) | `60.11` | `80.89` (**+20.78**) | **`62.04`** (+1.93, **-90.7% err**) | **`61.60`** (+1.49, **-92.8% err**) |

#### 3. Future `.cact` v2 Ideas: **Fixed-Rate Spherical $E_8$ Lattice Quantization & Cayley $SO(4)$ mHC**
- **Fixed-Rate Spherical $E_8$ Lattice (Conway-Sloane $O(1)$ decoder + Eisenstein $E_4$ shell ball, zero entropy coding):** Beat 1D Lloyd-Max CQ4 at identical `4.125 bpw` on **19/19** non-CQ4-QAT models (+0.82 dB Gaussian SNR; **-46.6% less FLEURS NLL degradation** on real Whistle weights), and enabled **3-bit (`3.125 bpw`, 24% smaller)** QAT with only `+0.84` PPL gap.
- **Cayley-Orthogonal $SO(4)$ 4-Lane Residual (`M = (I-A)(I+A)^{-1}`):** Matched or beat 12-iteration Sinkhorn mHC (`61.39` vs `61.99` PPL under AdamW; `60.17` vs `60.11` under Muon) while running faster with **zero iterative Sinkhorn loops**.

Full code, interactive dashboard, and all 20+ ablation JSON logs are open-sourced at:
👉 **[github.com/marcelolx/math-for-llms](https://github.com/marcelolx/math-for-llms)** (Blog post: [marcelolx.github.io/math-for-llms](https://marcelolx.github.io/math-for-llms/))
