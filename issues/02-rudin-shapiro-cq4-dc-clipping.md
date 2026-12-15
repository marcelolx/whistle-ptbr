<!--
Suggested Title for cactus-compute/cactus:
CQ4 quantization note: plain Sylvester H_128 DC-clipping failure mode & single-stage Rudin-Shapiro pre-WHT sign flip
-->

> **Note:** Both the experiments/code and this write-up were developed with the assistance of LLMs. While we ran independent checks across the math, code, and runs, mistakes are still possible — all reproduction scripts and raw result JSONs are linked below for verification.

While running controlled quantization experiments alongside our Whistle PT-BR work ([#172](https://github.com/cactus-compute/cactus/issues/172), full write-up at [`marcelolx.github.io/math-for-llms`](https://marcelolx.github.io/math-for-llms/)), we observed a sharp, reproducible failure mode of **plain Sylvester Walsh-Hadamard $H_{128}$** in CQ4 scalar quantization — along with a deterministic **pre-WHT Rudin-Shapiro sign flip** that eliminates ~90% of the perplexity spike with zero extra multiplications (128 sign flips before the existing 128-point WHT).

---

### 1. The Failure Mode: DC-Component Clipping Under Plain $H_{128}$

In CQ4, each 128-element weight group is rotated by normalized $H_{128}$ (scaled by $1/\sqrt{128}$), unit-normalized, and mapped to a 16-level unit-variance Gaussian Lloyd-Max codebook whose largest tick is $2.7326 / \sqrt{128} \approx \mathbf{0.2415}$.

Whenever a weight group develops a strong group mean / DC component — which we observed predominantly in the tied embedding/LM head of `HadamardMLP` models (and suspect is induced by identity-initialized Kronecker factors + positive-mean SiLU writing a DC bias into the residual stream) — **plain Sylvester $H_{128}$ concentrates the entire DC direction into a single coordinate** (`1.0` for a pure DC row, or `~0.71` for `DC = 1.0 * rms`). Lloyd-Max clips that coordinate to `0.2415`, systematically shrinking the DC component of every affected row in the same direction.

- **Synthetic `DC + 1.0 * rms` stress test (`2048 × 128`, 4.125 bpw):**
  - Plain $H_{128}$: **`6.48 dB`** (catastrophic collapse)
  - Single-stage random $\pm 1$ signs (`D_rand @ H_128`, row-vector convention): `20.23 dB`
  - 2-stage double-RHT (`D1 @ H @ D2 @ H`): `20.28 dB`
  - **Single-stage Rudin-Shapiro (`D_RS @ H_128`, sign flip before WHT):** **`20.60 dB`**
  - *(Note: asymmetric Uniform-INT4 at `4.25 bpw` scores `23.01 dB` here because its per-group zero-point absorbs constant shifts; rotated CQ4 wins on isotropic zero-mean weights at lower bitrate, `20.33` vs `20.02 dB`.)*

### 2. Reproducible Micro-LM Evidence & Per-Tensor Breakdown

- **Setup:** 3-seed `5.57M` Micro-LMs using Whistle's `HadamardMLP`, trained with Hybrid Muon (`lr_muon = 0.025`, `qat_mode = none`, zero-shot PTQ) on WikiText-103 8k BPE and evaluated on the full 282,624-token validation split. The small `16×16`/`24×24` Kronecker factors stay unquantized; only tied `tok_emb` (`3.15M`) and attention `q/k/v/o_proj` (`2.36M`) are CQ4-quantized.

| Quantized Scope (3 seeds, FP32 = `55.92 ± 0.75`) | Plain `CQ4 (H_128)` | **Single-Stage `RS1` (pre-WHT RS flip)** | `Rand1` (pre-WHT random) | `R2` (2 WHTs) |
|---|---:|---:|---:|---:|
| **All quantized tensors** | **`74.48`** (`+18.56`) | **`57.79`** (`+1.87`, **~90% [89.9%] drop**) | `57.82` | `57.82` |
| `tok_emb_only` (tied embedding / LM head) | **`72.12`** (`+16.20`, **87.3% of spike**) | **`56.72`** (`+0.80`) | `56.79` | `56.73` |
| `attn_only` (`q/k/v/o_proj`) | `57.36` (`+1.44`) | `56.96` (`+1.04`) | `56.93` | `57.00` |

The AdamW-trained twin (`20_compact_had_adamw`, 1 seed, `FP32 = 71.45`) exhibits the exact same failure mode: plain $H_{128}$ spikes to **`80.33`** (`+8.88`, with `tok_emb_only = 79.91`), while single-stage `RS1` recovers **`72.86`** (`+1.41`).

### 3. Why Rudin-Shapiro Pre-WHT Sign Flips Over Random $\pm 1$ Signs?

Applying a $\pm 1$ sign diagonal before $H_{128}$ sits in the established randomized-Hadamard family (**QuIP#**, Tseng et al. 2024; **QuaRot**, Ashkboos et al. 2024; **SpinQuant**, Liu et al. 2024). Using the deterministic **Rudin-Shapiro** sequence $s_k = (-1)^{\mathrm{popcount}(k \,\&\, (k \gg 1))}$ gives one clean guarantee at $n = 128$:

- For random $\pm 1$ sign draws at $n = 128$, the maximum Walsh coefficient of the unit DC vector still exceeds Lloyd-Max's `0.2415` ceiling **more than half (~56–58%) of the time**.
- Because the Rudin-Shapiro sequence is a quadratic Boolean function with a plateaued Walsh spectrum, applying the sign flip **before** the normalized WHT **deterministically guarantees**:
  $$\max_j \left|(\mathbf{1}^\top D_{\mathrm{RS}} H_{128})_j\right| = \max_j \left|(H_{128} D_{\mathrm{RS}} \mathbf{1})_j\right| = \frac{1}{8} = \mathbf{0.125} < 0.2415$$
  (for unit vector $\mathbf{1}/\sqrt{128}$ and $H_{128}$ normalized by $1/\sqrt{128}$).

**Important sign-side convention (sign flip MUST happen BEFORE the WHT, not after):**
```python
# H_128 is normalized by 1/sqrt(128). Row-vector convention (w_group shape: [..., 128]):
rs_signs = torch.tensor([1.0 if ((k & (k >> 1)).bit_count() % 2 == 0) else -1.0 for k in range(128)])
R1 = rs_signs[:, None] * H_128        # diag(s) @ H (row-vector convention)

w_rot = w_group @ R1                  # == WHT(w_group * rs_signs): sign flip BEFORE the WHT
w_hat = (q_unit * norm) @ R1.T        # dequant: == WHT(q_unit * norm) * rs_signs
# Do NOT compute R1 @ w_group or w_group @ (H_128 * rs_signs[None, :]) — that flips AFTER WHT and leaves DC at 1.0!
```

### Deployment & Scope Note for Cactus

- This is **not** a drop-in swap for existing checkpoints already QAT-trained with plain $H_{128}$ (on `whistle-ptbr`, matched plain-$H$ CQ4 beats any unmatched zero-shot rotation).
- It requires **zero extra multiplies (128 sign flips)**, though wherever Cactus applies/undoes $H_{128}$ at runtime (e.g., online activation rotation or inside the CQ4 dequant kernel), the matching `rs_signs` flip and a `.cact` format/version flag would be needed — curious where $H_{128}$ is applied in Cactus's current CQ4 runtime!
- **Reproduction:** §1 synthetic DC + lattice benchmark: [`src/math_for_llms/eval_lattice_gaussian.py`](https://github.com/marcelolx/math-for-llms/blob/v2.0/src/math_for_llms/eval_lattice_gaussian.py); §2 Micro-LM suite: [`src/math_for_llms/run_suite2_v2.py`](https://github.com/marcelolx/math-for-llms/blob/v2.0/src/math_for_llms/run_suite2_v2.py) | Editorial summary: [`marcelolx.github.io/math-for-llms`](https://marcelolx.github.io/math-for-llms/)
