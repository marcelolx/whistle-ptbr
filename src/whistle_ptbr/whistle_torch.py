"""Bit-exact PyTorch CUDA implementation of Cactus Whistle + CQ W4A8 QAT LoRA.

Matches `cactus.model.whistle.Whistle`, `cactus.model.architecture`, and
`cactus.model.quantize` numerically so LoRA adapters + new vocabulary rows trained
on NVIDIA CUDA GPUs can be exported directly via `cactus.model.checkpoints.write_adapter`
and compiled natively with `cactus whistle build --lora <adapter>.safetensors`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from cactus.model.architecture import ENGRAM_CONV_TAPS, _ENGRAM_PRIME, _ENGRAM_SEED, _HADA_PERM_SEEDS
from cactus.model.config import _hada_blocks, engram_geometry
from cactus.model.quantize import (
    CQ_GROUP_SIZE,
    WEIGHT_BITS,
    _cq_codebook_np,
    _cq_hadamard_np,
)
from cactus.model.whistle import WhistleConfig, mel_matrix


# ---------------------------------------------------------------------------
# Quantization primitives (exact match to cactus.model.quantize)
# ---------------------------------------------------------------------------

def fake_quant_ste(x: torch.Tensor, group_size: int, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    D = x.shape[-1]
    pad = (-D) % group_size
    xp = F.pad(x, (0, pad)) if pad else x
    g = xp.reshape(*xp.shape[:-1], -1, group_size).float()
    absmax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(absmax > 0, absmax / qmax, torch.ones_like(absmax))
    q = torch.clamp(torch.round(g / scale), -qmax - 1, qmax) * scale
    q = q.reshape(xp.shape).to(x.dtype)
    if pad:
        q = q[..., :D]
    return x + (q - x).detach()


def fake_quant_act(x: torch.Tensor, quant: bool) -> torch.Tensor:
    if not quant:
        return x
    return fake_quant_ste(x, x.shape[-1], 8)


def fake_quant_a8_head(x: torch.Tensor, quant: bool) -> torch.Tensor:
    if not quant:
        return x
    return fake_quant_ste(x, x.shape[-1], 8)


def cq_quantize_torch(
    w: torch.Tensor,
    cb: torch.Tensor,
    H: torch.Tensor,
    group_size: int = CQ_GROUP_SIZE,
) -> torch.Tensor:
    D = w.shape[-1]
    pad = (-D) % group_size
    wp = F.pad(w, (0, pad)) if pad else w
    groups = wp.reshape(*wp.shape[:-1], -1, group_size).float()
    rot = groups @ H
    norm = torch.sqrt(torch.sum(rot * rot, dim=-1, keepdim=True))
    unit = rot / torch.clamp(norm, min=1e-12)
    norm_fp16 = norm.to(torch.float16).to(torch.float32)

    flat = unit.reshape(-1)
    pos = torch.clamp(torch.searchsorted(cb, flat), 1, cb.shape[0] - 1)
    left = cb[pos - 1]
    right = cb[pos]
    idx = torch.where((flat - left).abs() <= (flat - right).abs(), pos - 1, pos)
    nearest = cb[idx].reshape(unit.shape)

    deq = (nearest * norm_fp16) @ H
    deq = deq.reshape(wp.shape).to(w.dtype)
    return deq[..., :D] if pad else deq


def cq_ste_torch(
    w: torch.Tensor,
    cb: torch.Tensor,
    H: torch.Tensor,
    reduce_second_last: bool = False,
    group_size: int = CQ_GROUP_SIZE,
) -> torch.Tensor:
    if reduce_second_last:
        wt = w.transpose(-1, -2)
        q = cq_quantize_torch(wt, cb, H, group_size).transpose(-1, -2)
    else:
        q = cq_quantize_torch(w, cb, H, group_size)
    return w + (q - w).detach()


# ---------------------------------------------------------------------------
# Architectural helpers (exact match to cactus.model.architecture & whistle)
# ---------------------------------------------------------------------------

def zc_rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rms = torch.sqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    return ((1.0 + scale.float()) * xf / rms).to(x.dtype)


def rms_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    log_K = logits
    for _ in range(iters):
        log_K = log_K - torch.logsumexp(log_K, dim=-1, keepdim=True)
        log_K = log_K - torch.logsumexp(log_K, dim=-2, keepdim=True)
    return torch.exp(log_K)


def precompute_rope_freqs_torch(
    head_dim: int, seq_len: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    half = x.shape[-1] // 2
    c = cos[:T][None, None, :, :]
    s = sin[:T][None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


def sinusoids_torch(dim: int, frames: int, device: torch.device) -> torch.Tensor:
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    ang = torch.arange(frames, device=device, dtype=torch.float32)[:, None] * torch.exp(
        -math.log(10000.0) / (half - 1) * idx
    )
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def shift_right(x: torch.Tensor, offset: int) -> torch.Tensor:
    if offset == 0:
        return x
    T = x.shape[1]
    if offset >= T:
        return torch.zeros_like(x)
    pad = torch.zeros((x.shape[0], offset, *x.shape[2:]), device=x.device, dtype=x.dtype)
    return torch.cat([pad, x[:, : T - offset]], dim=1)


def mask_diag_causal(seq_len: int, offset: int, device: torch.device) -> torch.Tensor:
    """Matches `_mask_diag(make_causal_mask(T), offset)` -> shape (1, T) bool."""
    pos = torch.arange(seq_len, device=device)
    return (pos >= offset).unsqueeze(0)


def engram_indices_torch(
    tokens: torch.Tensor, orders: tuple[int, ...], heads: int, slots: int
) -> torch.Tensor:
    """Bit-exact uint32 FNV-like n-gram hashing implemented safely in int64 on GPU."""
    u = tokens.to(torch.int64) & 0xFFFFFFFF
    idx_list = []
    for oi, order in enumerate(orders):
        for h in range(heads):
            seed = (_ENGRAM_SEED * (oi * heads + h + 1)) & 0xFFFFFFFF
            acc = torch.full_like(u, seed)
            for j in range(order):
                acc = ((acc ^ shift_right(u, j)) * _ENGRAM_PRIME) & 0xFFFFFFFF
            acc = (acc ^ (acc >> 15)) & 0xFFFFFFFF
            idx_list.append((acc % slots).to(torch.long))
    return torch.stack(idx_list, dim=-1)


def kron_apply(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lead = z.shape[:-1]
    z = z.reshape(*lead, a.shape[0], b.shape[0])
    z = torch.einsum("...ij,ik,jl->...kl", z, a, b)
    return z.reshape(*lead, a.shape[0] * b.shape[0])


def hadamard_mlp_torch(
    x: torch.Tensor,
    p: dict[str, torch.Tensor],
    p1: torch.Tensor,
    p2: torch.Tensor,
    d_model: int,
) -> torch.Tensor:
    cond = 1.0 + F.softmax(x @ p["cond_v"], dim=-1) @ p["cond_u"]
    z = kron_apply(p["d1"] * x, p["w1a"], p["w1b"])[..., p1]
    z = kron_apply(F.silu(p["d2"] * cond * z + p["b2"]), p["w2a"], p["w2b"])[..., p2]
    z = kron_apply(p["d3"] * z, p["w3a"], p["w3b"])
    return (p["d4"] * z)[..., :d_model]


# ---------------------------------------------------------------------------
# Feature extraction (exact match to cactus.model.whistle.features)
# ---------------------------------------------------------------------------

def features_torch(
    cfg: WhistleConfig,
    wav: torch.Tensor,
    lengths: torch.Tensor,
    window: torch.Tensor,
    mel_mat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch equivalent of `cactus.model.whistle.features`.

    Note: `jax.scipy.signal.stft(..., boundary="zeros", padded=False)` pads
    `win // 2` zeros on both ends, takes frames of length `win` with stride `hop`
    without extra tail padding, multiplies by `np.hanning(win)`, zero-pads each
    frame to `fft`, and computes `rfft`.
    """
    B, L = wav.shape
    mask_w = torch.arange(L, device=wav.device)[None, :] < lengths[:, None]
    wav = wav.float() * mask_w.float()

    half_win = cfg.win // 2
    padded = F.pad(wav, (half_win, half_win), mode="constant", value=0.0)
    frames = padded.unfold(dimension=1, size=cfg.win, step=cfg.hop)  # (B, T, win)
    windowed = frames * window[None, None, :]
    spec = torch.fft.rfft(windowed, n=cfg.fft, dim=-1)  # (B, T, fft//2 + 1)
    power = spec.real * spec.real + spec.imag * spec.imag
    x = torch.log(power @ mel_mat + (2.0 ** -24))

    feat_lengths = torch.div(lengths, cfg.hop, rounding_mode="floor")
    T = x.shape[1]
    feat_mask = (torch.arange(T, device=wav.device)[None, :] < feat_lengths[:, None]).unsqueeze(-1).float()
    n = torch.clamp(feat_lengths, min=1)[:, None, None].float()
    mean = (x * feat_mask).sum(dim=1, keepdim=True) / n
    var = (((x - mean) * feat_mask) ** 2).sum(dim=1, keepdim=True) / torch.clamp(n - 1.0, min=1.0)
    std = torch.sqrt(var)
    return (x - mean) / (std + 1e-5) * feat_mask, feat_lengths


# ---------------------------------------------------------------------------
# Whistle PyTorch CUDA Module with CQ4-STE LoRA + Trainable Vocab Rows
# ---------------------------------------------------------------------------

def _flatten_params(tree: dict[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in tree.items():
        name = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_params(v, name))
        else:
            out[name] = np.asarray(v, dtype=np.float32)
    return out


def _is_quant_key(path: str, ndim: int) -> bool:
    key = path.rsplit("/", 1)[-1]
    return (key in ("kernel", "embedding") or key.startswith("mhc_phi")) and ndim >= 2


def _reduces_second_last_key(path: str) -> bool:
    key = path.rsplit("/", 1)[-1]
    return key == "kernel" or key.startswith("mhc_phi")


class WhistleTorchLoRA(nn.Module):
    """Bit-exact PyTorch CUDA Whistle with native Cactus LoRA + new vocab rows.

    - Frozen base tensors are registered as buffers (pre-CQ4-quantized when `quant=True`
      for speed, while keeping raw FP32 base weights for LoRA target paths so
      `cq_ste(W_base + scale * A @ B)` matches `cactus.model.whistle_finetune` identically).
    - Trainable parameters are ONLY:
      1. `lora_A[path]`, `lora_B[path]` (exact 15 Cactus LoRA paths, or optional extra paths)
      2. `vocab_rows` (shape `(n_new_pieces + n_new_langs, dim)`)
    """

    def __init__(
        self,
        base_params: dict[str, Any],
        base_cfg: WhistleConfig,
        tuned_cfg: WhistleConfig,
        lora_paths: list[str],
        lora_rank: int,
        lora_alpha: float,
        init_rows: np.ndarray,
        n_new_pieces: int,
        seed: int = 0,
        use_checkpoint: bool = True,
        full_finetune: bool = False,
    ) -> None:
        super().__init__()
        self.base_cfg = base_cfg
        self.cfg = tuned_cfg
        self.full_finetune = bool(full_finetune)
        self.lora_paths = [] if self.full_finetune else list(lora_paths)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.scale = float(lora_alpha) / float(max(1, lora_rank))
        self.n_new_pieces = int(n_new_pieces)
        self.use_checkpoint = bool(use_checkpoint)
        self.spec_augment = False

        # Static DSP / CQ / Hadamard constants
        self.register_buffer("window", torch.from_numpy(np.hanning(base_cfg.win).astype(np.float32)))
        self.register_buffer("mel_mat", torch.from_numpy(mel_matrix(base_cfg)))
        self.register_buffer("cq_cb", torch.from_numpy(_cq_codebook_np(WEIGHT_BITS, CQ_GROUP_SIZE)))
        self.register_buffer("cq_H", torch.from_numpy(_cq_hadamard_np(CQ_GROUP_SIZE)))

        n_hada = 1 << (base_cfg.dim - 1).bit_length()
        p1 = np.random.RandomState(_HADA_PERM_SEEDS[0]).permutation(n_hada)
        p2 = np.random.RandomState(_HADA_PERM_SEEDS[1]).permutation(n_hada)
        self.register_buffer("hada_p1", torch.from_numpy(p1.astype(np.int64)))
        self.register_buffer("hada_p2", torch.from_numpy(p2.astype(np.int64)))

        # Precompute lane offsets for encoder & decoder LaneStacks
        for prefix, L, n in [
            ("enc", base_cfg.enc_layers, base_cfg.enc_lanes),
            ("dec", base_cfg.dec_layers, base_cfg.lanes),
        ]:
            lane = np.eye(n, dtype=np.float32)[np.arange(L) % n]
            self.register_buffer(f"{prefix}_pre_off", torch.from_numpy(8.0 * lane - 4.0))
            self.register_buffer(f"{prefix}_post_off", torch.from_numpy(-4.0 * (1.0 - lane)))

        # Engram site flags for decoder
        flags = np.zeros((base_cfg.dec_layers, len(base_cfg.sites)), dtype=np.float32)
        for s, layer in enumerate(base_cfg.sites):
            flags[layer, s] = 1.0
        self.register_buffer("dec_site_flags", torch.from_numpy(flags))

        flat = _flatten_params(base_params)
        self._buf_names: dict[str, str] = {}
        self._q_buf_names: dict[str, str] = {}
        self._full_key_map: dict[str, str] = {}
        self.full_params = nn.ParameterDict()
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self._lora_key_map: dict[str, str] = {}

        if self.full_finetune:
            # Make EVERY weight trainable under CQ W4A8 QAT
            for path, arr in flat.items():
                key = path.replace("/", "__")
                self.full_params[key] = nn.Parameter(torch.from_numpy(arr.copy()))
                self._full_key_map[path] = key
        else:
            # LoRA mode: frozen base buffers (pre-CQ4-quantized for non-LoRA leaves) + LoRA A/B
            lora_set = set(self.lora_paths)
            cb_cpu = self.cq_cb
            H_cpu = self.cq_H

            for path, arr in flat.items():
                safe = "w__" + path.replace("/", "__")
                t = torch.from_numpy(arr.copy())
                self.register_buffer(safe, t)
                self._buf_names[path] = safe

                if path not in lora_set and _is_quant_key(path, t.ndim):
                    qsafe = "wq__" + path.replace("/", "__")
                    qt = cq_quantize_torch(
                        t.transpose(-1, -2) if _reduces_second_last_key(path) else t,
                        cb_cpu,
                        H_cpu,
                        CQ_GROUP_SIZE,
                    )
                    if _reduces_second_last_key(path):
                        qt = qt.transpose(-1, -2).contiguous()
                    self.register_buffer(qsafe, qt)
                    self._q_buf_names[path] = qsafe

            gen = torch.Generator()
            gen.manual_seed(int(seed))
            for path in self.lora_paths:
                w = flat[path]
                in_dim, out_dim = w.shape[-2], w.shape[-1]
                lead = w.shape[:-2]
                key = path.replace("/", "__")
                self._lora_key_map[path] = key
                A = torch.randn((*lead, in_dim, self.lora_rank), generator=gen, dtype=torch.float32) / self.lora_rank
                B = torch.zeros((*lead, self.lora_rank, out_dim), dtype=torch.float32)
                self.lora_A[key] = nn.Parameter(A)
                self.lora_B[key] = nn.Parameter(B)

        # Trainable new vocabulary + language tag rows
        self.vocab_rows = nn.Parameter(torch.from_numpy(np.asarray(init_rows, dtype=np.float32).copy()))

    def _w(self, path: str, quant: bool, layer_idx: int | None = None) -> torch.Tensor:
        if self.full_finetune:
            w = self.full_params[self._full_key_map[path]]
            if layer_idx is not None:
                w = w[layer_idx]
            if quant and _is_quant_key(path, w.ndim):
                return cq_ste_torch(
                    w,
                    self.cq_cb,
                    self.cq_H,
                    reduce_second_last=_reduces_second_last_key(path),
                    group_size=CQ_GROUP_SIZE,
                )
            return w

        if path in self._lora_key_map:
            key = self._lora_key_map[path]
            base = getattr(self, self._buf_names[path])
            A = self.lora_A[key]
            B = self.lora_B[key]
            if layer_idx is not None:
                base, A, B = base[layer_idx], A[layer_idx], B[layer_idx]
            merged = base + self.scale * torch.matmul(A, B)
            if quant:
                return cq_ste_torch(
                    merged,
                    self.cq_cb,
                    self.cq_H,
                    reduce_second_last=_reduces_second_last_key(path),
                    group_size=CQ_GROUP_SIZE,
                )
            return merged
        if quant and path in self._q_buf_names:
            w = getattr(self, self._q_buf_names[path])
        else:
            w = getattr(self, self._buf_names[path])
        return w[layer_idx] if layer_idx is not None else w

    def _embedding_table(self, quant: bool) -> torch.Tensor:
        if self.full_finetune:
            base_emb = self.full_params[self._full_key_map["embedding/embedding"]]
            rows = self.vocab_rows
            if rows.shape[0] == 0:
                full = base_emb
            else:
                p = self.n_new_pieces
                t0 = self.base_cfg.text
                full = torch.cat([base_emb[:t0], rows[:p], base_emb[t0:], rows[p:]], dim=0)
            if quant:
                return cq_ste_torch(full, self.cq_cb, self.cq_H, reduce_second_last=False, group_size=CQ_GROUP_SIZE)
            return full

        base_emb = getattr(self, self._q_buf_names["embedding/embedding"] if quant else self._buf_names["embedding/embedding"])
        rows = self.vocab_rows
        if rows.shape[0] == 0:
            return base_emb
        if quant:
            rows = cq_ste_torch(rows, self.cq_cb, self.cq_H, reduce_second_last=False, group_size=CQ_GROUP_SIZE)
        p = self.n_new_pieces
        t0 = self.base_cfg.text
        return torch.cat([base_emb[:t0], rows[:p], base_emb[t0:], rows[p:]], dim=0)

    def _layer_dict(self, prefix: str, layer_idx: int, subkeys: list[str], quant: bool) -> dict[str, torch.Tensor]:
        return {k: self._w(f"{prefix}/{k}", quant, layer_idx=layer_idx) for k in subkeys}

    # --- Stem ---
    def _stem(self, x: torch.Tensor, lengths: torch.Tensor, quant: bool) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg

        def down(inp: torch.Tensor, w_hwio: torch.Tensor, cur_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # inp: (B, C, T, F), w_hwio: (3, 3, 1, C_out)
            w = w_hwio.permute(3, 2, 0, 1).contiguous()
            groups = inp.shape[1]
            out = F.conv2d(inp, w, stride=(2, 2), padding=(1, 1), groups=groups)
            new_len = torch.div(cur_len + 1, 2, rounding_mode="floor")
            T_out = out.shape[2]
            m = (torch.arange(T_out, device=out.device)[None, :] < new_len[:, None])[:, None, :, None].to(out.dtype)
            return out * m, new_len

        h = x.unsqueeze(1)  # (B, 1, T, 80)
        h, lengths = down(h, self._w("stem/w", quant), lengths)
        for i in range(1, c.stem_stages):
            h, lengths = down(F.silu(h), self._w(f"stem/dw_{i}", quant), lengths)
            pw = self._w(f"stem/pw_{i}/kernel", quant)  # (128, 128)
            h = torch.einsum("bctf,cd->bdtf", h, pw)
        # JAX: swapaxes(silu(x_nhwc), 2, 3).reshape(B, T, -1) -> C then F_out
        h = F.silu(h).permute(0, 2, 1, 3).reshape(x.shape[0], h.shape[2], -1)
        h = fake_quant_act(h, quant)
        out = h @ self._w("stem/out/kernel", quant)
        return out, lengths

    # --- Self-Attention (shared by Encoder & Decoder) ---
    def _self_attn(
        self,
        x: torch.Tensor,
        prefix: str,
        layer_idx: int,
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant: bool,
        qkv_conv_taps: int,
    ) -> torch.Tensor:
        c = self.cfg
        heads, kv_heads, qk_hd, v_hd = c.heads, c.kv_heads, c.qk_dim, c.v_dim
        B, T, _ = x.shape

        x = fake_quant_act(x, quant)
        q = x @ self._w(f"{prefix}/q_proj/kernel", quant, layer_idx=layer_idx)
        k = x @ self._w(f"{prefix}/k_proj/kernel", quant, layer_idx=layer_idx)
        v = x @ self._w(f"{prefix}/v_proj/kernel", quant, layer_idx=layer_idx)

        if qkv_conv_taps:
            qt = self._w(f"{prefix}/q_taps", quant, layer_idx=layer_idx)
            kt = self._w(f"{prefix}/k_taps", quant, layer_idx=layer_idx)
            vt = self._w(f"{prefix}/v_taps", quant, layer_idx=layer_idx)
            # Causal mask diagonal: position t >= j is valid, which shift_right already zero-pads!
            q_acc = qt[0] * q
            k_acc = kt[0] * k
            v_acc = vt[0] * v
            for j in range(1, qkv_conv_taps):
                q_acc = q_acc + qt[j] * shift_right(q, j)
                k_acc = k_acc + kt[j] * shift_right(k, j)
                v_acc = v_acc + vt[j] * shift_right(v, j)
            q, k, v = q_acc, k_acc, v_acc

        q = q.reshape(B, T, heads, qk_hd).transpose(1, 2)
        k = k.reshape(B, T, kv_heads, qk_hd).transpose(1, 2)
        v = v.reshape(B, T, kv_heads, v_hd).transpose(1, 2)

        q = zc_rms_norm(q, self._w(f"{prefix}/q_norm/scale", quant, layer_idx=layer_idx))
        k = zc_rms_norm(k, self._w(f"{prefix}/k_norm/scale", quant, layer_idx=layer_idx))

        q = apply_rope_torch(q, cos, sin)
        k = apply_rope_torch(k, cos, sin)

        q = fake_quant_a8_head(q, quant)
        k = fake_quant_a8_head(k, quant)
        v = fake_quant_a8_head(v, quant)

        repeats = heads // kv_heads
        if repeats > 1:
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(qk_hd)
        scores = scores.masked_fill(~mask, torch.finfo(torch.float32).min)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v.float()).to(x.dtype)
        out = out.transpose(1, 2).reshape(B, T, heads * v_hd)

        gate = torch.sigmoid(x @ self._w(f"{prefix}/gate_proj/kernel", quant, layer_idx=layer_idx))
        out = fake_quant_act(out * gate, quant)
        return out @ self._w(f"{prefix}/out_proj/kernel", quant, layer_idx=layer_idx)

    # --- Cross-Attention (Decoder) ---
    def _cross_attn(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        mem_mask: torch.Tensor,
        prefix: str,
        layer_idx: int,
        quant: bool,
    ) -> torch.Tensor:
        c = self.cfg
        heads, qk_hd, v_hd = c.heads, c.qk_dim, c.v_dim
        B, T_dec, _ = x.shape
        T_enc = mem.shape[1]

        x = fake_quant_act(x, quant)
        q = (x @ self._w(f"{prefix}/q_proj/kernel", quant, layer_idx=layer_idx)).reshape(B, T_dec, heads, qk_hd).transpose(1, 2)
        k = (mem @ self._w(f"{prefix}/k_proj/kernel", quant, layer_idx=layer_idx)).reshape(B, T_enc, heads, qk_hd).transpose(1, 2)
        v = (mem @ self._w(f"{prefix}/v_proj/kernel", quant, layer_idx=layer_idx)).reshape(B, T_enc, heads, v_hd).transpose(1, 2)

        q = zc_rms_norm(q, self._w(f"{prefix}/q_norm/scale", quant, layer_idx=layer_idx))
        k = zc_rms_norm(k, self._w(f"{prefix}/k_norm/scale", quant, layer_idx=layer_idx))

        q = fake_quant_a8_head(q, quant)
        k = fake_quant_a8_head(k, quant)
        v = fake_quant_a8_head(v, quant)

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(qk_hd)
        scores = scores.masked_fill(~mem_mask[:, None, None, :], torch.finfo(torch.float32).min)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v.float()).to(x.dtype)
        out = out.transpose(1, 2).reshape(B, T_dec, heads * v_hd)

        gate = torch.sigmoid(x @ self._w(f"{prefix}/gate_proj/kernel", quant, layer_idx=layer_idx))
        out = fake_quant_act(out * gate, quant)
        return out @ self._w(f"{prefix}/out_proj/kernel", quant, layer_idx=layer_idx)

    # --- Encoder Block + LaneStep ---
    def _encoder_lane_step(
        self,
        stream: torch.Tensor,
        layer_idx: int,
        mask: torch.Tensor,
        valid: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant: bool,
    ) -> torch.Tensor:
        B, T, n, C = stream.shape
        xf = stream.float()
        nx = fake_quant_act(rms_unit(stream.reshape(B, T, n * C)), quant)

        a_pre = self._w("encoder/mhc_a_pre", quant, layer_idx=layer_idx)
        phi_pre = self._w("encoder/mhc_phi_pre", quant, layer_idx=layer_idx).float()
        b_pre = self._w("encoder/mhc_b_pre", quant, layer_idx=layer_idx)
        hpre = torch.sigmoid(a_pre * (nx @ phi_pre) + b_pre + self.enc_pre_off[layer_idx])
        u = torch.einsum("btn,btnc->btc", hpre, xf).to(stream.dtype)

        # EncoderBlock(u)
        bp = "encoder/layers/block"
        hada_keys = ["w1a", "w1b", "w2a", "w2b", "w3a", "w3b", "d1", "d2", "b2", "d3", "d4", "cond_v", "cond_u"]
        x = u + 0.5 * hadamard_mlp_torch(
            zc_rms_norm(u, self._w(f"{bp}/pre_hada_norm_0/scale", quant, layer_idx=layer_idx)),
            self._layer_dict(f"{bp}/hadamard_mlp_0", layer_idx, hada_keys, quant),
            self.hada_p1,
            self.hada_p2,
            self.cfg.dim,
        )

        skip = x
        h = zc_rms_norm(x, self._w(f"{bp}/ZCRMSNorm_0/scale", quant, layer_idx=layer_idx))
        h = self._self_attn(h, f"{bp}/self_attn", layer_idx, mask, cos, sin, quant, qkv_conv_taps=0)
        h = zc_rms_norm(h, self._w(f"{bp}/post_attn_norm/scale", quant, layer_idx=layer_idx))
        x = skip + torch.sigmoid(self._w(f"{bp}/attn_gate", quant, layer_idx=layer_idx)) * h

        h = zc_rms_norm(x, self._w(f"{bp}/conv_norm/scale", quant, layer_idx=layer_idx))
        h = fake_quant_act(h, quant) @ self._w(f"{bp}/pw1/kernel", quant, layer_idx=layer_idx)
        h = F.glu(h, dim=-1) * valid
        dw = self._w(f"{bp}/dw", quant, layer_idx=layer_idx).permute(2, 1, 0).contiguous()  # (C, 1, K)
        h = F.conv1d(h.transpose(1, 2), dw, padding=self.cfg.conv_kernel // 2, groups=self.cfg.dim).transpose(1, 2)
        h = F.silu(zc_rms_norm(h, self._w(f"{bp}/conv_out_norm/scale", quant, layer_idx=layer_idx)))
        x = x + fake_quant_act(h, quant) @ self._w(f"{bp}/pw2/kernel", quant, layer_idx=layer_idx)

        x = x + 0.5 * hadamard_mlp_torch(
            zc_rms_norm(x, self._w(f"{bp}/pre_hada_norm/scale", quant, layer_idx=layer_idx)),
            self._layer_dict(f"{bp}/hadamard_mlp", layer_idx, hada_keys, quant),
            self.hada_p1,
            self.hada_p2,
            self.cfg.dim,
        )
        y = x - u

        a_post = self._w("encoder/mhc_a_post", quant, layer_idx=layer_idx)
        phi_post = self._w("encoder/mhc_phi_post", quant, layer_idx=layer_idx).float()
        b_post = self._w("encoder/mhc_b_post", quant, layer_idx=layer_idx)
        hpost = 2.0 * torch.sigmoid(a_post * (nx @ phi_post) + b_post + self.enc_post_off[layer_idx])

        a_res = self._w("encoder/mhc_a_res", quant, layer_idx=layer_idx)
        phi_res = self._w("encoder/mhc_phi_res", quant, layer_idx=layer_idx).float()
        b_res = self._w("encoder/mhc_b_res", quant, layer_idx=layer_idx)
        hres = sinkhorn(a_res * (nx @ phi_res).reshape(B, T, n, n) + b_res)

        out = torch.einsum("btij,btjc->btic", hres, xf) + hpost.unsqueeze(-1) * y.float().unsqueeze(2)
        return out.to(stream.dtype)

    # --- Decoder Block + LaneStep ---
    def _decoder_lane_step(
        self,
        stream: torch.Tensor,
        layer_idx: int,
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ek: torch.Tensor,
        ev: torch.Tensor,
        mem: torch.Tensor,
        mem_mask: torch.Tensor,
        quant: bool,
    ) -> torch.Tensor:
        B, T, n, C = stream.shape
        xf = stream.float()
        nx = fake_quant_act(rms_unit(stream.reshape(B, T, n * C)), quant)

        a_pre = self._w("stack/mhc_a_pre", quant, layer_idx=layer_idx)
        phi_pre = self._w("stack/mhc_phi_pre", quant, layer_idx=layer_idx).float()
        b_pre = self._w("stack/mhc_b_pre", quant, layer_idx=layer_idx)
        hpre = torch.sigmoid(a_pre * (nx @ phi_pre) + b_pre + self.dec_pre_off[layer_idx])
        u = torch.einsum("btn,btnc->btc", hpre, xf).to(stream.dtype)

        # DecoderBlock(u)
        x = u
        site_flags = self.dec_site_flags[layer_idx]  # (S,)
        alpha = torch.sigmoid(torch.einsum("btd,sbtd->sbt", rms_unit(x), rms_unit(ek)) / math.sqrt(self.cfg.dim))
        x = x + torch.einsum("s,sbt,sbtd->btd", site_flags, alpha, ev.float()).to(x.dtype)

        bp = "stack/layers/block"
        hada_keys = ["w1a", "w1b", "w2a", "w2b", "w3a", "w3b", "d1", "d2", "b2", "d3", "d4", "cond_v", "cond_u"]

        skip = x
        h = zc_rms_norm(x, self._w(f"{bp}/ZCRMSNorm_0/scale", quant, layer_idx=layer_idx))
        h = self._self_attn(h, f"{bp}/self_attn", layer_idx, mask, cos, sin, quant, qkv_conv_taps=self.cfg.taps)
        h = zc_rms_norm(h, self._w(f"{bp}/post_attn_norm/scale", quant, layer_idx=layer_idx))
        x = skip + torch.sigmoid(self._w(f"{bp}/attn_gate", quant, layer_idx=layer_idx)) * h

        skip = x
        h = zc_rms_norm(x, self._w(f"{bp}/cross_norm/scale", quant, layer_idx=layer_idx))
        h = self._cross_attn(h, mem, mem_mask, f"{bp}/cross_attn", layer_idx, quant)
        h = zc_rms_norm(h, self._w(f"{bp}/post_cross_norm/scale", quant, layer_idx=layer_idx))
        x = skip + torch.sigmoid(self._w(f"{bp}/cross_gate", quant, layer_idx=layer_idx)) * h

        skip = x
        h = zc_rms_norm(x, self._w(f"{bp}/pre_hada_norm/scale", quant, layer_idx=layer_idx))
        x = skip + hadamard_mlp_torch(
            h,
            self._layer_dict(f"{bp}/hadamard_mlp", layer_idx, hada_keys, quant),
            self.hada_p1,
            self.hada_p2,
            self.cfg.dim,
        )
        y = x - u

        a_post = self._w("stack/mhc_a_post", quant, layer_idx=layer_idx)
        phi_post = self._w("stack/mhc_phi_post", quant, layer_idx=layer_idx).float()
        b_post = self._w("stack/mhc_b_post", quant, layer_idx=layer_idx)
        hpost = 2.0 * torch.sigmoid(a_post * (nx @ phi_post) + b_post + self.dec_post_off[layer_idx])

        a_res = self._w("stack/mhc_a_res", quant, layer_idx=layer_idx)
        phi_res = self._w("stack/mhc_phi_res", quant, layer_idx=layer_idx).float()
        b_res = self._w("stack/mhc_b_res", quant, layer_idx=layer_idx)
        hres = sinkhorn(a_res * (nx @ phi_res).reshape(B, T, n, n) + b_res)

        out = torch.einsum("btij,btjc->btic", hres, xf) + hpost.unsqueeze(-1) * y.float().unsqueeze(2)
        return out.to(stream.dtype)

    @staticmethod
    def _apply_spec_augment(x: torch.Tensor, feat_len: torch.Tensor) -> torch.Tensor:
        """GPU-native SpecAugment on normalized (B, T, 80) log-mel features (2 freq + 2 time masks)."""
        B, T, F_bins = x.shape
        out = x.clone()
        lens = feat_len.detach().cpu().tolist()
        for b in range(B):
            # 2 frequency masks (width 0..10 out of 80 mel bins)
            for _ in range(2):
                fw = int(torch.randint(0, 11, (1,)).item())
                if fw > 0:
                    f0 = int(torch.randint(0, F_bins - fw + 1, (1,)).item())
                    out[b, :, f0 : f0 + fw] = 0.0
            # 2 time masks (width up to min(40, 12% of clip length))
            Lb = int(lens[b])
            max_tw = min(40, max(1, int(0.12 * Lb)))
            if Lb > max_tw + 1:
                for _ in range(2):
                    tw = int(torch.randint(0, max_tw + 1, (1,)).item())
                    if tw > 0:
                        t0 = int(torch.randint(0, Lb - tw + 1, (1,)).item())
                        out[b, t0 : t0 + tw, :] = 0.0
        return out

    # --- Public encode / decode / logits / forward ---
    def encode(self, wav: torch.Tensor, lengths: torch.Tensor, quant: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        x, feat_len = features_torch(c, wav, lengths, self.window, self.mel_mat)
        if self.training and self.spec_augment:
            x = self._apply_spec_augment(x, feat_len)
        x, frames = self._stem(x, feat_len, quant)
        if x.shape[1] % 2:
            x = F.pad(x, (0, 0, 0, 1))
        B, T_enc, _ = x.shape
        seen = torch.arange(T_enc, device=x.device)[None, :] < frames[:, None]
        mask = seen[:, None, None, :].expand(B, 1, T_enc, T_enc)
        valid = seen.unsqueeze(-1).to(x.dtype)
        cos, sin = precompute_rope_freqs_torch(c.qk_dim, T_enc, c.rope, x.device)

        stream = x.unsqueeze(2).expand(B, T_enc, c.enc_lanes, c.dim).contiguous()
        # Use activation checkpointing when explicitly requested OR on long sequences to prevent 4GB VRAM OOM
        do_ckpt = self.training and (self.use_checkpoint or (T_enc * B > 1000))
        for layer_idx in range(c.enc_layers):
            if do_ckpt:
                stream = grad_checkpoint(
                    lambda s, li=layer_idx: self._encoder_lane_step(s, li, mask, valid, cos, sin, quant),
                    stream,
                    use_reentrant=False,
                )
            else:
                stream = self._encoder_lane_step(stream, layer_idx, mask, valid, cos, sin, quant)
        enc = zc_rms_norm(stream.mean(dim=2), self._w("encoder/final_norm/scale", quant))
        return enc, frames

    def decode(
        self,
        tokens: torch.Tensor,
        enc: torch.Tensor,
        frames: torch.Tensor,
        quant: bool = True,
        emb_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.cfg
        B, T_dec = tokens.shape
        T_enc = enc.shape[1]

        pe = torch.sigmoid(self._w("pe_gate", quant)) * sinusoids_torch(c.dim, T_enc, enc.device)
        mem = fake_quant_act(enc + pe, quant)
        mem_mask = torch.arange(T_enc, device=enc.device)[None, :] < frames[:, None]

        causal = torch.tril(torch.ones((T_dec, T_dec), device=tokens.device, dtype=torch.bool))[None, None, :, :]
        cos, sin = precompute_rope_freqs_torch(c.qk_dim, T_dec, c.rope, tokens.device)

        if emb_table is None:
            emb_table = self._embedding_table(quant)
        x = F.embedding(tokens, emb_table) * math.sqrt(c.dim)

        # Engrams (row-independent CQ4-STE: only quantize fetched rows in full_finetune -> 100x faster!)
        orders, heads, sub_dim = engram_geometry(c.cactus())
        indices = engram_indices_torch(tokens, orders, heads, c.slots)  # (B, T_dec, num_tables)
        num_tables = len(orders) * heads
        ngram_ok = torch.stack(
            [mask_diag_causal(T_dec, o - 1, tokens.device) for o in orders for _ in range(heads)],
            dim=-1,
        ).to(x.dtype)  # (1, T_dec, num_tables)
        tap_ok = [mask_diag_causal(T_dec, j * max(orders), tokens.device).unsqueeze(-1).to(x.dtype) for j in range(ENGRAM_CONV_TAPS)]

        ek_list, ev_list = [], []
        table_idx = torch.arange(num_tables, device=tokens.device)[None, None, :]
        for si in range(len(c.sites)):
            ep = f"engrams_{si}"
            if self.full_finetune:
                raw_tables = self.full_params[self._full_key_map[f"{ep}/embedding"]]
                fetched = raw_tables[table_idx, indices]
                if quant:
                    fetched = cq_ste_torch(fetched, self.cq_cb, self.cq_H, reduce_second_last=False, group_size=CQ_GROUP_SIZE)
            else:
                tables = self._w(f"{ep}/embedding", quant)
                fetched = tables[table_idx, indices]
            fetched = fetched * ngram_ok.unsqueeze(-1)
            e = fake_quant_act(fetched.reshape(B, T_dec, num_tables * sub_dim), quant)
            k = e @ self._w(f"{ep}/key_proj/kernel", quant)
            v_raw = e @ self._w(f"{ep}/value_proj/kernel", quant)
            taps = self._w(f"{ep}/taps", quant)
            v = taps[0] * v_raw * tap_ok[0]
            for j in range(1, ENGRAM_CONV_TAPS):
                v = v + taps[j] * shift_right(v_raw, j * max(orders)) * tap_ok[j]
            ek_list.append(k)
            ev_list.append(v)
        ek = torch.stack(ek_list, dim=0)
        ev = torch.stack(ev_list, dim=0)

        stream = x.unsqueeze(2).expand(B, T_dec, c.lanes, c.dim).contiguous()
        do_ckpt = self.training and (self.use_checkpoint or (T_dec * B > 640))
        for layer_idx in range(c.dec_layers):
            if do_ckpt:
                stream = grad_checkpoint(
                    lambda s, li=layer_idx: self._decoder_lane_step(
                        s, li, causal, cos, sin, ek, ev, mem, mem_mask, quant
                    ),
                    stream,
                    use_reentrant=False,
                )
            else:
                stream = self._decoder_lane_step(stream, layer_idx, causal, cos, sin, ek, ev, mem, mem_mask, quant)
        return zc_rms_norm(stream.mean(dim=2), self._w("stack/final_norm/scale", quant))

    def logits(
        self,
        tokens: torch.Tensor,
        enc: torch.Tensor,
        frames: torch.Tensor,
        quant: bool = True,
    ) -> torch.Tensor:
        emb_table = self._embedding_table(quant)
        x = self.decode(tokens, enc, frames, quant=quant, emb_table=emb_table)
        return fake_quant_act(x, quant).float() @ emb_table.float().t()

    def forward(
        self,
        wav: torch.Tensor,
        lengths: torch.Tensor,
        tokens: torch.Tensor,
        quant: bool = True,
    ) -> torch.Tensor:
        enc, frames = self.encode(wav, lengths, quant=quant)
        return self.logits(tokens, enc, frames, quant=quant)

    def export_full_params(self) -> dict[str, Any]:
        """Return nested Cactus `params` dict (ready for `cactus.model.whistle_finetune.build`)."""
        from cactus.model.checkpoints import unflatten

        flat_out: dict[str, np.ndarray] = {}
        if self.full_finetune:
            for path, key in self._full_key_map.items():
                if path == "embedding/embedding":
                    continue
                flat_out[path] = self.full_params[key].detach().cpu().float().numpy()
            emb = self._embedding_table(quant=False).detach().cpu().float().numpy()
            flat_out["embedding/embedding"] = emb
        else:
            for path in self._buf_names:
                if path == "embedding/embedding":
                    continue
                flat_out[path] = self._w(path, quant=False).detach().cpu().float().numpy()
            flat_out["embedding/embedding"] = self._embedding_table(quant=False).detach().cpu().float().numpy()
        return unflatten(flat_out)

    def export_adapter_dict(
        self,
        base_path: str,
        seed: int,
        pieces: list[str],
        languages: list[str],
    ) -> dict[str, Any]:
        """Return exact dict schema expected by `cactus.model.checkpoints.write_adapter`."""
        lora_dict = {}
        for path in self.lora_paths:
            key = self._lora_key_map[path]
            lora_dict[path] = {
                "A": self.lora_A[key].detach().cpu().float().numpy(),
                "B": self.lora_B[key].detach().cpu().float().numpy(),
            }
        return {
            "lora": lora_dict,
            "rows": self.vocab_rows.detach().cpu().float().numpy(),
            "scale": float(self.scale),
            "base": base_path,
            "rank": int(self.lora_rank),
            "seed": int(seed),
            "pieces": list(pieces),
            "languages": list(languages),
        }
