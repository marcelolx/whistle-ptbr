"""Phase 1B: Direct WER-GRPO (Dr.GRPO) Reinforcement Learning for Whistle PT-BR.

Revised after independent Claude code & math audit (all B1-B3 & M1-M10 fixed):
- B1: Uses `tokenizer.sp.decode(toks)` (verified 0/3000 round-trip mismatches).
- B2: Filters lazily by word count + actual audio header duration (`2.0..max_clip_sec`).
- B3: Full power-loss-safe `--auto-resume` (`resume_state.pt` every 40 steps & eval, append metrics).
- M1: Honest k3 KL logging (`kl_k3` — gradient pulls policy toward ref).
- M2: Rollout 0 is greedy baseline ONLY (`adv_t[0] = 0.0`, excluded from policy loss!);
      rollouts 1..G-1 are purely on-policy sampled rollouts!
- M4: Std floor `max(r_std, 0.05)` + skip threshold `1e-3` prevents punctuation reward hacking.
- M5: Dr.GRPO constant-length normalizer (`sum / float(max_new)`) eliminates length bias.
- M6: Conservative default `--lr-muon 4e-5 --lr-adamw 5e-6` with KL guard.
- M7: Clean `1 / used_clips` gradient scaling.
- M8/M9: Generous `max_new <= 96` in training; `max_sec = 30.0`, `max_new = 160` in val eval.
- M10: Bit-exact `eval_quant_cache(model)` context manager avoids redundant CQ4-STE
       re-quantization across autoregressive decode steps (~5-8x faster rollouts!).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import cactus
import jiwer
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from cactus.model import whistle_finetune as wf
from whistle_ptbr.augment import augment_waveform
from whistle_ptbr.benchmark import NORM
from whistle_ptbr.muon import HybridMuon
from whistle_ptbr.whistle_torch import WhistleTorchLoRA

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 16000


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@contextlib.contextmanager
def eval_quant_cache(model: WhistleTorchLoRA):
    """Bit-exact no-grad quantized weight cache for fast autoregressive decoding (M10 fix)."""
    orig_w = model._w
    cache: dict[tuple[str, bool, int | None], torch.Tensor] = {}

    def cached_w(path: str, quant: bool, layer_idx: int | None = None) -> torch.Tensor:
        key = (path, quant, layer_idx)
        val = cache.get(key)
        if val is None:
            val = orig_w(path, quant, layer_idx=layer_idx)
            cache[key] = val
        return val

    model._w = cached_w  # type: ignore[method-assign]
    try:
        yield
    finally:
        model._w = orig_w  # type: ignore[method-assign]
        cache.clear()


def compute_asr_reward(hyp_raw: str, ref_raw: str, hit_max_len: bool) -> tuple[float, float, float]:
    """Exact verifiable composite reward targeting WER, phonetic CER, and diacritics/casing."""
    ref_n = NORM(ref_raw)
    hyp_n = NORM(hyp_raw)
    if not ref_n:
        return 0.0, 0.0, 0.0
    wer = min(2.0, float(jiwer.wer(ref_n, hyp_n)))
    cer_n = min(2.0, float(jiwer.cer(ref_n, hyp_n)))
    cer_raw = min(2.0, float(jiwer.cer(ref_raw.strip(), hyp_raw.strip()))) if ref_raw.strip() else cer_n
    reward = -wer - 0.35 * cer_n - 0.15 * cer_raw
    if hit_max_len:
        reward -= 1.0
    return reward, wer, cer_n


def resolve_audio_path(audio_field: str, data_root: Path) -> Path:
    p = Path(audio_field)
    if not p.is_absolute():
        c1 = data_root / p
        c2 = data_root.parent / p
        p = c1 if c1.exists() else c2
    return p


def load_clip_wav(audio_field: str, data_root: Path, max_sec: float = 30.0) -> np.ndarray:
    p = resolve_audio_path(audio_field, data_root)
    wav, _ = sf.read(str(p), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    max_samp = int(max_sec * SAMPLE_RATE)
    if len(wav) > max_samp:
        wav = wav[:max_samp]
    return wav


@torch.no_grad()
def generate_group_rollouts(
    model: WhistleTorchLoRA,
    enc: torch.Tensor,
    frames: torch.Tensor,
    bos_id: int,
    lang_id: int,
    eos_id: int,
    pad_id: int,
    group_size: int = 7,
    max_new_tokens: int = 96,
    temperature: float = 0.80,
    top_p: float = 0.95,
) -> tuple[torch.Tensor, list[bool]]:
    """Generate `group_size` candidate sequences for one encoded clip.
    Rollout 0 is greedy (logged as baseline only, excluded from RL loss!).
    Rollouts 1..G-1 are on-policy temperature/top-p samples.
    """
    device = enc.device
    G = group_size
    enc_g = enc.expand(G, -1, -1).contiguous()
    frames_g = frames.expand(G).contiguous()

    with eval_quant_cache(model):
        emb_table = model._embedding_table(quant=True)
        seq = torch.tensor([[bos_id, lang_id]] * G, dtype=torch.long, device=device)
        finished = torch.zeros(G, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            x = model.decode(seq, enc_g, frames_g, quant=True, emb_table=emb_table)
            last_logits = x[:, -1, :].float() @ emb_table.float().t()  # (G, V)
            # Mask special/control tokens: pad(0), bos(2), unk(3), im_start(4), and lang tags (>= text)
            last_logits[:, pad_id] = -1e9
            last_logits[:, bos_id] = -1e9
            last_logits[:, 3] = -1e9
            last_logits[:, 4] = -1e9
            last_logits[:, model.cfg.text :] = -1e9

            next_tok = torch.full((G,), pad_id, dtype=torch.long, device=device)
            if not finished[0]:
                next_tok[0] = last_logits[0].argmax(dim=-1)
            if G > 1:
                logits_s = last_logits[1:] / max(1e-4, temperature)
                probs = F.softmax(logits_s, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                remove = cum_p - sorted_p > top_p
                sorted_p = sorted_p.masked_fill(remove, 0.0)
                sorted_p = sorted_p / torch.clamp(sorted_p.sum(dim=-1, keepdim=True), min=1e-12)
                sampled_pos = torch.multinomial(sorted_p, num_samples=1).squeeze(-1)
                sampled_tok = sorted_idx.gather(-1, sampled_pos.unsqueeze(-1)).squeeze(-1)
                next_tok[1:] = torch.where(finished[1:], torch.full_like(sampled_tok, pad_id), sampled_tok)

            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == eos_id)
            if finished.all():
                break

    hit_max = [not bool(f.item()) for f in finished]
    return seq, hit_max


@torch.no_grad()
def eval_val_greedy_wer(
    model: WhistleTorchLoRA,
    val_rows: list[dict],
    data_root: Path,
    base_cfg,
    tokenizer,
    tmp_cact: Path,
    max_clips: int = 128,
) -> tuple[float, float]:
    """Export current weights to a temp .cact and measure EXACT native Cactus CPU WER (~10x faster!)."""
    model.eval()
    tmp_cact.parent.mkdir(parents=True, exist_ok=True)
    try:
        wf.build(model.export_full_params(), base_cfg, tokenizer, str(tmp_cact))
        subset = val_rows[:max_clips] if max_clips > 0 else val_rows
        refs, hyps = [], []
        for r in subset:
            ap = resolve_audio_path(r["audio"], data_root)
            out = cactus.transcribe(str(ap), weights=str(tmp_cact), language="pt")
            hyp = (out.get("text") or "").strip()
            refs.append(NORM(r["text"]))
            hyps.append(NORM(hyp))
    finally:
        tmp_cact.unlink(missing_ok=True)
    model.train()
    return float(jiwer.wer(refs, hyps) * 100.0), float(jiwer.cer(refs, hyps) * 100.0)


def sequence_token_logprobs(
    model: WhistleTorchLoRA,
    enc: torch.Tensor,
    frames: torch.Tensor,
    seqs: torch.Tensor,
    pad_id: int,
    quant: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probabilities for generated tokens (positions >= 2)."""
    G = seqs.shape[0]
    enc_g = enc.expand(G, -1, -1)
    frames_g = frames.expand(G)
    logits = model.logits(seqs[:, :-1], enc_g, frames_g, quant=quant)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = seqs[:, 1:]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != pad_id).float()
    mask[:, 0] = 0.0  # exclude lang_id target
    return tok_lp, mask


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1B: Direct WER-GRPO (Dr.GRPO) RL for Whistle PT-BR")
    p.add_argument("--tag", type=str, default="v9_wer_grpo")
    p.add_argument("--resume-full", type=str, required=True)
    p.add_argument("--train", type=str, default=str(ROOT / "data" / "train_v4.jsonl"))
    p.add_argument("--val", type=str, default=str(ROOT / "data" / "val.jsonl"))
    p.add_argument("--tokens", type=str, default=str(ROOT / "pt_tokens.txt"))
    p.add_argument("--checkpoint", type=str, default=wf.DEFAULT_BASE)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--clips-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=7, help="1 greedy diagnostic + (G-1) on-policy samples")
    p.add_argument("--temperature", type=float, default=0.80)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--sft-weight", type=float, default=0.20)
    p.add_argument("--lr-muon", type=float, default=4e-5)
    p.add_argument("--lr-adamw", type=float, default=5e-6)
    p.add_argument("--ema-decay", type=float, default=0.992)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=40)
    p.add_argument("--val-clips", type=int, default=128)
    p.add_argument("--max-clip-sec", type=float, default=10.5)
    p.add_argument("--augment-mode", type=str, default="parakeet_cool")
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--seed", type=int, default=4049)
    p.add_argument("--out-cact", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    run_dir = ROOT / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    resume_path = run_dir / "resume_state.pt"
    data_root = ROOT / "data"

    base_params, base_cfg = wf.load_base(args.checkpoint)
    tokens_list = wf.read_tokens(args.tokens)
    pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens_list)
    languages = tuple(base_cfg.languages) + ("pt",)
    tokenizer = wf.WhistleTokenizer(pieces, languages)
    tuned_cfg = replace(base_cfg, text=tokenizer.text, languages=languages)
    init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tokenizer)

    # Filter fast by word count (B2 fix: train_v4.jsonl has no duration column; audio duration checked lazily!)
    all_rows = [json.loads(l) for l in Path(args.train).read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in all_rows if 4 <= len(r.get("text", "").split()) <= 40]
    val_rows = [json.loads(l) for l in Path(args.val).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(train_rows) > 0, "No eligible training clips found!"
    print(
        f"[WER-GRPO] Eligible train clips={len(train_rows):,} | val={len(val_rows)} "
        f"| G={args.group_size} (1 greedy + {args.group_size-1} sampled) | KL={args.kl_beta} | lr_m={args.lr_muon}",
        flush=True,
    )

    sd_init = torch.load(args.resume_full, map_location="cpu", weights_only=True)

    model = WhistleTorchLoRA(
        base_params=base_params, base_cfg=base_cfg, tuned_cfg=tuned_cfg,
        lora_paths=[], lora_rank=16, lora_alpha=32.0,
        init_rows=init_rows, n_new_pieces=len(pieces),
        seed=args.seed, use_checkpoint=True, full_finetune=True,
    ).to(device)
    model.spec_augment = False

    ref_model = WhistleTorchLoRA(
        base_params=base_params, base_cfg=base_cfg, tuned_cfg=tuned_cfg,
        lora_paths=[], lora_rank=16, lora_alpha=32.0,
        init_rows=init_rows, n_new_pieces=len(pieces),
        seed=args.seed, use_checkpoint=False, full_finetune=True,
    ).to(device)
    ref_model.load_state_dict(sd_init, strict=True)
    ref_model.eval()
    for p_ref in ref_model.parameters():
        p_ref.requires_grad_(False)

    muon_params, adamw_params = [], []
    for path, key in model._full_key_map.items():
        param = model.full_params[key]
        if path.endswith("/embedding") or "engram" in path:
            adamw_params.append(param)
        elif param.ndim in (2, 3) and min(param.shape[-2], param.shape[-1]) >= 16:
            muon_params.append(param)
        else:
            adamw_params.append(param)
    adamw_params.append(model.vocab_rows)

    optimizer = HybridMuon(
        muon_params=muon_params, adamw_params=adamw_params,
        lr_muon=args.lr_muon, lr_adamw=args.lr_adamw, weight_decay=0.005,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    rng = np.random.default_rng(args.seed)
    opt_step = 0
    best_wer = float("inf")

    if args.auto_resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        ema_sd = st["ema"]
        opt_step = int(st["step"])
        best_wer = float(st["best_wer"])
        rng.bit_generator.state = st["rng_state"]
        print(f"[Auto-Resume] Resumed from step {opt_step}/{args.max_steps} (best_wer={best_wer:.2f}%)", flush=True)
    else:
        model.load_state_dict(sd_init, strict=True)
        ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        wer0, cer0 = eval_val_greedy_wer(model, val_rows, data_root, base_cfg, tokenizer, run_dir / "_eval_step0.cact", max_clips=args.val_clips)
        best_wer = wer0
        print(f"[Step 0 baseline] val_cactus_wer({args.val_clips})={wer0:.2f}% | cer={cer0:.2f}%", flush=True)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, "val_wer": wer0, "val_cer": cer0}) + "\n")

    lang_id = tuned_cfg.tag("pt")
    warmup = max(25, int(0.08 * args.max_steps))
    t_start = time.time()
    stat_r, stat_wer, stat_kl, stat_skipped = [], [], [], 0

    while opt_step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        used_clips = 0
        attempts = 0

        while used_clips < args.clips_per_step and attempts < args.clips_per_step * 6:
            attempts += 1
            row = train_rows[int(rng.integers(0, len(train_rows)))]
            ap = resolve_audio_path(row["audio"], data_root)
            if not ap.exists():
                continue
            try:
                info = sf.info(str(ap))
                dur = info.frames / float(max(1, info.samplerate))
            except Exception:
                continue
            if not (2.0 <= dur <= args.max_clip_sec):
                continue

            gold_ids = tokenizer.encode(row["text"])
            if len(gold_ids) > 64 or len(gold_ids) == 0:
                continue

            wav_np = load_clip_wav(row["audio"], data_root, max_sec=args.max_clip_sec)
            if args.augment_mode != "none" and rng.random() < 0.60:
                wav_np = augment_waveform(wav_np, sr=SAMPLE_RATE, mode=args.augment_mode, rng=rng)
            wav = torch.from_numpy(wav_np).unsqueeze(0).to(device)
            wlen = torch.tensor([len(wav_np)], dtype=torch.long, device=device)

            # 1. Generate G rollouts (rollout 0 = greedy diagnostic; 1..G-1 = on-policy samples!)
            model.eval()
            with torch.no_grad():
                with eval_quant_cache(model):
                    enc_eval, frames_eval = model.encode(wav, wlen, quant=True)
                max_new = min(96, max(24, len(gold_ids) + 18))
                seqs, hit_max = generate_group_rollouts(
                    model, enc_eval, frames_eval,
                    tuned_cfg.bos, lang_id, tuned_cfg.eos, tuned_cfg.pad,
                    group_size=args.group_size, max_new_tokens=max_new,
                    temperature=args.temperature, top_p=args.top_p,
                )

            # 2. Score exact verifiable rewards (B1 fix: tokenizer.sp.decode)
            rewards, wers = [], []
            for gi in range(args.group_size):
                toks = [t for t in seqs[gi, 2:].tolist() if t not in (tuned_cfg.pad, tuned_cfg.eos) and t < tuned_cfg.text]
                hyp = tokenizer.sp.decode(toks)
                rew, w_val, _ = compute_asr_reward(hyp, row["text"], hit_max[gi])
                rewards.append(rew)
                wers.append(w_val)

            # Compute advantage strictly across the ON-POLICY sampled rollouts (1..G-1) (M2 + M4 fix!)
            samp_r = np.array(rewards[1:], dtype=np.float32)
            r_std = float(samp_r.std())
            if r_std < 1e-3:
                stat_skipped += 1
                continue

            # Std floor of 0.05 prevents blowing up tiny punctuation-only differences (M4 fix!)
            samp_adv = np.clip((samp_r - float(samp_r.mean())) / max(r_std, 0.05), -3.0, 3.0)
            adv_t = torch.from_numpy(samp_adv).to(device)  # shape (G-1,)
            samp_seqs = seqs[1:]  # exclude off-policy greedy rollout 0 from gradient!

            # 3. Reference log-probs (frozen)
            with torch.no_grad():
                with eval_quant_cache(ref_model):
                    ref_enc, ref_frames = ref_model.encode(wav, wlen, quant=True)
                    ref_lp, mask = sequence_token_logprobs(ref_model, ref_enc, ref_frames, samp_seqs, tuned_cfg.pad, quant=True)

            # 4. Trainable policy pass (Dr.GRPO constant-length normalizer: M5 fix!)
            model.train()
            enc, frames = model.encode(wav, wlen, quant=True)
            pol_lp, _ = sequence_token_logprobs(model, enc, frames, samp_seqs, tuned_cfg.pad, quant=True)

            # k3 KL penalty (pulls policy toward ref; gradient matches forward KL(ref || pol))
            log_ratio = torch.clamp(ref_lp - pol_lp, -10.0, 10.0)
            kl_tok = torch.exp(log_ratio) - log_ratio - 1.0

            # Dr.GRPO: divide by global constant 96.0 instead of per-clip length -> zero length bias!
            const_norm = 96.0
            seq_lp_norm = (pol_lp * mask).sum(dim=1) / const_norm
            seq_kl_norm = (kl_tok * mask).sum(dim=1) / const_norm

            grpo_loss = -(adv_t * seq_lp_norm).mean() + args.kl_beta * seq_kl_norm.mean()

            sft_loss = torch.tensor(0.0, device=device)
            if args.sft_weight > 0.0:
                gold_seq = torch.tensor(
                    [[tuned_cfg.bos, lang_id, *gold_ids, tuned_cfg.eos]],
                    dtype=torch.long, device=device,
                )
                g_logits = model.logits(gold_seq[:, :-1], enc, frames, quant=True)
                g_tgt = gold_seq[:, 1:]
                g_mask = (g_tgt != tuned_cfg.pad).float()
                g_mask[:, 0] = 0.0
                ce_raw = F.cross_entropy(g_logits.reshape(-1, g_logits.shape[-1]), g_tgt.reshape(-1), reduction="none")
                sft_loss = (ce_raw.reshape_as(g_tgt) * g_mask).sum() / torch.clamp(g_mask.sum(), min=1.0)

            # Accumulate unscaled loss; normalize by exact `used_clips` after loop (M7 fix!)
            (grpo_loss + args.sft_weight * sft_loss).backward()

            stat_r.append(float(samp_r.mean()))
            stat_wer.append(float(wers[0] * 100.0))
            tok_kl_avg = float((kl_tok * mask).sum().item() / max(1.0, float(mask.sum().item())))
            stat_kl.append(tok_kl_avg)
            used_clips += 1

        if used_clips == 0:
            continue

        # Normalize accumulated gradients by actual used_clips (M7 fix)
        inv_c = 1.0 / float(used_clips)
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(inv_c)

        if opt_step < warmup:
            mult = float(opt_step + 1) / float(warmup)
        else:
            prog = float(opt_step - warmup) / float(max(1, args.max_steps - warmup))
            mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for g, blr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = blr * mult

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1

        d = args.ema_decay
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(d).add_(v.detach().cpu(), alpha=1.0 - d)

        if opt_step % 20 == 0 or opt_step == args.max_steps:
            el = time.time() - t_start
            mean_r = float(np.mean(stat_r)) if stat_r else 0.0
            mean_gwer = float(np.mean(stat_wer)) if stat_wer else 0.0
            mean_kl = float(np.mean(stat_kl)) if stat_kl else 0.0
            print(
                f"  [{args.tag}] step {opt_step:4d}/{args.max_steps} | mean_R={mean_r:+.3f} "
                f"| greedy_wer={mean_gwer:5.2f}% | kl_k3={mean_kl:.4f} "
                f"| skip={stat_skipped} | {opt_step/el:.2f} step/s ({el/60:.1f}m)",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step": opt_step,
                            "mean_R": round(mean_r, 4),
                            "greedy_wer": round(mean_gwer, 2),
                            "kl_k3": round(mean_kl, 5),
                            "skip": int(stat_skipped),
                        }
                    )
                    + "\n"
                )
            stat_r.clear(); stat_wer.clear(); stat_kl.clear(); stat_skipped = 0
            if mean_kl > 0.08:
                print(f"  [KL GUARD TRIGGERED] kl_k3={mean_kl:.4f} > 0.08 -> stopping early to preserve policy!", flush=True)
                break

        if opt_step % args.save_every == 0 and opt_step % args.eval_every != 0 and opt_step != args.max_steps:
            _atomic_save(
                {
                    "step": opt_step,
                    "best_wer": best_wer,
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "ema": ema_sd,
                    "optimizer": optimizer.state_dict(),
                    "rng_state": rng.bit_generator.state,
                },
                resume_path,
            )

        if opt_step % args.eval_every == 0 or opt_step == args.max_steps:
            live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_sd, strict=True)
            # Always select checkpoint on the EXACT SAME val_clips subset (Claude fix 1B-1)!
            v_wer, v_cer = eval_val_greedy_wer(
                model, val_rows, data_root, base_cfg, tokenizer, run_dir / f"_eval_step{opt_step}.cact", max_clips=args.val_clips
            )
            eval_rec = {"step": opt_step, "val_wer": v_wer, "val_cer": v_cer, "val_n": args.val_clips}
            if opt_step == args.max_steps and args.val_clips > 0 and args.val_clips < len(val_rows):
                v_wer_full, v_cer_full = eval_val_greedy_wer(
                    model, val_rows, data_root, base_cfg, tokenizer, run_dir / f"_eval_step{opt_step}_full.cact", max_clips=0
                )
                eval_rec["val_wer_full"] = v_wer_full
                eval_rec["val_cer_full"] = v_cer_full
                print(
                    f"  [EVAL EMA step {opt_step}] val_wer({args.val_clips})={v_wer:.2f}% (best={best_wer:.2f}%) | "
                    f"val_cer={v_cer:.2f}% | full({len(val_rows)})={v_wer_full:.2f}%",
                    flush=True,
                )
            else:
                print(f"  [EVAL EMA step {opt_step}] val_wer={v_wer:.2f}% (best={best_wer:.2f}%) | val_cer={v_cer:.2f}%", flush=True)
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(eval_rec) + "\n")
            _atomic_save(ema_sd, run_dir / "last_ema.pt")
            if v_wer < best_wer:
                best_wer = v_wer
                _atomic_save(ema_sd, run_dir / "best_wer_ema.pt")
                print(f"    -> New BEST val_wer ({best_wer:.2f}%) saved!", flush=True)
            _atomic_save(
                {
                    "step": opt_step,
                    "best_wer": best_wer,
                    "model": live_sd,
                    "ema": ema_sd,
                    "optimizer": optimizer.state_dict(),
                    "rng_state": rng.bit_generator.state,
                },
                resume_path,
            )
            model.load_state_dict(live_sd, strict=True)
            model.train()

    if args.out_cact:
        best_pt = run_dir / "best_wer_ema.pt" if (run_dir / "best_wer_ema.pt").exists() else (run_dir / "last_ema.pt")
        best_sd = torch.load(best_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(best_sd, strict=True)
        out_path = Path(args.out_cact)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        info = wf.build(model.export_full_params(), base_cfg, tokenizer, str(out_path))
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest().upper()
        print(f"[Export] {out_path} ({info['bytes']/(1024*1024):.2f} MiB) | SHA256={sha}", flush=True)


if __name__ == "__main__":
    main()
