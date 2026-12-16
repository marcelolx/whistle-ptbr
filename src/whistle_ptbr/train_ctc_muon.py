"""Phase 1A: Auxiliary CTC Alignment + Hybrid Muon CQ W4A8 QAT for Whistle PT-BR.

Tests Math Pillar #3 (Differentiable Dynamic Programming / Monotonic CTC Alignment)
directly on Whistle's 8-layer audio encoder with ZERO runtime or `.cact` overhead:
  - Attaches a training-only linear CTC head (`dim -> cfg.text`, blank = pad = 0)
    to `enc` returned by `model.encode(wav, wlen, quant=True)`.
  - Warm-starts `ctc_head` from the model's token embeddings and runs a 200-step
    head-only warmup (`enc.detach()`) before linearly ramping `ctc_weight` from
    `0.0 -> args.ctc_weight` over steps `200..600` so random CTC gradients never
    corrupt the converged `v7` encoder!
  - Discards `ctc_head` completely on `.cact` export -> exact 28.10 MiB binary!
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cactus.model import whistle_finetune as wf
from whistle_ptbr.muon import HybridMuon
from whistle_ptbr.train_cuda import (
    LengthBucketBatchSampler,
    WhistleDataset,
    collate_whistle,
    evaluate_val,
)
from whistle_ptbr.whistle_torch import WhistleTorchLoRA

ROOT = Path(__file__).resolve().parents[2]


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def extract_ctc_targets(
    tokens: torch.Tensor, pad_id: int, eos_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strip [bos, lang_tag] prefix and [eos, pad] suffix -> flat 1D CTC targets + lengths."""
    # tokens: (B, T) where col 0=bos, col 1=lang_tag, cols 2.. = text tokens + eos + pad
    body = tokens[:, 2:]
    valid = (body != pad_id) & (body != eos_id)
    target_lengths = valid.sum(dim=1).to(torch.long)
    targets = body[valid].to(torch.long)
    return targets, target_lengths


def compute_ctc_loss(
    ctc_head: nn.Linear,
    enc: torch.Tensor,
    frames: torch.Tensor,
    tokens: torch.Tensor,
    pad_id: int,
    eos_id: int,
    detach_enc: bool = False,
) -> torch.Tensor:
    h = enc.detach() if detach_enc else enc
    logits = ctc_head(h.float())  # (B, T_enc, vocab_text)
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1).contiguous()  # (T_enc, B, C)
    targets, target_lengths = extract_ctc_targets(tokens, pad_id, eos_id)
    input_lengths = torch.clamp(frames.to(torch.long), max=log_probs.shape[0])
    # Guard against any rare empty target
    if targets.numel() == 0 or (target_lengths <= 0).any():
        return logits.sum() * 0.0
    return F.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=pad_id,
        reduction="mean",
        zero_infinity=True,
    )


@torch.no_grad()
def evaluate_val_ctc(model, ctc_head, val_loader, device, pad_id: int, eos_id: int) -> tuple[float, float]:
    model.eval()
    ctc_head.eval()
    tot_ce, tot_tok = 0.0, 0
    tot_ctc, n_batches = 0.0, 0
    for wav, wlen, tokens, _ in val_loader:
        wav, wlen, tokens = wav.to(device), wlen.to(device), tokens.to(device)
        enc, frames = model.encode(wav, wlen, quant=True)
        logits = model.logits(tokens[:, :-1], enc, frames, quant=True)
        targets = tokens[:, 1:]
        mask = targets != pad_id
        mask[:, :1] = False
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        tot_ce += float((ce.reshape_as(targets) * mask.float()).sum().item())
        tot_tok += int(mask.sum().item())
        ctc_l = compute_ctc_loss(ctc_head, enc, frames, tokens, pad_id, eos_id, detach_enc=True)
        tot_ctc += float(ctc_l.item())
        n_batches += 1
    model.train()
    ctc_head.train()
    return tot_ce / max(1, tot_tok), tot_ctc / max(1, n_batches)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1A: Auxiliary CTC + Hybrid Muon CQ W4A8 QAT")
    p.add_argument("--tag", type=str, default="v8_ctc_muon")
    p.add_argument("--resume-full", type=str, required=True)
    p.add_argument("--init-ctc-head-from", type=str, default="", help="Optional resume_state.pt containing pretrained ctc_head")
    p.add_argument("--train", type=str, default=str(ROOT / "data" / "train_v4.jsonl"))
    p.add_argument("--val", type=str, default=str(ROOT / "data" / "val.jsonl"))
    p.add_argument("--tokens", type=str, default=str(ROOT / "pt_tokens.txt"))
    p.add_argument("--checkpoint", type=str, default=wf.DEFAULT_BASE)
    p.add_argument("--max-steps", type=int, default=3500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=6e-4)
    p.add_argument("--lr-adamw", type=float, default=2e-5)
    p.add_argument("--lr-ctc-head", type=float, default=1.5e-3)
    p.add_argument("--ctc-weight", type=float, default=0.20)
    p.add_argument("--ctc-head-warmup", type=int, default=200, help="Steps to train CTC head with enc.detach()")
    p.add_argument("--ctc-ramp-steps", type=int, default=400, help="Linear ramp steps for encoder CTC weight")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--augment-mode", type=str, default="parakeet_cool")
    p.add_argument("--spec-augment", action="store_true", default=True)
    p.add_argument("--ema-decay", type=float, default=0.9985)
    p.add_argument("--eval-every", type=int, default=700)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=3037)
    p.add_argument("--out-cact", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    run_dir = ROOT / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    resume_path = run_dir / "resume_state.pt"

    base_params, base_cfg = wf.load_base(args.checkpoint)
    tokens_list = wf.read_tokens(args.tokens) if args.tokens and Path(args.tokens).exists() else []
    pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens_list)
    languages = tuple(base_cfg.languages) + ("pt",)
    tokenizer = wf.WhistleTokenizer(pieces, languages)
    tuned_cfg = replace(base_cfg, text=tokenizer.text, languages=languages)
    init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tokenizer)

    train_ds = WhistleDataset(Path(args.train), tokenizer, tuned_cfg, default_lang="pt", augment_mode=args.augment_mode)
    val_ds = WhistleDataset(Path(args.val), tokenizer, tuned_cfg, default_lang="pt", augment_mode="none")
    train_sampler = LengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_sampler = LengthBucketBatchSampler(val_ds.lengths, batch_size=args.batch_size, shuffle=False)
    collate = functools.partial(collate_whistle, pad_id=tuned_cfg.pad)

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=min(2, args.workers), pin_memory=True, collate_fn=collate)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch
    print(
        f"[Phase 1A CTC+Muon] train={len(train_ds):,} clips | total_steps={total_steps:,} "
        f"| ctc_w={args.ctc_weight} (head_warmup={args.ctc_head_warmup}, ramp={args.ctc_ramp_steps})",
        flush=True,
    )

    model = WhistleTorchLoRA(
        base_params=base_params, base_cfg=base_cfg, tuned_cfg=tuned_cfg,
        lora_paths=[], lora_rank=16, lora_alpha=32.0,
        init_rows=init_rows, n_new_pieces=len(pieces),
        seed=args.seed, use_checkpoint=True, full_finetune=True,
    ).to(device)
    model.spec_augment = bool(args.spec_augment)

    # Training-only auxiliary CTC projection head (blank = pad = 0; discarded on .cact export!)
    ctc_head = nn.Linear(tuned_cfg.dim, tuned_cfg.text, bias=True).to(device)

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
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        weight_decay=args.weight_decay,
    )
    # Add dedicated faster AdamW group for the freshly initialized CTC head
    optimizer.add_param_group({
        "params": list(ctc_head.parameters()),
        "is_muon": False,
        "lr": args.lr_ctc_head,
        "betas": (0.9, 0.98),
        "eps": 1e-8,
        "weight_decay": 0.0,
    })
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    warmup = max(120, int(0.05 * total_steps))

    start_step = 0
    best_val_loss = float("inf")
    ema_sd = None

    if args.auto_resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        ctc_head.load_state_dict(st["ctc_head"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        ema_sd = st["ema"]
        start_step = int(st["step"])
        best_val_loss = float(st["best_val_loss"])
        print(f"[Auto-Resume] Resumed from step {start_step}/{total_steps} (best_val_loss={best_val_loss:.4f})", flush=True)
    else:
        sd_init = torch.load(args.resume_full, map_location="cpu", weights_only=True)
        model.load_state_dict(sd_init, strict=True)
        if args.init_ctc_head_from and Path(args.init_ctc_head_from).exists():
            st_ctc = torch.load(args.init_ctc_head_from, map_location="cpu", weights_only=False)
            ctc_head.load_state_dict(st_ctc["ctc_head"], strict=True)
            print(f"[CTC Warm-Start] Loaded pretrained ctc_head from {args.init_ctc_head_from}", flush=True)
        else:
            # Warm-start CTC head gently from the model's own token embeddings (blank row=0 slightly positive bias)
            with torch.no_grad():
                emb = model._embedding_table(quant=False)[: tuned_cfg.text].detach().float()
                ctc_head.weight.copy_(emb * 0.25)
                ctc_head.bias.zero_()
                ctc_head.bias[tuned_cfg.pad] = 4.0  # start with healthy ~50% blank mass for clean CTC convergence
        ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val0, ctc0 = evaluate_val_ctc(model, ctc_head, val_loader, device, tuned_cfg.pad, tuned_cfg.eos)
        best_val_loss = val0
        print(f"[Step 0 baseline] val_loss={val0:.4f} | val_ctc={ctc0:.4f}", flush=True)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, "val_loss": val0, "val_ctc": ctc0}) + "\n")

    opt_step = start_step
    micro = 0
    tr_ce_acc = 0.0
    tr_ctc_acc = 0.0
    t_start = time.time()
    epoch_idx = start_step // max(1, steps_per_epoch)
    skip_batches = (start_step % max(1, steps_per_epoch)) * args.grad_accum
    train_sampler.set_epoch(epoch_idx + args.seed, skip_batches=skip_batches)
    train_iter = iter(train_loader)

    model.train()
    ctc_head.train()
    optimizer.zero_grad(set_to_none=True)

    while opt_step < total_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch_idx += 1
            train_sampler.set_epoch(epoch_idx + args.seed, skip_batches=0)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        wav, wlen, tokens, _ = batch
        wav = wav.to(device, non_blocking=True)
        wlen = wlen.to(device, non_blocking=True)
        tokens = tokens.to(device, non_blocking=True)

        # Single encoder pass shared by BOTH decoder CE and auxiliary CTC!
        enc, frames = model.encode(wav, wlen, quant=True)
        logits = model.logits(tokens[:, :-1], enc, frames, quant=True)
        targets = tokens[:, 1:]
        mask = targets != tuned_cfg.pad
        mask[:, :1] = False
        ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        ce_loss = (ce_loss.reshape_as(targets) * mask.float()).sum() / torch.clamp(mask.float().sum(), min=1.0)

        # CTC head warmup: detach encoder for first `ctc_head_warmup` steps, then linearly ramp weight!
        if opt_step < args.ctc_head_warmup:
            ctc_loss = compute_ctc_loss(ctc_head, enc, frames, tokens, tuned_cfg.pad, tuned_cfg.eos, detach_enc=True)
            eff_ctc_w = 1.0  # only trains ctc_head since enc is detached
        else:
            ramp = min(1.0, float(opt_step - args.ctc_head_warmup + 1) / float(max(1, args.ctc_ramp_steps)))
            eff_ctc_w = args.ctc_weight * ramp
            ctc_loss = compute_ctc_loss(ctc_head, enc, frames, tokens, tuned_cfg.pad, tuned_cfg.eos, detach_enc=False)

        total_loss = (ce_loss + eff_ctc_w * ctc_loss) / args.grad_accum
        total_loss.backward()
        tr_ce_acc += float(ce_loss.item())
        tr_ctc_acc += float(ctc_loss.item())
        micro += 1

        if micro % args.grad_accum == 0:
            if opt_step < warmup:
                mult = float(opt_step + 1) / float(warmup)
            else:
                prog = float(opt_step - warmup) / float(max(1, total_steps - warmup))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * mult

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(ctc_head.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % 5 == 0:
                d = args.ema_decay
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_sd[k].mul_(d).add_(v.detach().cpu(), alpha=1.0 - d)

            if opt_step % 100 == 0 or opt_step == total_steps:
                denom = max(1, (100 if opt_step % 100 == 0 else (opt_step % 100)) * args.grad_accum)
                avg_ce = tr_ce_acc / denom
                avg_ctc = tr_ctc_acc / denom
                tr_ce_acc = 0.0
                tr_ctc_acc = 0.0
                el = time.time() - t_start
                done_here = max(1, opt_step - start_step)
                print(
                    f"  [{args.tag}] step {opt_step:4d}/{total_steps} | ce={avg_ce:.4f} ctc={avg_ctc:.4f} "
                    f"| lr_m={optimizer.param_groups[0]['lr']:.2e} | {done_here/el:.2f} step/s ({el/60:.1f}m)",
                    flush=True,
                )

            if opt_step % args.eval_every == 0 or opt_step == total_steps:
                live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_sd, strict=True)
                v_loss, v_ctc = evaluate_val_ctc(model, ctc_head, val_loader, device, tuned_cfg.pad, tuned_cfg.eos)
                print(f"  [EVAL EMA step {opt_step}] val_loss={v_loss:.4f} (best={best_val_loss:.4f}) | val_ctc={v_ctc:.4f}", flush=True)
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": opt_step, "val_loss": v_loss, "val_ctc": v_ctc}) + "\n")

                _atomic_save(ema_sd, run_dir / "last_ema.pt")
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    _atomic_save(ema_sd, run_dir / "best_loss_ema.pt")
                    print(f"    -> New BEST val_loss ({best_val_loss:.4f}) saved!", flush=True)

                _atomic_save(
                    {
                        "step": opt_step,
                        "best_val_loss": best_val_loss,
                        "model": live_sd,
                        "ctc_head": {k: v.detach().cpu().clone() for k, v in ctc_head.state_dict().items()},
                        "ema": ema_sd,
                        "optimizer": optimizer.state_dict(),
                    },
                    resume_path,
                )
                model.load_state_dict(live_sd, strict=True)
                model.train()
                ctc_head.train()
            elif args.save_every > 0 and opt_step % args.save_every == 0:
                _atomic_save(
                    {
                        "step": opt_step,
                        "best_val_loss": best_val_loss,
                        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "ctc_head": {k: v.detach().cpu().clone() for k, v in ctc_head.state_dict().items()},
                        "ema": ema_sd,
                        "optimizer": optimizer.state_dict(),
                    },
                    resume_path,
                )

    if args.out_cact:
        best_pt = run_dir / "best_loss_ema.pt" if (run_dir / "best_loss_ema.pt").exists() else (run_dir / "last_ema.pt")
        best_sd = torch.load(best_pt, map_location="cpu", weights_only=True)
        model.load_state_dict(best_sd, strict=True)
        out_path = Path(args.out_cact)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Note: ctc_head is intentionally NOT exported -> exact 28.10 MiB native .cact!
        info = wf.build(model.export_full_params(), base_cfg, tokenizer, str(out_path))
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest().upper()
        print(f"[Export] {out_path} ({info['bytes']/(1024*1024):.2f} MiB, {info['bytes']} B) | SHA256={sha}", flush=True)


if __name__ == "__main__":
    main()
