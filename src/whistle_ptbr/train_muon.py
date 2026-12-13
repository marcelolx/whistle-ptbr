"""Power-loss-safe Hybrid Muon CQ W4A8 QAT trainer for Whistle PT-BR (v6+).

Applies 5-step Newton-Schulz Muon to all 30.4M hidden 2D/3D Whistle kernels
while updating embeddings, Engram tables, norms, and biases with AdamW + CPU EMA.
Supports atomic `--auto-resume` (`resume_state.pt`) across power losses or reboots.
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


def main() -> None:
    p = argparse.ArgumentParser(description="Hybrid Muon CQ W4A8 QAT fine-tuner for Whistle PT-BR")
    p.add_argument("--tag", type=str, default="v6_muon_qat")
    p.add_argument("--resume-full", type=str, required=True, help="Starting full-model .pt checkpoint")
    p.add_argument("--train", type=str, default=str(ROOT / "data" / "train_v4.jsonl"))
    p.add_argument("--val", type=str, default=str(ROOT / "data" / "val.jsonl"))
    p.add_argument("--tokens", type=str, default=str(ROOT / "pt_tokens.txt"))
    p.add_argument("--checkpoint", type=str, default=wf.DEFAULT_BASE)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full 1 epoch over train dataset")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=1.2e-3)
    p.add_argument("--lr-adamw", type=float, default=3.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--augment-mode", type=str, default="parakeet_cool", choices=["none", "basic", "parakeet", "parakeet_cool"])
    p.add_argument("--spec-augment", action="store_true", default=True)
    p.add_argument("--ema-decay", type=float, default=0.9985)
    p.add_argument("--eval-every", type=int, default=700)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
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
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    print(f"[Muon-QAT] train={len(train_ds):,} clips | steps_per_epoch={steps_per_epoch:,} | total_steps={total_steps:,} | aug={args.augment_mode}", flush=True)

    model = WhistleTorchLoRA(
        base_params=base_params,
        base_cfg=base_cfg,
        tuned_cfg=tuned_cfg,
        lora_paths=[],
        lora_rank=16,
        lora_alpha=32.0,
        init_rows=init_rows,
        n_new_pieces=len(pieces),
        seed=args.seed,
        use_checkpoint=True,
        full_finetune=True,
    ).to(device)
    model.spec_augment = bool(args.spec_augment)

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
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    warmup = max(120, int(0.05 * total_steps))

    start_step = 0
    best_val_loss = float("inf")
    ema_sd = None

    if args.auto_resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        ema_sd = st["ema"]
        start_step = int(st["step"])
        best_val_loss = float(st["best_val_loss"])
        print(f"[Auto-Resume] Resumed from step {start_step}/{total_steps} (best_val_loss={best_val_loss:.4f})", flush=True)
    else:
        sd_init = torch.load(args.resume_full, map_location="cpu", weights_only=True)
        model.load_state_dict(sd_init, strict=True)
        ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        val0 = evaluate_val(model, val_loader, device, pad_id=tuned_cfg.pad, use_amp=False)
        best_val_loss = val0
        print(f"[Step 0 baseline] val_loss={val0:.4f}", flush=True)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, "val_loss": val0}) + "\n")

    opt_step = start_step
    micro = 0
    tr_loss_acc = 0.0
    t_start = time.time()
    epoch_idx = start_step // max(1, steps_per_epoch)
    train_sampler.set_epoch(epoch_idx + args.seed)
    train_iter = iter(train_loader)
    # Fast-forward batch cursor within current epoch on auto-resume
    skip_batches = (start_step % max(1, steps_per_epoch)) * args.grad_accum
    if skip_batches > 0:
        print(f"[Auto-Resume] Skipping {skip_batches} micro-batches in epoch {epoch_idx}...", flush=True)
        for _ in range(skip_batches):
            try:
                next(train_iter)
            except StopIteration:
                break

    model.train()
    optimizer.zero_grad(set_to_none=True)

    while opt_step < total_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch_idx += 1
            train_sampler.set_epoch(epoch_idx + args.seed)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        wav, wlen, tokens, _ = batch
        wav, wlen, tokens = wav.to(device, non_blocking=True), wlen.to(device, non_blocking=True), tokens.to(device, non_blocking=True)

        logits = model(wav, wlen, tokens[:, :-1], quant=True)
        targets = tokens[:, 1:]
        mask = targets != tuned_cfg.pad
        mask[:, :1] = False
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        loss = (loss.reshape_as(targets) * mask.float()).sum() / torch.clamp(mask.float().sum(), min=1.0)
        (loss / args.grad_accum).backward()
        tr_loss_acc += float(loss.item())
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
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % 5 == 0:
                d = args.ema_decay
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_sd[k].mul_(d).add_(v.detach().cpu(), alpha=1.0 - d)

            if opt_step % 100 == 0:
                avg_l = tr_loss_acc / (100 * args.grad_accum)
                tr_loss_acc = 0.0
                el = time.time() - t_start
                done_here = max(1, opt_step - start_step)
                print(
                    f"  [{args.tag}] step {opt_step:5d}/{total_steps} | tr_loss={avg_l:.4f} "
                    f"| lr_m={optimizer.param_groups[0]['lr']:.2e} | {done_here / el:.2f} step/s ({el/60:.1f}m)",
                    flush=True,
                )

            if opt_step % args.eval_every == 0 or opt_step == total_steps:
                live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_sd, strict=True)
                v_loss = evaluate_val(model, val_loader, device, pad_id=tuned_cfg.pad, use_amp=False)
                print(f"  [EVAL EMA step {opt_step}] val_loss={v_loss:.4f} (best={best_val_loss:.4f})", flush=True)
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": opt_step, "val_loss": v_loss}) + "\n")

                _atomic_save(ema_sd, run_dir / "last_ema.pt")
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    _atomic_save(ema_sd, run_dir / "best_loss_ema.pt")
                    print(f"    -> New BEST val_loss ({best_val_loss:.4f}) saved!", flush=True)

                # Atomic power-loss-safe resume checkpoint!
                _atomic_save(
                    {
                        "step": opt_step,
                        "best_val_loss": best_val_loss,
                        "model": live_sd,
                        "ema": ema_sd,
                        "optimizer": optimizer.state_dict(),
                    },
                    resume_path,
                )

                model.load_state_dict(live_sd, strict=True)
                model.train()

    best_pt = run_dir / "best_loss_ema.pt" if (run_dir / "best_loss_ema.pt").exists() else (run_dir / "last_ema.pt")
    best_sd = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(best_sd, strict=True)
    out_cact = Path(args.out_cact) if args.out_cact else (run_dir / f"whistle-ptbr-{args.tag}.cact")
    out_cact.parent.mkdir(parents=True, exist_ok=True)
    info = wf.build(model.export_full_params(), base_cfg, tokenizer, str(out_cact))
    sha = hashlib.sha256(out_cact.read_bytes()).hexdigest().upper()
    print(f"[Export] {out_cact} ({info['bytes']/(1024*1024):.2f} MiB) | SHA256={sha}", flush=True)


if __name__ == "__main__":
    main()
