"""Linear Model Soup & native Cactus `.cact` exporter for Full-Model Whistle checkpoints.

Combines two or more full-finetuned `.pt` checkpoints via weighted parameter averaging
and compiles the result directly into a deployable W4A8 `.cact` archive using
`cactus.model.whistle_finetune.build`.

Example (reproducing our released `whistle-ptbr.cact` = 0.35 * v4 + 0.65 * v5):
    python -m whistle_ptbr.soup_export ^
      --checkpoints runs/v4_parakeet/best_full.pt runs/v5_cooldown/last_full.pt ^
      --weights 0.35 0.65 ^
      --out exports/whistle-ptbr.cact
"""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import torch

from cactus.model import whistle_finetune as wf
from whistle_ptbr.whistle_torch import WhistleTorchLoRA

ROOT = Path(__file__).resolve().parents[2]


def _default_tokens_path() -> str:
    for p in (ROOT / "pt_tokens.txt", ROOT / "data" / "pt_tokens.txt"):
        if p.exists():
            return str(p)
    return str(ROOT / "pt_tokens.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge full-model Whistle checkpoints (Model Soup) and export to .cact")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="One or more full-finetune .pt checkpoint paths")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Soup weights (same count as checkpoints; normalized automatically)")
    parser.add_argument("--tokens", type=str, default=_default_tokens_path(), help="Path to pt_tokens.txt")
    parser.add_argument("--base-checkpoint", type=str, default=wf.DEFAULT_BASE, help="Base Cactus Whistle checkpoint")
    parser.add_argument("--out", type=str, default=str(ROOT / "exports" / "whistle-ptbr.cact"), help="Output .cact path")
    parser.add_argument("--save-pt", type=str, default="", help="Optional path to also save the merged FP32 PyTorch state_dict")
    args = parser.parse_args()

    ckpts = args.checkpoints
    weights = args.weights if args.weights else [1.0 / len(ckpts)] * len(ckpts)
    if len(weights) != len(ckpts):
        raise SystemExit("--weights must have the exact same length as --checkpoints")
    w_sum = sum(weights)
    if w_sum <= 0:
        raise SystemExit("Sum of --weights must be positive")
    weights = [w / w_sum for w in weights]

    base_params, base_cfg = wf.load_base(args.base_checkpoint)
    tokens = wf.read_tokens(args.tokens) if args.tokens and Path(args.tokens).exists() else []
    pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens)
    languages = tuple(base_cfg.languages) + ("pt",)
    tok = wf.WhistleTokenizer(pieces, languages)
    tuned_cfg = replace(base_cfg, text=tok.text, languages=languages)
    init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tok)

    print(f"[Soup] Merging {len(ckpts)} checkpoint(s) with weights {[round(w, 4) for w in weights]}", flush=True)
    merged: dict[str, torch.Tensor] | None = None
    for path, w in zip(ckpts, weights):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        print(f"  + {w:.4f} * {path}", flush=True)
        if merged is None:
            merged = {k: (v.float() * w if v.is_floating_point() else v.clone()) for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    merged[k].add_(v.float(), alpha=w)

    assert merged is not None
    if args.save_pt:
        Path(args.save_pt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(merged, args.save_pt)
        print(f"[Soup] Saved merged PyTorch checkpoint -> {args.save_pt}", flush=True)

    model = WhistleTorchLoRA(
        base_params=base_params,
        base_cfg=base_cfg,
        tuned_cfg=tuned_cfg,
        lora_paths=[],
        lora_rank=16,
        lora_alpha=32.0,
        init_rows=init_rows,
        n_new_pieces=len(pieces),
        full_finetune=True,
    )
    model.load_state_dict(merged, strict=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = wf.build(model.export_full_params(), base_cfg, tok, str(out_path))
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest().upper()
    print(
        f"[Export] Wrote {out_path} ({info['bytes']:,} bytes / {info['bytes']/(1024*1024):.2f} MiB, "
        f"{info['tensors']} tensors, W4A8)\n[SHA256] {sha256}",
        flush=True,
    )


if __name__ == "__main__":
    main()
