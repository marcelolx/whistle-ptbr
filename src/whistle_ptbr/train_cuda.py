"""CUDA LoRA + vocabulary QAT trainer for Cactus Whistle (Brazilian Portuguese).

Trains our bit-exact PyTorch CUDA port (`WhistleTorchLoRA`) under CQ W4A8 + KV8
fake-quantization on NVIDIA GPUs (e.g. GTX 1650 4 GB VRAM) with dynamic length-
bucketed batching, gradient checkpointing, and native Cactus adapter export via
`cactus.model.checkpoints.write_adapter`.

The saved `.safetensors` adapter builds directly into a deployable `.cact` binary:
    cactus whistle build --lora runs/<tag>/best_adapter.safetensors --out exports/<tag>.cact
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import time
import wave
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import jiwer
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from whisper_normalizer.basic import BasicTextNormalizer

from cactus.model import whistle_finetune as wf
from cactus.model.checkpoints import read_adapter, write_adapter
from cactus.model.finetune import lora_target_paths
from whistle_ptbr.augment import augment_waveform
from whistle_ptbr.whistle_torch import WhistleTorchLoRA

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
EXPORTS_DIR = ROOT / "exports"
SAMPLE_RATE = 16000
MAX_SECONDS = 30
NORM = BasicTextNormalizer()


def _read_wav_fast(path: str) -> np.ndarray:
    """Fast 16 kHz mono PCM16 WAV reader (falls back to cactus.read_audio)."""
    try:
        with wave.open(path, "rb") as w:
            if w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == SAMPLE_RATE:
                raw = w.readframes(w.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
    except wave.Error:
        pass
    return wf.read_audio(path)


def _wav_nframes(path: str) -> int:
    try:
        st = os.stat(path)
        if path.lower().endswith(".wav") and st.st_size > 44:
            return (st.st_size - 44) // 2
    except OSError:
        pass
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes()
    except wave.Error:
        return len(wf.read_audio(path))


class CPUEma:
    """Exponential Moving Average stored in CPU RAM (0 MB extra GPU VRAM)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().cpu().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay_override: float | None = None) -> None:
        d = self.decay if decay_override is None else float(decay_override)
        one_minus_d = 1.0 - d
        sd = model.state_dict()
        for k, s in self.shadow.items():
            v = sd[k].detach().cpu().float()
            s.mul_(d).add_(v, alpha=one_minus_d)

    @torch.no_grad()
    def swap_into(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Load EMA weights onto model and return backup of live weights on CPU."""
        backup = {}
        sd = model.state_dict()
        for k, s in self.shadow.items():
            backup[k] = sd[k].detach().cpu().clone()
            sd[k].copy_(s.to(device=sd[k].device, dtype=sd[k].dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, b in backup.items():
            sd[k].copy_(b.to(device=sd[k].device, dtype=sd[k].dtype))

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for k in self.shadow:
            if k in state:
                self.shadow[k].copy_(state[k].cpu().float())


class WhistleDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: wf.WhistleTokenizer,
        tuned_cfg: wf.WhistleConfig,
        default_lang: str = "pt",
        augment: bool = False,
        augment_mode: str = "none",
        max_clips: int = 0,
    ) -> None:
        self.root = jsonl_path.parent
        self.augment_mode = augment_mode if augment_mode != "none" else ("basic" if augment else "none")
        self.items: list[tuple[str, list[int], str, int]] = []
        skipped_len = 0
        skipped_tok = 0

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                lang = row.get("language") or default_lang
                wav_path = str(self.root / row["audio"])
                nframes = _wav_nframes(wav_path)
                if nframes < 1600 or nframes > MAX_SECONDS * SAMPLE_RATE:
                    skipped_len += 1
                    continue
                ids = [tuned_cfg.bos, tuned_cfg.tag(lang), *tokenizer.encode(text), tuned_cfg.eos]
                if len(ids) > tuned_cfg.max_tokens + 1:
                    skipped_tok += 1
                    continue
                self.items.append((wav_path, ids, text, nframes))
                if max_clips and len(self.items) >= max_clips:
                    break

        self.skipped_len = skipped_len
        self.skipped_tok = skipped_tok
        self.lengths = [it[3] for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, list[int], str]:
        wav_path, ids, text, _ = self.items[idx]
        wav = _read_wav_fast(wav_path)
        if self.augment_mode != "none":
            wav = augment_waveform(wav, sr=SAMPLE_RATE, mode=self.augment_mode)
        return wav, ids, text


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups clips of similar audio duration to minimize zero-padding waste on GPU."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        pool_mult: int = 32,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.pool_mult = pool_mult
        self.epoch = 0
        self.skip_batches = 0

    def set_epoch(self, epoch: int, skip_batches: int = 0) -> None:
        self.epoch = epoch
        self.skip_batches = int(skip_batches)

    def _build_batches(self) -> list[list[int]]:
        n = len(self.lengths)
        if not self.shuffle:
            order = sorted(range(n), key=lambda i: self.lengths[i])
            return [
                order[i : i + self.batch_size]
                for i in range(0, n, self.batch_size)
                if (len(order[i : i + self.batch_size]) == self.batch_size or not self.drop_last)
            ]

        rng = random.Random(self.seed + self.epoch * 10007)
        noisy_order = sorted(
            range(n),
            key=lambda i: self.lengths[i] * rng.uniform(0.92, 1.08),
        )
        pool_size = self.batch_size * self.pool_mult
        batches: list[list[int]] = []
        for p in range(0, n, pool_size):
            chunk = noisy_order[p : p + pool_size]
            rng.shuffle(chunk)
            chunk.sort(key=lambda i: self.lengths[i])
            for i in range(0, len(chunk), self.batch_size):
                b = chunk[i : i + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    batches.append(b)
        rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._build_batches()
        if self.skip_batches > 0:
            batches = batches[self.skip_batches :]
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            total = len(self.lengths) // self.batch_size
        else:
            total = (len(self.lengths) + self.batch_size - 1) // self.batch_size
        return max(0, total - self.skip_batches)


def collate_whistle(batch: list[tuple[np.ndarray, list[int], str]], pad_id: int = 0):
    B = len(batch)
    wav_lens = [len(w) for w, _, _ in batch]
    max_w = max(wav_lens)
    # Round up to multiple of hop*8=1280 + 1600 margin (verified exact to 30s pad!)
    padded_w = min(MAX_SECONDS * SAMPLE_RATE, ((max_w + 1600 + 1279) // 1280) * 1280)
    wav_t = torch.zeros((B, padded_w), dtype=torch.float32)
    len_t = torch.tensor(wav_lens, dtype=torch.int32)
    for i, (w, _, _) in enumerate(batch):
        wav_t[i, : len(w)] = torch.from_numpy(w)

    max_tok = max(len(ids) for _, ids, _ in batch)
    tok_t = torch.full((B, max_tok), pad_id, dtype=torch.long)
    for i, (_, ids, _) in enumerate(batch):
        tok_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    texts = [t for _, _, t in batch]
    return wav_t, len_t, tok_t, texts


@torch.no_grad()
def evaluate_val(
    model: WhistleTorchLoRA,
    val_loader: DataLoader,
    device: torch.device,
    pad_id: int,
    use_amp: bool = False,
) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    for wav, lengths, tokens, _ in val_loader:
        wav = wav.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        tokens = tokens.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(wav, lengths, tokens[:, :-1], quant=True)
        targets = tokens[:, 1:]
        mask = targets != pad_id
        n_tok = int(mask.sum().item())
        if n_tok > 0:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=pad_id,
                reduction="sum",
            )
            total_loss += float(loss.item())
            total_toks += n_tok
    return total_loss / max(1, total_toks)


@torch.no_grad()
def evaluate_greedy_wer(
    model: WhistleTorchLoRA,
    val_ds: WhistleDataset,
    tokenizer: wf.WhistleTokenizer,
    device: torch.device,
    n_clips: int = 48,
    batch_size: int = 8,
    lang: str = "pt",
    use_amp: bool = False,
) -> tuple[float, float, list[tuple[str, str]]]:
    """Fast GPU greedy W4A8 decode on a subset of validation clips."""
    model.eval()
    cfg = model.cfg
    subset = [val_ds[i] for i in range(min(n_clips, len(val_ds)))]
    refs, hyps, samples = [], [], []
    lang_tag = cfg.tag(lang)

    for start in range(0, len(subset), batch_size):
        chunk = subset[start : start + batch_size]
        wav, lengths, _, texts = collate_whistle(chunk, pad_id=cfg.pad)
        wav = wav.to(device)
        lengths = lengths.to(device)
        B = wav.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            enc, frames = model.encode(wav, lengths, quant=True)

        # Prompt with [BOS, <lang>] just like language-forced inference
        seq = torch.full((B, 2), cfg.pad, dtype=torch.long, device=device)
        seq[:, 0] = cfg.bos
        seq[:, 1] = lang_tag
        done = torch.zeros(B, dtype=torch.bool, device=device)
        max_new = min(160, cfg.max_tokens - 2)

        for _ in range(max_new):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model.logits(seq, enc, frames, quant=True)[:, -1, :].float()
            # Mask language tags after position 0
            logits[:, cfg.text :] = -float("inf")
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, cfg.pad), nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == cfg.eos)
            if done.all():
                break

        for ref, row in zip(texts, seq.cpu().tolist()):
            ids = row[2:]
            if cfg.eos in ids:
                ids = ids[: ids.index(cfg.eos)]
            ids = [i for i in ids if i != cfg.pad and i < cfg.text]
            hyp = tokenizer.sp.decode(ids).strip()
            refs.append(NORM(ref))
            hyps.append(NORM(hyp))
            if len(samples) < 5:
                samples.append((ref, hyp))

    wer = jiwer.wer(refs, hyps) * 100.0 if refs else 100.0
    cer = jiwer.cer(refs, hyps) * 100.0 if refs else 100.0
    return wer, cer, samples


def select_lora_paths(base_params: dict, extra_targets: bool = False) -> list[str]:
    paths = ["/".join(p) for p in lora_target_paths(base_params)]
    if extra_targets:
        # Also adapt encoder conv pointwise projections + engram key/value projections + stem out
        extra = [
            "encoder/layers/block/pw1/kernel",
            "encoder/layers/block/pw2/kernel",
            "engrams_0/key_proj/kernel",
            "engrams_0/value_proj/kernel",
            "engrams_1/key_proj/kernel",
            "engrams_1/value_proj/kernel",
            "stem/out/kernel",
        ]
        for e in extra:
            if e not in paths:
                paths.append(e)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Whistle PT-BR LoRA on CUDA GPU.")
    parser.add_argument("--tag", type=str, default="v1")
    parser.add_argument("--train", type=str, default=str(DATA_DIR / "train.jsonl"))
    parser.add_argument("--val", type=str, default=str(DATA_DIR / "val.jsonl"))
    parser.add_argument("--tokens", type=str, default=str(ROOT / "pt_tokens.txt" if (ROOT / "pt_tokens.txt").exists() else DATA_DIR / "pt_tokens.txt"))
    parser.add_argument("--checkpoint", type=str, default=wf.DEFAULT_BASE)
    parser.add_argument("--resume-adapter", type=str, default="")
    parser.add_argument("--resume-full", type=str, default="", help="Optional .pt checkpoint from a full-finetune run")
    parser.add_argument("--full-finetune", action="store_true", help="Train all 55.4M Whistle params under CQ W4A8 QAT")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--extra-lora-targets", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=3, help="Effective batch = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--emb-lr-mult", type=float, default=2.5, help="LR multiplier for base embedding & engram tables in full-finetune")
    parser.add_argument("--rows-lr-mult", type=float, default=1.5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--augment", action="store_true", help="Alias for --augment-mode basic")
    parser.add_argument("--augment-mode", type=str, default="none", choices=["none", "basic", "parakeet", "parakeet_cool"])
    parser.add_argument("--spec-augment", action="store_true", help="Enable GPU SpecAugment on log-mel features")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.0, help="CPU-RAM EMA decay (e.g. 0.999; 0 = disabled)")
    parser.add_argument("--ema-every", type=int, default=5, help="Update CPU EMA every N optimizer steps")
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from runs/<tag>/resume_state.pt if present")
    parser.add_argument("--amp", action="store_true", help="Use FP16 autocast on CUDA")
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable activation checkpointing")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-clips", type=int, default=0, help="Debug limit (0 = all)")
    parser.add_argument("--max-steps", type=int, default=0, help="Debug step cap (0 = full epochs)")
    parser.add_argument("--val-wer-clips", type=int, default=48)
    parser.add_argument("--eval-every-steps", type=int, default=0, help="Optional mid-epoch eval/save interval in opt steps")
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available! Aborting.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {gpu_name} ({vram_gb:.2f} GB VRAM) | AMP={'FP16' if args.amp else 'FP32'} | grad_ckpt={not args.no_checkpoint}", flush=True)

    run_dir = RUNS_DIR / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load base checkpoint & tokenizer
    base_params, base_cfg = wf.load_base(args.checkpoint)
    tokens_list = wf.read_tokens(args.tokens) if args.tokens and Path(args.tokens).exists() else []
    pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens_list)
    languages = tuple(base_cfg.languages) + ("pt",)
    tokenizer = wf.WhistleTokenizer(pieces, languages)
    tuned_cfg = replace(base_cfg, text=tokenizer.text, languages=languages)

    print(
        f"[Vocab] base={base_cfg.text} + {len(pieces)} PT pieces = {tuned_cfg.text} text tokens | langs={languages}",
        flush=True,
    )

    # Load datasets
    aug_mode = args.augment_mode if args.augment_mode != "none" else ("basic" if args.augment else "none")
    t0 = time.time()
    train_ds = WhistleDataset(
        Path(args.train), tokenizer, tuned_cfg, default_lang="pt", augment_mode=aug_mode, max_clips=args.max_train_clips
    )
    val_ds = WhistleDataset(Path(args.val), tokenizer, tuned_cfg, default_lang="pt", augment_mode="none")
    train_hours = sum(train_ds.lengths) / SAMPLE_RATE / 3600.0
    val_hours = sum(val_ds.lengths) / SAMPLE_RATE / 3600.0
    print(
        f"[Data] train={len(train_ds)} clips ({train_hours:.2f}h) | val={len(val_ds)} clips ({val_hours:.2f}h) "
        f"| aug={aug_mode} spec_aug={args.spec_augment} label_smooth={args.label_smoothing} | indexed in {time.time() - t0:.1f}s",
        flush=True,
    )

    train_sampler = LengthBucketBatchSampler(
        train_ds.lengths, batch_size=args.batch_size, shuffle=True, drop_last=False, seed=args.seed
    )
    val_sampler = LengthBucketBatchSampler(
        val_ds.lengths, batch_size=args.batch_size, shuffle=False, drop_last=False
    )

    collate = functools.partial(collate_whistle, pad_id=tuned_cfg.pad)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=min(2, args.workers),
        pin_memory=True,
        persistent_workers=False,
        collate_fn=collate,
    )

    # Build PyTorch CUDA model
    lora_paths = [] if args.full_finetune else select_lora_paths(base_params, extra_targets=args.extra_lora_targets)
    init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tokenizer)
    model = WhistleTorchLoRA(
        base_params=base_params,
        base_cfg=base_cfg,
        tuned_cfg=tuned_cfg,
        lora_paths=lora_paths,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        init_rows=init_rows,
        n_new_pieces=len(pieces),
        seed=args.seed,
        use_checkpoint=not args.no_checkpoint,
        full_finetune=args.full_finetune,
    ).to(device)
    model.spec_augment = bool(args.spec_augment)

    if args.resume_full and args.full_finetune:
        sd = torch.load(args.resume_full, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f"[Resume] Loaded full-finetune weights from {args.resume_full}", flush=True)
    elif args.resume_adapter and not args.full_finetune:
        ad = read_adapter(args.resume_adapter)
        with torch.no_grad():
            for path, mats in ad["lora"].items():
                key = model._lora_key_map.get(path)
                if key is not None:
                    model.lora_A[key].copy_(torch.from_numpy(np.asarray(mats["A"], np.float32)).to(device))
                    model.lora_B[key].copy_(torch.from_numpy(np.asarray(mats["B"], np.float32)).to(device))
            if ad.get("rows") is not None:
                model.vocab_rows.copy_(torch.from_numpy(np.asarray(ad["rows"], np.float32)).to(device))
        print(f"[Resume] Loaded adapter weights from {args.resume_adapter}", flush=True)

    if args.full_finetune:
        decay_params, nodecay_params, emb_params = [], [], []
        for path, key in model._full_key_map.items():
            p = model.full_params[key]
            if path.endswith("/embedding"):
                emb_params.append(p)
            elif p.ndim >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)
        row_params = [model.vocab_rows]
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"[Model] FULL-MODEL CQ W4A8 QAT | backbone_2d={sum(p.numel() for p in decay_params):,} "
            f"| backbone_1d={sum(p.numel() for p in nodecay_params):,} "
            f"| emb+engram={sum(p.numel() for p in emb_params):,} "
            f"| new_rows={sum(p.numel() for p in row_params):,} | TOTAL={n_total:,}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": nodecay_params, "lr": args.lr, "weight_decay": 0.0},
                {"params": emb_params, "lr": args.lr * args.emb_lr_mult, "weight_decay": 0.0},
                {"params": row_params, "lr": args.lr * args.rows_lr_mult, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    else:
        lora_params = list(model.lora_A.parameters()) + list(model.lora_B.parameters())
        row_params = [model.vocab_rows]
        n_lora = sum(p.numel() for p in lora_params)
        n_rows = sum(p.numel() for p in row_params)
        print(
            f"[Model] LoRA rank={args.lora_rank} alpha={args.lora_alpha:g} groups={len(lora_paths)} "
            f"({n_lora:,} params) + vocab_rows ({n_rows:,} params) = {n_lora + n_rows:,} trainable params",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": row_params, "lr": args.lr * args.rows_lr_mult, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    micro_per_epoch = len(train_loader)
    opt_steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_opt_steps = args.max_steps if args.max_steps > 0 else args.epochs * opt_steps_per_epoch
    warmup_steps = max(1, int(total_opt_steps * args.warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    config_log = vars(args).copy()
    config_log.update(
        {
            "gpu": gpu_name,
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "train_hours": round(train_hours, 2),
            "n_lora_groups": len(lora_paths),
            "n_new_pieces": len(pieces),
            "total_opt_steps": total_opt_steps,
            "effective_batch": args.batch_size * args.grad_accum,
        }
    )
    (run_dir / "config.json").write_text(json.dumps(config_log, indent=2), encoding="utf-8")

    print(
        f"[Schedule] epochs={args.epochs} micro_batch={args.batch_size} grad_accum={args.grad_accum} "
        f"(eff_batch={args.batch_size * args.grad_accum}) total_opt_steps={total_opt_steps} warmup={warmup_steps}",
        flush=True,
    )

    ema = CPUEma(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    if ema is not None:
        print(f"[EMA] Enabled CPU-RAM EMA (decay={args.ema_decay}, update every {args.ema_every} opt steps, 0 MB VRAM)", flush=True)

    best_val_loss = float("inf")
    global_opt_step = 0
    start_epoch = 1
    resume_skip_batches = 0
    prior_elapsed_sec = 0.0
    resume_path = run_dir / "resume_state.pt"

    if args.auto_resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if "scaler" in st and args.amp:
            scaler.load_state_dict(st["scaler"])
        if ema is not None and st.get("ema") is not None:
            ema.load_state_dict(st["ema"])
        start_epoch = int(st["epoch"])
        resume_skip_batches = int(st["batches_done_in_epoch"])
        global_opt_step = int(st["global_opt_step"])
        best_val_loss = float(st["best_val_loss"])
        prior_elapsed_sec = float(st.get("elapsed_sec", 0.0))
        if resume_skip_batches >= micro_per_epoch:
            start_epoch += 1
            resume_skip_batches = 0
        print(
            f"[Auto-Resume] Restored {resume_path}: epoch={start_epoch} skip_batches={resume_skip_batches}/{micro_per_epoch} "
            f"global_opt_step={global_opt_step}/{total_opt_steps} best_val_loss={best_val_loss:.4f} prior={prior_elapsed_sec/60:.1f}m",
            flush=True,
        )
    else:
        val_loss_0 = evaluate_val(model, val_loader, device, tuned_cfg.pad, use_amp=args.amp)
        print(f"[Epoch 0] initial W4A8 val_loss = {val_loss_0:.4f}", flush=True)

    metrics_path = run_dir / "metrics.jsonl"
    run_start = time.time()
    steps_at_run_start = global_opt_step
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def _save_resume_state(epoch_num: int, batches_done: int) -> None:
        tmp = run_dir / "resume_state.pt.tmp"
        payload = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch_num,
            "batches_done_in_epoch": batches_done,
            "global_opt_step": global_opt_step,
            "best_val_loss": best_val_loss,
            "elapsed_sec": prior_elapsed_sec + (time.time() - run_start),
        }
        torch.save(payload, tmp)
        os.replace(tmp, resume_path)

    def _run_eval_and_save(
        epoch_num: int,
        batches_done: int,
        train_loss_val: float,
        label: str,
        save_epoch_copy: bool = True,
    ) -> None:
        nonlocal best_val_loss
        backup = ema.swap_into(model) if ema is not None else None
        try:
            val_loss = evaluate_val(model, val_loader, device, tuned_cfg.pad, use_amp=args.amp)
            val_wer, val_cer, val_samples = evaluate_greedy_wer(
                model, val_ds, tokenizer, device, n_clips=args.val_wer_clips, batch_size=args.batch_size, use_amp=args.amp
            )
            peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
            ema_tag = " [EMA]" if ema is not None else ""
            print(
                f"[{label}{ema_tag}] train_loss={train_loss_val:.4f} | val_loss={val_loss:.4f} "
                f"| val_WER({args.val_wer_clips})={val_wer:.2f}% | val_CER={val_cer:.2f}% | peak_VRAM={peak_vram:.0f}MB",
                flush=True,
            )
            for idx_s, (r, h) in enumerate(val_samples[:3]):
                print(f"    sample {idx_s + 1} REF: {r}", flush=True)
                print(f"    sample {idx_s + 1} HYP: {h}", flush=True)

            is_best = val_loss < best_val_loss
            if args.full_finetune:
                last_tmp = run_dir / "last_full.pt.tmp"
                torch.save(model.state_dict(), last_tmp)
                os.replace(last_tmp, run_dir / "last_full.pt")
                if is_best:
                    best_val_loss = val_loss
                    best_pt = run_dir / "best_full.pt"
                    best_tmp = run_dir / "best_full.pt.tmp"
                    torch.save(model.state_dict(), best_tmp)
                    os.replace(best_tmp, best_pt)
                    out_cact = EXPORTS_DIR / f"whistle-ptbr-{args.tag}.cact"
                    out_tmp = EXPORTS_DIR / f"whistle-ptbr-{args.tag}.cact.tmp"
                    info = wf.build(model.export_full_params(), base_cfg, tokenizer, str(out_tmp))
                    os.replace(out_tmp, out_cact)
                    print(
                        f"  -> New best FULL{ema_tag} model saved: {best_pt} & {out_cact} "
                        f"({info['bytes'] / 1e6:.2f} MB, val_loss={best_val_loss:.4f})",
                        flush=True,
                    )
            else:
                adapter_dict = model.export_adapter_dict(args.checkpoint, args.seed, list(pieces), list(languages))
                write_adapter(str(run_dir / "last_adapter.safetensors"), adapter_dict)
                if save_epoch_copy:
                    write_adapter(str(run_dir / f"epoch_{epoch_num}_adapter.safetensors"), adapter_dict)
                if is_best:
                    best_val_loss = val_loss
                    best_path = run_dir / "best_adapter.safetensors"
                    write_adapter(str(best_path), adapter_dict)
                    print(f"  -> New best adapter saved: {best_path} (val_loss={best_val_loss:.4f})", flush=True)
        finally:
            if ema is not None and backup is not None:
                ema.restore(model, backup)

        # Save power-loss-safe full training state (with live model + EMA + optimizer + scheduler!)
        _save_resume_state(epoch_num, batches_done)

        rec = {
            "label": label,
            "epoch": epoch_num,
            "batches_done": batches_done,
            "step": global_opt_step,
            "train_loss": round(train_loss_val, 5),
            "val_loss": round(val_loss, 5),
            "val_wer": round(val_wer, 2),
            "val_cer": round(val_cer, 2),
            "peak_vram_mb": round(peak_vram, 1),
            "elapsed_min": round((prior_elapsed_sec + (time.time() - run_start)) / 60.0, 2),
            "is_best": is_best,
            "ema": ema is not None,
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        model.train()

    for epoch in range(start_epoch, args.epochs + 1):
        skip_now = resume_skip_batches if epoch == start_epoch else 0
        train_sampler.set_epoch(epoch, skip_batches=skip_now)
        remaining_in_ep = len(train_sampler)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()

        ep_loss_sum = 0.0
        ep_micro = 0
        win_loss_sum = 0.0
        win_micro = 0
        win_audio_sec = 0.0
        win_t0 = time.time()
        accum_count = 0

        for step_in_ep, (wav, lengths, tokens, _) in enumerate(train_loader, 1):
            batches_done = skip_now + step_in_ep
            wav = wav.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                logits = model(wav, lengths, tokens[:, :-1], quant=True)
                targets = tokens[:, 1:]
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=tuned_cfg.pad,
                    label_smoothing=args.label_smoothing,
                )
            loss_scaled = loss / args.grad_accum
            scaler.scale(loss_scaled).backward()

            lv = float(loss.item())
            ep_loss_sum += lv
            ep_micro += 1
            win_loss_sum += lv
            win_micro += 1
            win_audio_sec += float(lengths.sum().item()) / SAMPLE_RATE
            accum_count += 1

            is_last_batch = step_in_ep == remaining_in_ep
            if accum_count == args.grad_accum or is_last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_opt_step += 1
                accum_count = 0

                if ema is not None and (global_opt_step % args.ema_every == 0 or is_last_batch):
                    ema.update(model, decay_override=args.ema_decay ** args.ema_every)

                if global_opt_step % args.log_every == 0 or global_opt_step == 1 or global_opt_step == total_opt_steps:
                    dt = max(1e-6, time.time() - win_t0)
                    avg_l = win_loss_sum / max(1, win_micro)
                    lr_now = optimizer.param_groups[0]["lr"]
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                    aud_x = win_audio_sec / dt
                    steps_this_run = max(1, global_opt_step - steps_at_run_start)
                    elapsed_this_run = time.time() - run_start
                    eta_min = ((elapsed_this_run / steps_this_run) * max(0, total_opt_steps - global_opt_step)) / 60.0
                    print(
                        f"  ep {epoch}/{args.epochs} step {global_opt_step:5d}/{total_opt_steps} "
                        f"| loss {avg_l:.4f} | lr {lr_now:.2e} | {aud_x:.1f}x RT | VRAM {vram_mb:.0f}MB | ETA {eta_min:.1f}m",
                        flush=True,
                    )
                    win_loss_sum = 0.0
                    win_micro = 0
                    win_audio_sec = 0.0
                    win_t0 = time.time()

                if (
                    args.eval_every_steps > 0
                    and global_opt_step % args.eval_every_steps == 0
                    and not is_last_batch
                    and (args.max_steps == 0 or global_opt_step < args.max_steps)
                ):
                    _run_eval_and_save(
                        epoch, batches_done, ep_loss_sum / max(1, ep_micro), f"Step {global_opt_step}", save_epoch_copy=False
                    )

                if args.max_steps > 0 and global_opt_step >= args.max_steps:
                    break

        _run_eval_and_save(
            epoch, micro_per_epoch, ep_loss_sum / max(1, ep_micro), f"Epoch {epoch}/{args.epochs}", save_epoch_copy=True
        )

        if args.max_steps > 0 and global_opt_step >= args.max_steps:
            break

    total_elapsed_min = (prior_elapsed_sec + (time.time() - run_start)) / 60.0
    best_out = EXPORTS_DIR / f"whistle-ptbr-{args.tag}.cact" if args.full_finetune else run_dir / "best_adapter.safetensors"
    print(
        f"[Done] Total time {total_elapsed_min:.1f} min | best_val_loss={best_val_loss:.4f} "
        f"| best output: {best_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
