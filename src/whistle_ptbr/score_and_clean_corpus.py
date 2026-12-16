"""Phase 1C: Two-Stage Loss-Guided Corpus Denoising & Sequence-Level Teacher Distillation.

Audit of 50 random YODAS clips + Claude's independent manifest audit revealed TWO major
label-noise sources inside `train_v4.jsonl`:
  1. 2,522 `yodas_ast_v4` WAV paths appear TWICE in `train_v4.jsonl` due to a shard-index
     collision in `prepare_data_v4.py:169`; in 2,435 of those pairs, the two transcripts are
     completely different (median pairwise WER = 1.0), meaning 2,435 rows point to a WAV
     holding completely different speech!
  2. Additional ~4% of YODAS clips have severely misaligned/corrupted auto-captions.

This 2-stage power-loss-safe pipeline cleans `train_v4.jsonl` -> `train_v5_clean.jsonl`:
  Stage 1 (power-loss-safe, resumable partial checkpoint every 500 batches):
      Scores per-clip CE loss across all 272,839 clips using converged `v9_wer_grpo`
      (`quant=True`, no_grad) and writes `train_v4_v9scores.jsonl` + `.meta.json`.
  Stage 1.5 (Duplicate-path deduplication & free ground-truth recall check):
      - Groups YODAS rows by `audio` path (leaving intentional x3 `fleurs_train` gold intact).
      - For exact-duplicate YODAS rows, keeps 1 copy and drops extras (`dup_path_exact`).
      - For conflicting-text YODAS twins (the 2,435 pairs!), keeps ONLY the lowest-CE twin
        and immediately drops higher-CE twins (`dup_path_conflict`), while reporting the
        free ground-truth recall of Stage 1 (`% of losing twins >= ce_threshold`).
  Stage 2 (power-loss-safe, audio-verified + fsynced cache):
      Runs `faster-whisper large-v3-turbo` (int8 CUDA) ONLY on the highest-CE surviving
      YODAS clips (`ce >= --ce-threshold`, worst-first, capped at `--max-teacher-clips`):
      - Encodes each WAV once with exact training padding and scores BOTH `orig` (`ce_orig_s`)
        and `teacher` (`ce_teac`) apples-to-apples on the same encoder features.
      - Guards against Whisper hallucinations (boilerplate captions, repetition loops, >max_tokens)
        and short-span omission bias (word-length ratio or speaking-rate guard).
      - REPAIR (Seq-KD): non-hallucinated teacher (`len(words) >= 2`, `wer > 0.10`, length/rate
        ok) with `ce_teac < ce_orig_s - 0.35` and `ce_teac < 1.50` -> replace transcript.
      - DROP (Toxic): `wer > 0.45 and ce_orig_s >= 1.50` AND explicit evidence the original is
        bad (`halluc or not tn or ce_teac < ce_orig_s or avg_no_speech > 0.6`) -> drop clip.
      - KEEP GOLD: All 49,113 human-annotated rows (`fleurs_train`, `brspeech`, `cv_train`,
        `cv22_train`) are preserved 100% untouched.

Outputs `data/train_v5_clean.jsonl` + full summary stats JSON (`results/phase1c_clean_stats.json`).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import jiwer
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cactus.model import whistle_finetune as wf
from whistle_ptbr.benchmark import NORM
from whistle_ptbr.train_cuda import (
    MAX_SECONDS,
    SAMPLE_RATE,
    LengthBucketBatchSampler,
    WhistleDataset,
    _read_wav_fast,
    collate_whistle,
)
from whistle_ptbr.train_wer_grpo import eval_quant_cache
from whistle_ptbr.whistle_torch import WhistleTorchLoRA

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"

HALLUCINATION_SUBSTRINGS = (
    "legendas pela comunidade",
    "amara.org",
    "inscreva-se no canal",
    "obrigado por assistir",
    "subtitles by",
    "transcrição:",
    "compartilhe este vídeo",
)


def ensure_cuda_dlls() -> None:
    """Add PyTorch's bundled CUDA lib directory so CTranslate2 finds cublas64_12.dll on Windows."""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.exists():
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(torch_lib))
            except OSError:
                pass


def is_likely_hallucination(text: str) -> bool:
    """Detect classic Whisper boilerplate or repetition-loop hallucinations."""
    norm = NORM(text).strip()
    if not norm:
        return True
    low = text.lower()
    if any(s in low for s in HALLUCINATION_SUBSTRINGS):
        return True
    words = norm.split()
    if len(words) >= 8 and (len(set(words)) / len(words)) < 0.35:
        return True
    if len(words) >= 12:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if trigrams and Counter(trigrams).most_common(1)[0][1] >= 4:
            return True
    return False


def build_model_and_tok(ckpt_path: Path, device: torch.device):
    base_params, base_cfg = wf.load_base(wf.DEFAULT_BASE)
    tokens_list = wf.read_tokens(str(ROOT / "pt_tokens.txt"))
    pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens_list)
    languages = tuple(base_cfg.languages) + ("pt",)
    tokenizer = wf.WhistleTokenizer(pieces, languages)
    tuned_cfg = replace(base_cfg, text=tokenizer.text, languages=languages)
    init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tokenizer)

    model = WhistleTorchLoRA(
        base_params=base_params,
        base_cfg=base_cfg,
        tuned_cfg=tuned_cfg,
        lora_paths=[],
        lora_rank=16,
        lora_alpha=32.0,
        init_rows=init_rows,
        n_new_pieces=len(pieces),
        use_checkpoint=False,
        full_finetune=True,
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, tokenizer, tuned_cfg


def _count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _print_quantiles(rows: list[dict]) -> None:
    for label, subset in [
        ("YODAS", [r["ce"] for r in rows if r["is_yodas"]]),
        ("GOLD ", [r["ce"] for r in rows if not r["is_yodas"]]),
    ]:
        if not subset:
            continue
        arr = np.array(subset, dtype=np.float64)
        qs = np.percentile(arr, [50, 75, 90, 95, 98, 99])
        print(
            f"  [CE {label} n={len(arr):,}] mean={arr.mean():.3f} | "
            f"p50={qs[0]:.3f} p75={qs[1]:.3f} p90={qs[2]:.3f} p95={qs[3]:.3f} p98={qs[4]:.3f} p99={qs[5]:.3f}",
            flush=True,
        )


@torch.no_grad()
def stage1_score_all(
    train_manifest: Path,
    scores_out: Path,
    ckpt_path: Path,
    device: torch.device,
    batch_size: int = 16,
    workers: int = 4,
    max_clips: int = 0,
) -> list[dict]:
    """Score per-clip CE loss across all rows of train_manifest with power-loss-safe resume."""
    expected_manifest_rows = _count_nonempty_lines(train_manifest)
    meta_path = scores_out.with_suffix(".meta.json")
    partial_path = scores_out.with_suffix(".partial.jsonl")

    if scores_out.exists() and max_clips == 0:
        rows = [json.loads(l) for l in scores_out.read_text(encoding="utf-8").splitlines() if l.strip()]
        meta_ok = True
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("manifest_rows") != expected_manifest_rows or meta.get("n_rows") != len(rows):
                meta_ok = False
        elif len(rows) != expected_manifest_rows:
            meta_ok = False
        if not meta_ok:
            raise RuntimeError(
                f"Existing scores file {scores_out} has {len(rows)} rows, which does not match "
                f"{train_manifest} ({expected_manifest_rows} rows) or its meta sidecar! "
                "Delete stale scores file or use a distinct --scores path."
            )
        print(f"[Stage 1] Verified & loaded {len(rows):,} scored clips from {scores_out}", flush=True)
        _print_quantiles(rows)
        return rows

    model, tokenizer, tuned_cfg = build_model_and_tok(ckpt_path, device)
    ds = WhistleDataset(
        train_manifest, tokenizer, tuned_cfg, default_lang="pt", augment_mode="none", max_clips=max_clips
    )
    print(
        f"[Stage 1] Loaded {len(ds):,} clips (skipped_len={ds.skipped_len}, skipped_tok={ds.skipped_tok})",
        flush=True,
    )
    sampler = LengthBucketBatchSampler(ds.lengths, batch_size=batch_size, shuffle=False, drop_last=False)
    collate = functools.partial(collate_whistle, pad_id=tuned_cfg.pad)

    order_batches = list(sampler)
    scored: dict[int, float] = {}

    # Resume Stage 1 from partial checkpoint if present (power-loss-safe)
    if partial_path.exists() and max_clips == 0:
        bad = 0
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                idx = int(rec["idx"])
                if 0 <= idx < len(ds):
                    scored[idx] = float(rec["ce"])
            except (json.JSONDecodeError, KeyError, ValueError):
                bad += 1
        print(
            f"[Stage 1 Resume] Loaded {len(scored):,}/{len(ds):,} partial scores from {partial_path} (bad={bad})",
            flush=True,
        )

    pending_batches = [b for b in order_batches if any(idx not in scored for idx in b)]
    t0 = time.perf_counter()
    print(
        f"[Stage 1] Scoring {len(ds) - len(scored):,} remaining clips in {len(pending_batches):,} batches (bs={batch_size})...",
        flush=True,
    )

    if pending_batches:
        loader = DataLoader(ds, batch_sampler=pending_batches, num_workers=workers, pin_memory=True, collate_fn=collate)
        pending_write: list[tuple[int, float]] = []
        done_here = 0

        with eval_quant_cache(model):
            emb_table = model._embedding_table(quant=True)
            with partial_path.open("a", encoding="utf-8") as f_part:
                for bi, (batch, idx_list) in enumerate(zip(loader, pending_batches)):
                    wav, wlen, tokens, _ = batch
                    wav = wav.to(device, non_blocking=True)
                    wlen = wlen.to(device, non_blocking=True)
                    tokens = tokens.to(device, non_blocking=True)

                    enc, frames = model.encode(wav, wlen, quant=True)
                    x = model.decode(tokens[:, :-1], enc, frames, quant=True, emb_table=emb_table)
                    logits = x.float() @ emb_table.float().t()
                    targets = tokens[:, 1:]
                    mask = (targets != tuned_cfg.pad).float()
                    mask[:, 0] = 0.0  # exclude lang tag
                    ce = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
                    ).reshape_as(targets)
                    per_clip_ce = (ce * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)

                    for idx, val in zip(idx_list, per_clip_ce.cpu().tolist()):
                        fval = round(float(val), 4)
                        scored[idx] = fval
                        pending_write.append((idx, fval))
                        done_here += 1

                    if (bi + 1) % 250 == 0 or (bi + 1) == len(pending_batches):
                        for idx, fval in pending_write:
                            f_part.write(json.dumps({"idx": idx, "ce": fval}) + "\n")
                        pending_write.clear()
                        f_part.flush()
                        os.fsync(f_part.fileno())
                        el = max(1e-6, time.perf_counter() - t0)
                        print(
                            f"  [Stage 1] {len(scored):,}/{len(ds):,} clips "
                            f"({done_here/el:,.1f} clips/s, {el/60:.1f}m)",
                            flush=True,
                        )
        del emb_table

    assert len(scored) == len(ds), f"Stage 1 scored {len(scored)} != dataset size {len(ds)}!"

    # Free GPU memory before Stage 2 loads large-v3-turbo
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Write aligned scored manifest (NOTE: WhistleDataset.items stores (wav_path, ids, text, nframes))
    out_rows = []
    tmp = scores_out.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i, (ap, _ids, text, nframes) in enumerate(ds.items):
            try:
                rel = str(Path(ap).relative_to(DATA_ROOT)).replace("\\", "/")
            except ValueError:
                rel = str(ap)
            rec = {
                "idx": i,
                "audio": rel,
                "text": text,
                "language": "pt",
                "dur": round(nframes / float(SAMPLE_RATE), 2),
                "ce": round(scored[i], 4),
                "is_yodas": "yodas" in rel.lower(),
            }
            out_rows.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(scores_out)
    meta_path.write_text(
        json.dumps(
            {
                "manifest": str(train_manifest),
                "manifest_rows": expected_manifest_rows,
                "n_rows": len(out_rows),
                "skipped_len": ds.skipped_len,
                "skipped_tok": ds.skipped_tok,
                "max_clips": max_clips,
                "ckpt": str(ckpt_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if partial_path.exists():
        try:
            partial_path.unlink()
        except OSError:
            pass
    print(f"[Stage 1] Saved {len(out_rows):,} clip scores -> {scores_out}", flush=True)
    _print_quantiles(out_rows)
    return out_rows


def resolve_yodas_duplicate_paths(
    scored_rows: list[dict], ce_threshold: float
) -> tuple[dict[int, str], dict]:
    """Deduplicate YODAS rows sharing the exact same WAV file (blocker 1C-A fix!).

    Background: `prepare_data_v4.py:169` had a shard-index collision that caused ~2,522
    `yodas_ast_v4` WAV paths to appear twice in `train_v4.jsonl`, of which ~2,435 pairs
    have completely different transcripts (median WER = 1.0). Only one twin can match
    the WAV on disk.

    Policy:
      - Gold datasets (`fleurs_train` x3 intentional upsampling) are untouched.
      - Within YODAS, group rows by `audio` path.
      - Exact-text duplicates: keep the first row, drop extras (`dup_path_exact`).
      - Conflicting-text duplicates: keep ONLY the single lowest-CE row, drop all others
        (`dup_path_conflict`). Also report Stage 1's free ground-truth recall on the
        losing twins!
    """
    by_audio: dict[str, list[dict]] = defaultdict(list)
    for r in scored_rows:
        if r["is_yodas"]:
            by_audio[r["audio"]].append(r)

    dup_drops: dict[int, str] = {}
    n_conflict_groups = 0
    n_exact_groups = 0
    win_ces: list[float] = []
    lose_ces: list[float] = []

    for _audio, grp in by_audio.items():
        if len(grp) <= 1:
            continue
        distinct_texts = {NORM(r["text"]).strip() for r in grp}
        if len(distinct_texts) == 1:
            n_exact_groups += 1
            for r in grp[1:]:
                dup_drops[r["idx"]] = "dup_path_exact"
        else:
            n_conflict_groups += 1
            grp_sorted = sorted(grp, key=lambda r: (r["ce"], r["idx"]))
            winner = grp_sorted[0]
            win_ces.append(float(winner["ce"]))
            for loser in grp_sorted[1:]:
                dup_drops[loser["idx"]] = "dup_path_conflict"
                lose_ces.append(float(loser["ce"]))

    recall_at_thresh = (
        float(np.mean([c >= ce_threshold for c in lose_ces])) if lose_ces else 0.0
    )
    dup_stats = {
        "yodas_dup_exact_groups": n_exact_groups,
        "yodas_dup_conflict_groups": n_conflict_groups,
        "yodas_dup_dropped_exact": sum(1 for v in dup_drops.values() if v == "dup_path_exact"),
        "yodas_dup_dropped_conflict": sum(1 for v in dup_drops.values() if v == "dup_path_conflict"),
        "conflict_winner_median_ce": round(float(np.median(win_ces)), 4) if win_ces else None,
        "conflict_loser_median_ce": round(float(np.median(lose_ces)), 4) if lose_ces else None,
        "stage1_recall_on_conflict_losers_at_ce_threshold": round(recall_at_thresh, 4),
    }
    print(f"[Stage 1.5 Dedupe] {json.dumps(dup_stats, indent=2)}", flush=True)
    return dup_drops, dup_stats


@torch.no_grad()
def score_text_from_enc(
    model,
    emb_table: torch.Tensor,
    tokenizer,
    cfg,
    enc: torch.Tensor,
    frames: torch.Tensor,
    text: str,
    device: torch.device,
) -> float:
    """Compute teacher-forced CE for `text` given pre-computed encoder features `(enc, frames)`."""
    ids = tokenizer.encode(text)
    if not ids or len(ids) > (cfg.max_tokens - 2):
        return 99.0
    seq = torch.tensor([[cfg.bos, cfg.tag("pt"), *ids, cfg.eos]], dtype=torch.long, device=device)
    x = model.decode(seq[:, :-1], enc, frames, quant=True, emb_table=emb_table)
    logits = x.float() @ emb_table.float().t()
    tgt = seq[:, 1:]
    mask = (tgt != cfg.pad).float()
    mask[:, 0] = 0.0
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").reshape_as(tgt)
    return float(((ce * mask).sum() / torch.clamp(mask.sum(), min=1.0)).item())


def _pad_wav_for_whistle(wav: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Match collate_whistle's exact 1280-aligned + 1600-sample margin padding."""
    w = wav[: MAX_SECONDS * SAMPLE_RATE]
    n = len(w)
    padded_w = min(MAX_SECONDS * SAMPLE_RATE, ((n + 1600 + 1279) // 1280) * 1280)
    wav_t = torch.zeros((1, padded_w), dtype=torch.float32)
    wav_t[0, :n] = torch.from_numpy(w)
    wlen_t = torch.tensor([n], dtype=torch.int32)
    return wav_t.to(device), wlen_t.to(device)


def stage2_teacher_clean(
    scored_rows: list[dict],
    ckpt_path: Path,
    teacher_cache: Path,
    out_manifest: Path,
    stats_out: Path,
    device: torch.device,
    ce_threshold: float = 1.15,
    max_teacher_clips: int = 12000,
) -> None:
    """Deduplicate colliding YODAS WAV paths, then run large-v3-turbo ONLY on highest-CE survivors."""
    ensure_cuda_dlls()
    from faster_whisper import WhisperModel

    # Step 1.5: Resolve YODAS duplicate-path collisions BEFORE selecting Stage 2 targets!
    dup_drops, dup_stats = resolve_yodas_duplicate_paths(scored_rows, ce_threshold)
    row_by_idx = {r["idx"]: r for r in scored_rows}

    yodas_bad = [
        r for r in scored_rows
        if r["is_yodas"] and r["idx"] not in dup_drops and r["ce"] >= ce_threshold
    ]
    yodas_bad.sort(key=lambda r: r["ce"], reverse=True)
    targets = yodas_bad[:max_teacher_clips]
    target_ids = {r["idx"] for r in targets}
    print(
        f"[Stage 2] Surviving YODAS clips with CE >= {ce_threshold}: {len(yodas_bad):,} "
        f"-> running large-v3-turbo on top {len(targets):,} worst clips",
        flush=True,
    )

    # Load existing teacher decisions for power-loss-safe auto-resume (with audio-path verification!)
    done_map: dict[int, dict] = {}
    if teacher_cache.exists():
        bad_lines, audio_mismatch = 0, 0
        for line in teacher_cache.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                idx = int(rec["idx"])
                row = row_by_idx.get(idx)
                if row is None:
                    audio_mismatch += 1
                    continue
                if "audio" in rec and rec["audio"] != row["audio"]:
                    audio_mismatch += 1
                    continue
                done_map[idx] = rec
            except (json.JSONDecodeError, KeyError, ValueError):
                bad_lines += 1
        print(
            f"[Stage 2 Resume] Loaded {len(done_map):,} verified cached decisions "
            f"(bad_lines={bad_lines}, audio_mismatch={audio_mismatch})",
            flush=True,
        )

    todo = [r for r in targets if r["idx"] not in done_map]
    if todo:
        teacher = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8")
        student, tokenizer, cfg = build_model_and_tok(ckpt_path, device)
        t0 = time.perf_counter()

        with torch.no_grad(), eval_quant_cache(student):
            emb_table = student._embedding_table(quant=True)
            with teacher_cache.open("a", encoding="utf-8") as f_out:
                for k, r in enumerate(todo, 1):
                    ap = DATA_ROOT / r["audio"]
                    if not ap.exists():
                        rec = {
                            "idx": r["idx"],
                            "audio": r["audio"],
                            "action": "drop",
                            "drop_reason": "missing_file",
                        }
                        done_map[r["idx"]] = rec
                        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        continue

                    wav = _read_wav_fast(str(ap))
                    segs_iter, _ = teacher.transcribe(
                        wav, language="pt", beam_size=1, vad_filter=False, condition_on_previous_text=False
                    )
                    segs = list(segs_iter)
                    t_text = " ".join(s.text.strip() for s in segs).strip()
                    avg_no_speech = float(np.mean([s.no_speech_prob for s in segs])) if segs else 1.0
                    avg_logprob = float(np.mean([s.avg_logprob for s in segs])) if segs else -9.9

                    rn, tn = NORM(r["text"]).strip(), NORM(t_text).strip()
                    wer = float(jiwer.wer(rn, tn)) if (rn and tn) else 1.0
                    halluc = is_likely_hallucination(t_text)

                    # Encode audio ONCE with exact training padding and score BOTH orig & teacher apples-to-apples!
                    wav_t, wlen_t = _pad_wav_for_whistle(wav, device)
                    enc, frames = student.encode(wav_t, wlen_t, quant=True)
                    ce_orig_s = score_text_from_enc(student, emb_table, tokenizer, cfg, enc, frames, r["text"], device)
                    ce_teac = (
                        score_text_from_enc(student, emb_table, tokenizer, cfg, enc, frames, t_text, device)
                        if (tn and not halluc)
                        else 99.0
                    )

                    # Word-length / speaking-rate guard against short-span omission bias (Claude fix #7):
                    # Allow repair if word ratio is within [0.65, 1.50], OR (for severely misaligned
                    # ce_orig_s >= 2.2) if teacher's speaking rate is sane (1.0 - 5.5 words/sec).
                    n_orig_w = max(1, len(rn.split()))
                    n_teac_w = len(tn.split())
                    w_ratio = float(n_teac_w) / float(n_orig_w)
                    teac_wps = float(n_teac_w) / max(0.5, float(r.get("dur", 1.0)))
                    len_ok = (0.65 <= w_ratio <= 1.50) or (ce_orig_s >= 2.20 and 1.0 <= teac_wps <= 5.5)

                    # Conservative decision rule (Claude fixes #6 & #7):
                    # 1. REPAIR: non-hallucinated teacher (>=2 words, wer>0.10, length/rate sane)
                    #            lowers student CE by >0.35 and below 1.50.
                    # 2. DROP:   large disagreement (wer>0.45) + high orig CE (>=1.50) + corroborating
                    #            evidence that the original is truly bad (not just a teacher miss on
                    #            hard accented speech!).
                    # 3. KEEP:   retain original transcript.
                    drop_reason = ""
                    if (
                        not halluc
                        and tn
                        and n_teac_w >= 2
                        and len_ok
                        and wer > 0.10
                        and ce_teac < (ce_orig_s - 0.35)
                        and ce_teac < 1.50
                    ):
                        action = "repair"
                    elif wer > 0.45 and ce_orig_s >= 1.50 and (
                        halluc or not tn or ce_teac < ce_orig_s or avg_no_speech > 0.60
                    ):
                        action = "drop"
                        if not tn or avg_no_speech > 0.60:
                            drop_reason = "no_speech_or_empty"
                        elif halluc:
                            drop_reason = "teacher_halluc_on_high_ce"
                        else:
                            drop_reason = "toxic_high_ce_mismatch"
                    else:
                        action = "keep"

                    rec = {
                        "idx": r["idx"],
                        "audio": r["audio"],
                        "action": action,
                        "drop_reason": drop_reason,
                        "ce_stage1": float(r["ce"]),
                        "ce_orig": round(ce_orig_s, 4),
                        "ce_teac": round(ce_teac, 4),
                        "wer": round(wer, 4),
                        "w_ratio": round(w_ratio, 3),
                        "halluc": halluc,
                        "no_speech": round(avg_no_speech, 3),
                        "avg_logprob": round(avg_logprob, 3),
                        "orig_text": r["text"] if action != "keep" else "",
                        "teacher_text": t_text if action != "keep" else "",
                    }
                    done_map[r["idx"]] = rec
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if k % 100 == 0 or k == len(todo):
                        f_out.flush()
                        os.fsync(f_out.fileno())
                        el = max(1e-6, time.perf_counter() - t0)
                        print(f"  [Stage 2] {k:,}/{len(todo):,} ({k/el:.2f} clips/s, {el/60:.1f}m)", flush=True)

    # Assemble clean + deduplicated + teacher-repaired manifest (preserving audio, text, language)
    n_kept_gold, n_kept_yodas, n_repaired, n_dropped_teacher, n_dropped_dup, n_halluc_blocked = 0, 0, 0, 0, 0, 0
    drop_reasons: Counter = Counter()
    ce_deltas: list[float] = []

    tmp_m = out_manifest.with_suffix(".jsonl.tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for r in scored_rows:
            lang = r.get("language", "pt")
            if not r["is_yodas"]:
                n_kept_gold += 1
                f.write(json.dumps({"audio": r["audio"], "text": r["text"], "language": lang}, ensure_ascii=False) + "\n")
                continue
            if r["idx"] in dup_drops:
                n_dropped_dup += 1
                drop_reasons[dup_drops[r["idx"]]] += 1
                continue
            dec = done_map.get(r["idx"]) if r["idx"] in target_ids else None
            if dec is None:
                n_kept_yodas += 1
                f.write(json.dumps({"audio": r["audio"], "text": r["text"], "language": lang}, ensure_ascii=False) + "\n")
            else:
                if "ce_stage1" in dec and "ce_orig" in dec:
                    ce_deltas.append(abs(float(dec["ce_stage1"]) - float(dec["ce_orig"])))
                if dec["action"] == "repair":
                    n_repaired += 1
                    f.write(
                        json.dumps({"audio": r["audio"], "text": dec["teacher_text"], "language": lang}, ensure_ascii=False)
                        + "\n"
                    )
                elif dec["action"] == "drop":
                    n_dropped_teacher += 1
                    drop_reasons[dec.get("drop_reason") or "teacher_drop"] += 1
                    if dec.get("halluc"):
                        n_halluc_blocked += 1
                else:
                    n_kept_yodas += 1
                    if dec.get("halluc"):
                        n_halluc_blocked += 1
                    f.write(json.dumps({"audio": r["audio"], "text": r["text"], "language": lang}, ensure_ascii=False) + "\n")
    tmp_m.replace(out_manifest)

    stats = {
        "total_input": len(scored_rows),
        "kept_gold_non_yodas": n_kept_gold,
        "kept_yodas_orig": n_kept_yodas,
        "repaired_by_teacher": n_repaired,
        "dropped_dup_path": n_dropped_dup,
        "dropped_teacher_toxic": n_dropped_teacher,
        "drop_reasons": dict(drop_reasons),
        "hallucinations_blocked": n_halluc_blocked,
        "total_output": n_kept_gold + n_kept_yodas + n_repaired,
        "ce_threshold": ce_threshold,
        "max_teacher_clips": max_teacher_clips,
        "teacher_targets_checked": sum(1 for i in target_ids if i in done_map),
        "stage1_vs_stage2_ce_median_abs_diff": round(float(np.median(ce_deltas)), 4) if ce_deltas else None,
        "dedupe_diagnostics": dup_stats,
    }
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\n[Phase 1C Clean Done] {json.dumps(stats, indent=2)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=str(ROOT / "runs" / "v9_wer_grpo" / "best_wer_ema.pt"))
    p.add_argument("--train", type=str, default=str(DATA_ROOT / "train_v4.jsonl"))
    p.add_argument("--scores", type=str, default=str(DATA_ROOT / "train_v4_v9scores.jsonl"))
    p.add_argument("--teacher-cache", type=str, default=str(DATA_ROOT / "train_v4_teacher_cache.jsonl"))
    p.add_argument("--out-manifest", type=str, default=str(DATA_ROOT / "train_v5_clean.jsonl"))
    p.add_argument("--stats-out", type=str, default=str(ROOT / "results" / "phase1c_clean_stats.json"))
    p.add_argument("--ce-threshold", type=float, default=1.15)
    p.add_argument("--max-teacher-clips", type=int, default=12000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-clips", type=int, default=0, help="Debug/smoke-test cap (forces separate smoke path & stage1-only)")
    p.add_argument("--stage1-only", action="store_true")
    args = p.parse_args()

    scores_path = Path(args.scores)
    stage1_only = bool(args.stage1_only)
    if args.max_clips > 0:
        # Blocker 1C-B guard: never allow a smoke run to overwrite default full-corpus scores!
        scores_path = scores_path.with_suffix(f".smoke{args.max_clips}.jsonl")
        stage1_only = True
        print(f"[Smoke Guard] --max-clips={args.max_clips} -> writing to {scores_path} and forcing --stage1-only", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scored_rows = stage1_score_all(
        Path(args.train),
        scores_path,
        Path(args.ckpt),
        device,
        batch_size=args.batch_size,
        workers=args.workers,
        max_clips=args.max_clips,
    )
    if not stage1_only:
        stage2_teacher_clean(
            scored_rows,
            Path(args.ckpt),
            Path(args.teacher_cache),
            Path(args.out_manifest),
            Path(args.stats_out),
            device,
            ce_threshold=args.ce_threshold,
            max_teacher_clips=args.max_teacher_clips,
        )


if __name__ == "__main__":
    main()
