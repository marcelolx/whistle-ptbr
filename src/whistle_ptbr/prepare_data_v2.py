"""Prepare expanded ~145h commercial-safe Brazilian Portuguese corpus for whistle-ptbr v2.

Reuses already-prepared local WAVs from v1 (FLEURS train 10h, CETUC 8h, CV17 train 10h,
MLS 6h) and adds:
1. `espnet/yodas-granary` (CC-BY 3.0): ~85 hours of real-world 16 kHz cased & punctuated
   Brazilian Portuguese YouTube/web speech across `data/pt000/asr_only` and `data/pt100/asr_only`.
2. `fsicoli/common_voice_22_0` (CC0 1.0): additional validated PT `train` clips (~15+ new hours
   beyond CV17, strictly deduplicated against `cv_test.jsonl` and existing CV17 clips!).
3. `facebook/multilingual_librispeech` (`portuguese`, CC-BY 4.0): expand from 6h -> ~18h total.

Strict hygiene:
- Commercial-safe licenses ONLY (CC-BY 3.0 / CC-BY 4.0 / CC0 1.0 / MIT).
- Zero test leakage: excludes any clip whose normalized transcript appears in `fleurs_test.jsonl`,
  `cv_test.jsonl`, or `val.jsonl`.
- Filters out ultra-short (< 1.2s), ultra-long (> 22s), empty, or noisy/non-PT transcripts.
- Writes `data/train_v2.jsonl` (never overwrites `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf
import soxr
from datasets import load_dataset
from huggingface_hub import HfApi
from whisper_normalizer.basic import BasicTextNormalizer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
WAV_DIR = DATA_DIR / "wavs"
TARGET_SR = 16000
NORM = BasicTextNormalizer()

# Reject clips containing CJK/Cyrillic/Arabic or excessive non-Latin junk
_BAD_TEXT_RE = re.compile(r"[^\x00-\x7FáàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇªº°§€£¥—–…«»“”‘’]")


def save_pcm16_wav(path: Path, audio: np.ndarray, sr: int) -> float:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != TARGET_SR:
        audio = soxr.resample(audio, sr, TARGET_SR, quality="HQ").astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1.0:
        audio = audio / peak
    pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())
    return len(pcm) / float(TARGET_SR)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text


def is_good_pt_text(text: str, dur: float) -> bool:
    if not text or len(text) < 4:
        return False
    if _BAD_TEXT_RE.search(text):
        return False
    # Reasonable speaking rate: 2 to 28 chars/sec
    cps = len(text) / max(0.5, dur)
    if cps < 2.0 or cps > 28.0:
        return False
    # Reject repetitive hallucinations like "a a a a a a"
    words = text.lower().split()
    if len(words) >= 6 and len(set(words)) <= 2:
        return False
    return True


def load_blocked_texts() -> set[str]:
    blocked: set[str] = set()
    for fname in ("val.jsonl", "fleurs_test.jsonl", "cv_test.jsonl"):
        p = DATA_DIR / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                n = NORM(r.get("text", "")).strip()
                if n:
                    blocked.add(n)
    return blocked


def pull_yodas_granary(
    target_hours: float,
    blocked: set[str],
    out_rows: list[dict],
) -> tuple[int, float]:
    out_dir = WAV_DIR / "yodas_granary"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = DATA_DIR / "yodas_granary.jsonl"
    if cache_manifest.exists():
        rows = [json.loads(l) for l in cache_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        hrs = sum(r.get("duration", 0.0) for r in rows) / 3600.0
        if hrs >= target_hours * 0.95:
            print(f"[YODAS-Granary] Reusing cached {len(rows)} clips ({hrs:.2f}h)", flush=True)
            out_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in rows)
            return len(rows), hrs

    api = HfApi()
    # Interleave pt100 (huge diverse Brazilian YT) and pt000 shards
    shards_100 = [it.path for it in api.list_repo_tree("espnet/yodas-granary", path_in_repo="data/pt100/asr_only", repo_type="dataset") if it.path.endswith(".parquet")]
    shards_000 = [it.path for it in api.list_repo_tree("espnet/yodas-granary", path_in_repo="data/pt000/asr_only", repo_type="dataset") if it.path.endswith(".parquet")]
    shards_100.sort()
    shards_000.sort()
    # Interleave to get broad speaker/channel diversity
    shards: list[str] = []
    for i in range(max(len(shards_100), len(shards_000))):
        if i < len(shards_100):
            shards.append(shards_100[i])
        if i < len(shards_000):
            shards.append(shards_000[i])

    print(f"[YODAS-Granary] Found {len(shards)} PT parquet shards. Targeting {target_hours:.1f}h...", flush=True)
    target_sec = target_hours * 3600.0
    collected: list[dict] = []
    total_sec = 0.0
    idx = 0
    seen_utt: set[str] = set()
    t0 = time.time()

    # Load any partial progress if resuming
    if cache_manifest.exists():
        for line in cache_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                collected.append(r)
                total_sec += float(r.get("duration", 0.0))
                seen_utt.add(r.get("utt_id", ""))
                idx += 1
        print(f"  Resuming YODAS-Granary from {len(collected)} clips ({total_sec/3600:.2f}h)", flush=True)

    with cache_manifest.open("a", encoding="utf-8") as mf:
        for s_i, shard_path in enumerate(shards):
            if total_sec >= target_sec:
                break
            url = f"https://huggingface.co/datasets/espnet/yodas-granary/resolve/main/{shard_path}"
            try:
                ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
                shard_clips = 0
                for ex in ds:
                    if total_sec >= target_sec:
                        break
                    utt_id = str(ex.get("utt_id") or "")
                    if utt_id and utt_id in seen_utt:
                        continue
                    text = clean_text(ex.get("text") or "")
                    audio_obj = ex.get("audio")
                    if not audio_obj or "array" not in audio_obj:
                        continue
                    arr = audio_obj["array"]
                    sr = int(audio_obj["sampling_rate"])
                    dur = len(arr) / float(sr)
                    if dur < 1.5 or dur > 20.0:
                        continue
                    if not is_good_pt_text(text, dur):
                        continue
                    norm_t = NORM(text).strip()
                    if not norm_t or norm_t in blocked:
                        continue
                    wav_name = f"yg_{idx:06d}.wav"
                    rel_path = f"wavs/yodas_granary/{wav_name}"
                    actual_dur = save_pcm16_wav(DATA_DIR / rel_path, arr, sr)
                    rec = {"audio": rel_path, "text": text, "language": "pt", "duration": round(actual_dur, 3), "utt_id": utt_id}
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    collected.append(rec)
                    if utt_id:
                        seen_utt.add(utt_id)
                    total_sec += actual_dur
                    idx += 1
                    shard_clips += 1
                mf.flush()
                if (s_i + 1) % 5 == 0 or total_sec >= target_sec:
                    print(
                        f"  [YODAS] shard {s_i + 1}/{len(shards)} ({shard_path}) | "
                        f"clips={len(collected)} | hours={total_sec/3600:.2f}/{target_hours:.1f}h | "
                        f"elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
            except Exception as e:
                print(f"  [YODAS] Warning on shard {shard_path}: {str(e)[:120]} (continuing)", flush=True)
                continue

    out_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in collected)
    return len(collected), total_sec / 3600.0


def pull_common_voice_22_extra(
    target_hours: float,
    blocked: set[str],
    existing_cv_norms: set[str],
    out_rows: list[dict],
) -> tuple[int, float]:
    """Pull additional CC0 clips from Common Voice 22 PT train + other (excluding test & existing CV17)."""
    out_dir = WAV_DIR / "cv22_train"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = DATA_DIR / "cv22_extra.jsonl"
    if cache_manifest.exists():
        rows = [json.loads(l) for l in cache_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        hrs = sum(r.get("duration", 0.0) for r in rows) / 3600.0
        if hrs >= target_hours * 0.9:
            print(f"[CV22] Reusing cached {len(rows)} clips ({hrs:.2f}h)", flush=True)
            out_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in rows)
            return len(rows), hrs

    print(f"[CV22] Streaming fsicoli/common_voice_22_0 (pt train) for up to {target_hours:.1f}h new clips...", flush=True)
    target_sec = target_hours * 3600.0
    collected: list[dict] = []
    total_sec = 0.0
    idx = 0
    seen_texts = set(existing_cv_norms)
    t0 = time.time()

    with cache_manifest.open("w", encoding="utf-8") as mf:
        for split_name in ("train", "other"):
            if total_sec >= target_sec:
                break
            try:
                ds = load_dataset("fsicoli/common_voice_22_0", "pt", split=split_name, streaming=True, trust_remote_code=True)
                for ex in ds:
                    if total_sec >= target_sec:
                        break
                    text = clean_text(ex.get("sentence") or "")
                    norm_t = NORM(text).strip()
                    if not norm_t or norm_t in blocked or norm_t in seen_texts:
                        continue
                    audio_obj = ex.get("audio")
                    if not audio_obj or "array" not in audio_obj:
                        continue
                    arr = audio_obj["array"]
                    sr = int(audio_obj["sampling_rate"])
                    dur = len(arr) / float(sr)
                    if dur < 1.2 or dur > 20.0 or not is_good_pt_text(text, dur):
                        continue
                    wav_name = f"cv22_{idx:06d}.wav"
                    rel_path = f"wavs/cv22_train/{wav_name}"
                    actual_dur = save_pcm16_wav(DATA_DIR / rel_path, arr, sr)
                    rec = {"audio": rel_path, "text": text, "language": "pt", "duration": round(actual_dur, 3)}
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    collected.append(rec)
                    seen_texts.add(norm_t)
                    total_sec += actual_dur
                    idx += 1
                    if idx % 2000 == 0:
                        mf.flush()
                        print(f"  [CV22:{split_name}] clips={idx} hours={total_sec/3600:.2f}/{target_hours:.1f}h ({(time.time()-t0)/60:.1f}m)", flush=True)
            except Exception as e:
                print(f"  [CV22:{split_name}] Stopped/warn: {str(e)[:120]}", flush=True)

    out_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in collected)
    print(f"[CV22] Done: {len(collected)} new clips ({total_sec/3600:.2f}h)", flush=True)
    return len(collected), total_sec / 3600.0


def pull_mls_extra(
    target_extra_hours: float,
    blocked: set[str],
    existing_mls_count: int,
    out_rows: list[dict],
) -> tuple[int, float]:
    """Pull additional clean Portuguese audiobook hours from MLS PT (parquet shards 1..5)."""
    out_dir = WAV_DIR / "mls_extra"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = DATA_DIR / "mls_extra.jsonl"
    if cache_manifest.exists():
        rows = [json.loads(l) for l in cache_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        hrs = sum(r.get("duration", 0.0) for r in rows) / 3600.0
        if hrs >= target_extra_hours * 0.9:
            print(f"[MLS-extra] Reusing cached {len(rows)} clips ({hrs:.2f}h)", flush=True)
            out_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in rows)
            return len(rows), hrs

    print(f"[MLS-extra] Pulling {target_extra_hours:.1f}h from MLS PT shards 1..5...", flush=True)
    target_sec = target_extra_hours * 3600.0
    collected: list[dict] = []
    total_sec = 0.0
    idx = 0
    t0 = time.time()

    with cache_manifest.open("w", encoding="utf-8") as mf:
        for shard_idx in range(1, 6):
            if total_sec >= target_sec:
                break
            url = f"https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/main/portuguese/train-{shard_idx:05d}-of-00006.parquet"
            try:
                ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
                for ex in ds:
                    if total_sec >= target_sec:
                        break
                    text = clean_text(ex.get("transcript") or ex.get("text") or "")
                    norm_t = NORM(text).strip()
                    if not norm_t or norm_t in blocked:
                        continue
                    audio_obj = ex.get("audio")
                    if not audio_obj or "array" not in audio_obj:
                        continue
                    arr = audio_obj["array"]
                    sr = int(audio_obj["sampling_rate"])
                    dur = len(arr) / float(sr)
                    if dur < 1.5 or dur > 22.0 or not is_good_pt_text(text, dur):
                        continue
                    wav_name = f"mls_ex_{idx:06d}.wav"
                    rel_path = f"wavs/mls_extra/{wav_name}"
                    actual_dur = save_pcm16_wav(DATA_DIR / rel_path, arr, sr)
                    rec = {"audio": rel_path, "text": text, "language": "pt", "duration": round(actual_dur, 3)}
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    collected.append(rec)
                    total_sec += actual_dur
                    idx += 1
                    if idx % 1000 == 0:
                        mf.flush()
                        print(f"  [MLS-extra] shard {shard_idx} clips={idx} hours={total_sec/3600:.2f}/{target_extra_hours:.1f}h ({(time.time()-t0)/60:.1f}m)", flush=True)
            except Exception as e:
                print(f"  [MLS-extra] Warning shard {shard_idx}: {str(e)[:120]}", flush=True)

    out_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in collected)
    print(f"[MLS-extra] Done: {len(collected)} clips ({total_sec/3600:.2f}h)", flush=True)
    return len(collected), total_sec / 3600.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ~145h PT-BR v2 training corpus.")
    parser.add_argument("--yodas-hours", type=float, default=85.0)
    parser.add_argument("--cv22-hours", type=float, default=15.0)
    parser.add_argument("--mls-extra-hours", type=float, default=12.0)
    args = parser.parse_args()

    blocked = load_blocked_texts()
    print(f"[Hygiene] Loaded {len(blocked)} held-out val/test normalized texts to block any leakage.", flush=True)

    # 1. Start from all existing v1 clips (34.01h: FLEURS 10h + CV17 10h + CETUC 8h + MLS 6h)
    v1_rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_cv_norms = {NORM(r["text"]).strip() for r in v1_rows if "cv_train" in r["audio"]}
    existing_mls_count = sum(1 for r in v1_rows if "mls_train" in r["audio"])
    print(f"[Base v1] Loaded {len(v1_rows)} existing clips (34.01h) | CV17 norms={len(existing_cv_norms)}", flush=True)

    all_rows = list(v1_rows)
    n_yg, h_yg = pull_yodas_granary(args.yodas_hours, blocked, all_rows)
    n_cv22, h_cv22 = pull_common_voice_22_extra(args.cv22_hours, blocked, existing_cv_norms, all_rows)
    n_mls, h_mls = pull_mls_extra(args.mls_extra_hours, blocked, existing_mls_count, all_rows)

    out_path = DATA_DIR / "train_v2.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps({"audio": r["audio"], "text": r["text"], "language": "pt"}, ensure_ascii=False) + "\n")

    total_h = 34.01 + h_yg + h_cv22 + h_mls
    print(
        f"\n[DONE] Wrote {out_path}: {len(all_rows):,} clips (~{total_h:.2f} hours)\n"
        f"  v1 base (FLEURS 10h + CV17 10h + CETUC 8h + MLS 6h): {len(v1_rows):,} clips (34.01h)\n"
        f"  YODAS-Granary PT (CC-BY 3.0): {n_yg:,} clips ({h_yg:.2f}h)\n"
        f"  CommonVoice 22 extra (CC0 1.0): {n_cv22:,} clips ({h_cv22:.2f}h)\n"
        f"  MLS PT extra (CC-BY 4.0): {n_mls:,} clips ({h_mls:.2f}h)",
        flush=True,
    )


if __name__ == "__main__":
    main()
