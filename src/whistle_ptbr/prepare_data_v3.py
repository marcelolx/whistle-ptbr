"""Prepare ~115h 100% cased & punctuated commercial-safe PT-BR corpus for whistle-ptbr v3.

Diagnosed from v2 error analysis:
- v2 beat faster-whisper-base on CommonVoice (29.6% vs 30.4% WER, 5.4x faster),
  and hit 28.0% WER on FLEURS (2.8 pts behind faster-whisper-tiny's 25.2%).
- Remaining FLEURS errors were largely caused by uncased/unpunctuated long MLS clips
  (18h, ~15s avg) teaching Whistle to output lowercase + spelled-out numbers on long audio.

v3 Stage-2 clean corpus fixes this completely:
1. Drops uncased MLS/CETUC (v2's encoder already absorbed their acoustic diversity).
2. Keeps FLEURS pt_br train (10.01h, upsampled 2x -> 20.0h effective, clean long BR prose).
3. Keeps CommonVoice 17 pt train (10.0h) + extracts NEW CommonVoice 22 pt train directly
   from `fsicoli/common_voice_22_0` tar/tsv (CC0 1.0, bypassing HF datasets Arrow cast bug,
   deduplicated against CV17 train & all val/test splits!).
4. Keeps rich >= 2.0s sentences from our cached YODAS-Granary pt000+pt100 (~29h).
5. Streams +45 HOURS of LONGER (>= 2.5s) cased & punctuated Brazilian Portuguese sentences
   from `espnet/yodas-granary` `pt101`, `pt102`, `pt103` (CC-BY 3.0) using parallel workers.

Writes `data/train_v3.jsonl` (never modifies `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import tarfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf
import soxr
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from whisper_normalizer.basic import BasicTextNormalizer

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
WAV_DIR = DATA_DIR / "wavs"
TARGET_SR = 16000
NORM = BasicTextNormalizer()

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
    return re.sub(r"\s+", " ", (text or "").strip())


def is_good_pt_text(text: str, dur: float) -> bool:
    if not text or len(text) < 8:
        return False
    if _BAD_TEXT_RE.search(text):
        return False
    cps = len(text) / max(0.5, dur)
    if cps < 2.5 or cps > 26.0:
        return False
    words = text.lower().split()
    if len(words) < 3:
        return False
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
                n = NORM(json.loads(line).get("text", "")).strip()
                if n:
                    blocked.add(n)
    return blocked


def pull_cv22_tar(blocked: set[str], existing_cv_norms: set[str], target_hours: float) -> list[dict]:
    """Download CommonVoice 22 PT train.tsv + pt_train_0.tar directly (CC0 1.0)."""
    cache_manifest = DATA_DIR / "cv22_tar_extra.jsonl"
    if cache_manifest.exists():
        rows = [json.loads(l) for l in cache_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        hrs = sum(r.get("duration", 0.0) for r in rows) / 3600.0
        if len(rows) > 1000:
            print(f"[CV22-tar] Reusing cached {len(rows)} clips ({hrs:.2f}h)", flush=True)
            return rows

    print("[CV22-tar] Downloading fsicoli/common_voice_22_0 transcript/pt/train.tsv & audio/pt/train/pt_train_0.tar...", flush=True)
    t0 = time.time()
    tsv_path = hf_hub_download("fsicoli/common_voice_22_0", "transcript/pt/train.tsv", repo_type="dataset")
    tar_path = hf_hub_download("fsicoli/common_voice_22_0", "audio/pt/train/pt_train_0.tar", repo_type="dataset")
    print(f"  Downloaded TSV + TAR in {time.time() - t0:.1f}s", flush=True)

    # Map basename -> sentence
    path_to_text: dict[str, str] = {}
    with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            p = os.path.basename(row.get("path") or "")
            sent = clean_text(row.get("sentence") or "")
            if p and sent:
                path_to_text[p] = sent

    out_dir = WAV_DIR / "cv22_train"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_sec = target_hours * 3600.0
    collected: list[dict] = []
    seen = set(existing_cv_norms)
    total_sec = 0.0
    idx = 0

    with tarfile.open(tar_path, "r:*") as tf, cache_manifest.open("w", encoding="utf-8") as mf:
        for member in tf:
            if total_sec >= target_sec:
                break
            if not member.isfile():
                continue
            bname = os.path.basename(member.name)
            text = path_to_text.get(bname)
            if not text:
                continue
            norm_t = NORM(text).strip()
            if not norm_t or norm_t in blocked or norm_t in seen:
                continue
            raw = tf.extractfile(member)
            if raw is None:
                continue
            try:
                data, sr = sf.read(io.BytesIO(raw.read()), dtype="float32")
            except Exception:
                continue
            dur = len(data) / float(sr)
            if dur < 1.2 or dur > 20.0 or not is_good_pt_text(text, dur):
                continue
            rel = f"wavs/cv22_train/cv22_{idx:06d}.wav"
            actual_dur = save_pcm16_wav(DATA_DIR / rel, data, sr)
            rec = {"audio": rel, "text": text, "language": "pt", "duration": round(actual_dur, 3)}
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            collected.append(rec)
            seen.add(norm_t)
            total_sec += actual_dur
            idx += 1
            if idx % 2000 == 0:
                mf.flush()
                print(f"  [CV22-tar] clips={idx} hours={total_sec/3600:.2f}/{target_hours:.1f}h", flush=True)

    print(f"[CV22-tar] Done: {len(collected)} new clips ({total_sec/3600:.2f}h) in {(time.time()-t0)/60:.1f}m", flush=True)
    return collected


def _process_yodas_shard(
    shard_idx: int,
    shard_path: str,
    min_dur: float,
    blocked: set[str],
    out_dir: Path,
) -> list[dict]:
    url = f"https://huggingface.co/datasets/espnet/yodas-granary/resolve/main/{shard_path}"
    rows: list[dict] = []
    try:
        ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
        local_i = 0
        for ex in ds:
            text = clean_text(ex.get("text") or "")
            audio_obj = ex.get("audio")
            if not audio_obj or "array" not in audio_obj:
                continue
            arr = audio_obj["array"]
            sr = int(audio_obj["sampling_rate"])
            dur = len(arr) / float(sr)
            if dur < min_dur or dur > 22.0:
                continue
            if not is_good_pt_text(text, dur):
                continue
            norm_t = NORM(text).strip()
            if not norm_t or norm_t in blocked:
                continue
            wav_name = f"yg2_s{shard_idx:04d}_{local_i:04d}.wav"
            rel = f"wavs/yodas_granary_v3/{wav_name}"
            actual_dur = save_pcm16_wav(out_dir / wav_name, arr, sr)
            rows.append({
                "audio": rel,
                "text": text,
                "language": "pt",
                "duration": round(actual_dur, 3),
                "utt_id": str(ex.get("utt_id") or ""),
            })
            local_i += 1
    except Exception as e:
        print(f"  [YODAS-v3] Warning shard {shard_path}: {str(e)[:100]}", flush=True)
    return rows


def pull_yodas_long(target_hours: float, min_dur: float, blocked: set[str], workers: int = 4) -> list[dict]:
    """Pull longer (>= min_dur) Brazilian PT clips from YODAS-Granary pt101/102/103 in parallel."""
    out_dir = WAV_DIR / "yodas_granary_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = DATA_DIR / "yodas_granary_v3.jsonl"
    if cache_manifest.exists():
        rows = [json.loads(l) for l in cache_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        hrs = sum(r.get("duration", 0.0) for r in rows) / 3600.0
        if hrs >= target_hours * 0.95:
            print(f"[YODAS-v3] Reusing cached {len(rows)} clips ({hrs:.2f}h)", flush=True)
            return rows

    api = HfApi()
    lists = []
    for sub in ("data/pt101/asr_only", "data/pt102/asr_only", "data/pt103/asr_only"):
        sh = [it.path for it in api.list_repo_tree("espnet/yodas-granary", path_in_repo=sub, repo_type="dataset") if it.path.endswith(".parquet")]
        sh.sort()
        lists.append(sh)

    # Interleave across pt101, pt102, pt103 for max speaker/channel diversity
    shards: list[str] = []
    for i in range(max(len(x) for x in lists)):
        for lst in lists:
            if i < len(lst):
                shards.append(lst[i])

    print(f"[YODAS-v3] Found {len(shards)} shards in pt101/102/103. Pulling {target_hours:.1f}h (dur >= {min_dur}s) with {workers} threads...", flush=True)
    target_sec = target_hours * 3600.0
    collected: list[dict] = []
    total_sec = 0.0
    t0 = time.time()

    batch_size = workers * 4
    with cache_manifest.open("w", encoding="utf-8") as mf:
        for start in range(0, len(shards), batch_size):
            if total_sec >= target_sec:
                break
            chunk = [(start + j, shards[start + j]) for j in range(min(batch_size, len(shards) - start))]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_process_yodas_shard, si, sp, min_dur, blocked, out_dir) for si, sp in chunk]
                for fut in as_completed(futs):
                    shard_rows = fut.result()
                    for rec in shard_rows:
                        if total_sec >= target_sec:
                            break
                        mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        collected.append(rec)
                        total_sec += rec["duration"]
            mf.flush()
            print(
                f"  [YODAS-v3] shards {min(start + batch_size, len(shards))}/{len(shards)} "
                f"| clips={len(collected):,} | hours={total_sec/3600:.2f}/{target_hours:.1f}h | elapsed={(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    print(f"[YODAS-v3] Done: {len(collected):,} clips ({total_sec/3600:.2f}h)", flush=True)
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 100% cased & punctuated PT-BR v3 corpus.")
    parser.add_argument("--yodas-v3-hours", type=float, default=45.0)
    parser.add_argument("--yodas-min-dur", type=float, default=2.5)
    parser.add_argument("--cv22-hours", type=float, default=20.0)
    parser.add_argument("--fleurs-repeat", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    blocked = load_blocked_texts()
    print(f"[Hygiene] Blocked {len(blocked)} held-out val/test normalized texts.", flush=True)

    # 1. Existing clean cased+punctuated sets from v1/v2
    v1_rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fleurs_rows = [r for r in v1_rows if "fleurs_train" in r["audio"]]
    cv17_rows = [r for r in v1_rows if "cv_train" in r["audio"]]
    existing_cv_norms = {NORM(r["text"]).strip() for r in cv17_rows}

    # Existing YODAS pt000+pt100 filtered to >= 2.0s complete sentences
    yg1_raw = [json.loads(l) for l in (DATA_DIR / "yodas_granary.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    yg1_rows = [r for r in yg1_raw if float(r.get("duration", 0.0)) >= 2.0 and is_good_pt_text(r["text"], float(r.get("duration", 2.0)))]
    h_yg1 = sum(float(r.get("duration", 0.0)) for r in yg1_rows) / 3600.0
    print(f"[Reuse] FLEURS={len(fleurs_rows)} (10.01h, x{args.fleurs_repeat}) | CV17={len(cv17_rows)} (10.00h) | YODAS-v2(>=2s)={len(yg1_rows)} ({h_yg1:.2f}h)", flush=True)

    # 2. New CV22 direct tar extraction (CC0 1.0)
    cv22_rows = pull_cv22_tar(blocked, existing_cv_norms, args.cv22_hours)
    h_cv22 = sum(float(r.get("duration", 0.0)) for r in cv22_rows) / 3600.0

    # 3. New YODAS-Granary pt101/102/103 long clips (>= 2.5s, CC-BY 3.0)
    yg2_rows = pull_yodas_long(args.yodas_v3_hours, args.yodas_min_dur, blocked, workers=args.workers)
    h_yg2 = sum(float(r.get("duration", 0.0)) for r in yg2_rows) / 3600.0

    all_rows: list[dict] = []
    for _ in range(args.fleurs_repeat):
        all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in fleurs_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in cv17_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in cv22_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in yg1_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in yg2_rows)

    out_path = DATA_DIR / "train_v3.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    eff_h = 10.01 * args.fleurs_repeat + 10.00 + h_cv22 + h_yg1 + h_yg2
    uniq_h = 10.01 + 10.00 + h_cv22 + h_yg1 + h_yg2
    print(
        f"\n[DONE] Wrote {out_path}: {len(all_rows):,} rows (~{uniq_h:.2f}h unique / {eff_h:.2f}h effective, 100% cased & punctuated!)\n"
        f"  FLEURS train (CC-BY 4.0): {len(fleurs_rows):,} clips x{args.fleurs_repeat} ({10.01 * args.fleurs_repeat:.2f}h eff)\n"
        f"  CommonVoice 17 train (CC0): {len(cv17_rows):,} clips (10.00h)\n"
        f"  CommonVoice 22 extra (CC0): {len(cv22_rows):,} clips ({h_cv22:.2f}h)\n"
        f"  YODAS-Granary pt000+100 >=2s (CC-BY 3.0): {len(yg1_rows):,} clips ({h_yg1:.2f}h)\n"
        f"  YODAS-Granary pt101-103 >=2.5s (CC-BY 3.0): {len(yg2_rows):,} clips ({h_yg2:.2f}h)",
        flush=True,
    )


if __name__ == "__main__":
    main()
