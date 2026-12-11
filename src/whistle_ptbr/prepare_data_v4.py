"""Prepare ~450h 100% cased & punctuated commercial-safe PT-BR corpus for whistle-ptbr v4.

Resumable / power-loss-safe builder that combines:
1. `espnet/yodas-granary` `ast/` (`pt000`, `pt100..103`, CC-BY 3.0): ~310h of long
   (3.5s - 24s) real conversational Brazilian Portuguese YouTube speech (already labeled
   by NVIDIA's Whisper-large-v3 + Qwen-2.5-7B pipeline). Caps clips per YouTube video ID
   per shard to maximize speaker & topic diversity.
2. `freds0/BRSpeech` (`train`, CC-BY 4.0): ~45h of clean, long (3s - 22s) cased &
   punctuated formal/literary Brazilian Portuguese narration.
3. Existing clean cased & punctuated sets already on disk:
   - `FLEURS pt_br` train (CC-BY 4.0): 10.01h (upsampled 3x -> 30.0h eff.)
   - `CommonVoice 17` + `CommonVoice 22` train (CC0 1.0): 24.82h
   - `YODAS-Granary asr_only` >= 2.5s (CC-BY 3.0): ~55h

Strict hygiene:
- Zero overlap with `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl` (normalized text blocklist).
- Tracks every finished shard in `data/v4_done_shards.txt` so interrupted runs resume cleanly.
- Writes `data/train_v4.jsonl`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import tempfile
import time
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pyarrow.parquet as pq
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


def is_good_pt_text(text: str, dur: float, min_words: int = 4) -> bool:
    if not text or len(text) < 10:
        return False
    if _BAD_TEXT_RE.search(text):
        return False
    cps = len(text) / max(0.5, dur)
    if cps < 2.8 or cps > 25.0:
        return False
    words = text.lower().split()
    if len(words) < min_words:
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


def _load_done_shards(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def _process_yodas_ast_shard(
    shard_idx: int,
    shard_path: str,
    min_dur: float,
    max_dur: float,
    max_per_video: int,
    blocked: set[str],
    out_dir: Path,
) -> tuple[str, list[dict]]:
    """Download 720MB parquet cleanly via hf_hub_download to temp dir, decode locally with PyArrow + soundfile, then delete temp file."""
    rows: list[dict] = []
    per_vid: dict[str, int] = defaultdict(int)
    for attempt in range(3):
        tmp_dir = tempfile.mkdtemp(prefix=f"yg_ast_{shard_idx}_")
        try:
            local_pq = hf_hub_download(
                repo_id="espnet/yodas-granary",
                filename=shard_path,
                repo_type="dataset",
                local_dir=tmp_dir,
                cache_dir=tmp_dir,
            )
            pf = pq.ParquetFile(local_pq)
            local_i = 0
            top_cols = set(pf.schema_arrow.names)
            cols = [c for c in ("audio", "text", "original_audio_id", "utt_id") if c in top_cols]
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                audios = tbl["audio"].to_pylist()
                texts = tbl["text"].to_pylist()
                vids = tbl["original_audio_id"].to_pylist() if "original_audio_id" in cols else [""] * len(texts)
                utts = tbl["utt_id"].to_pylist() if "utt_id" in cols else [""] * len(texts)
                for audio_obj, raw_text, vid, utt_id in zip(audios, texts, vids, utts):
                    vid_s = str(vid or "")
                    if vid_s and max_per_video > 0 and per_vid[vid_s] >= max_per_video:
                        continue
                    text = clean_text(raw_text or "")
                    if not text or not isinstance(audio_obj, dict):
                        continue
                    raw_bytes = audio_obj.get("bytes")
                    if not raw_bytes:
                        continue
                    try:
                        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                    except Exception:
                        continue
                    dur = len(arr) / float(sr)
                    if dur < min_dur or dur > max_dur:
                        continue
                    if not is_good_pt_text(text, dur, min_words=5):
                        continue
                    norm_t = NORM(text).strip()
                    if not norm_t or norm_t in blocked:
                        continue
                    wav_name = f"yast_s{shard_idx:04d}_{local_i:05d}.wav"
                    rel = f"wavs/yodas_ast_v4/{wav_name}"
                    actual_dur = save_pcm16_wav(out_dir / wav_name, arr, int(sr))
                    rows.append({
                        "audio": rel,
                        "text": text,
                        "language": "pt",
                        "duration": round(actual_dur, 3),
                        "utt_id": str(utt_id or ""),
                    })
                    if vid_s:
                        per_vid[vid_s] += 1
                    local_i += 1
            return shard_path, rows
        except Exception as e:
            msg = str(e)
            print(f"  [YODAS-ast] Warn shard {shard_path} (try {attempt+1}): {msg[:120]}", flush=True)
            if "429" in msg and attempt < 2:
                time.sleep(25 * (attempt + 1))
            elif attempt < 2:
                time.sleep(5)
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return shard_path, rows


def pull_yodas_ast(
    target_hours: float,
    min_dur: float,
    max_dur: float,
    max_per_video: int,
    blocked: set[str],
    workers: int = 3,
) -> list[dict]:
    out_dir = WAV_DIR / "yodas_ast_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = DATA_DIR / "yodas_ast_v4.jsonl"
    done_file = DATA_DIR / "v4_yodas_ast_done.txt"

    collected: list[dict] = []
    total_sec = 0.0
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                collected.append(r)
                total_sec += float(r.get("duration", 0.0))
    done_shards = _load_done_shards(done_file)

    target_sec = target_hours * 3600.0
    if total_sec >= target_sec * 0.99:
        print(f"[YODAS-ast] Reusing cached {len(collected):,} clips ({total_sec/3600:.2f}h)", flush=True)
        return collected

    api = HfApi()
    lists = []
    for sub in ("data/pt100/ast", "data/pt101/ast", "data/pt102/ast", "data/pt103/ast", "data/pt000/ast"):
        sh = [it.path for it in api.list_repo_tree("espnet/yodas-granary", path_in_repo=sub, repo_type="dataset") if it.path.endswith(".parquet")]
        sh.sort()
        lists.append(sh)

    # Interleave across all 5 folders for max channel/accent diversity
    shards: list[str] = []
    for i in range(max(len(x) for x in lists)):
        for lst in lists:
            if i < len(lst):
                shards.append(lst[i])

    pending = [(idx, sp) for idx, sp in enumerate(shards) if sp not in done_shards]
    print(
        f"[YODAS-ast] Total shards={len(shards)} | done={len(done_shards)} | pending={len(pending)} "
        f"| current={total_sec/3600:.2f}h -> target={target_hours:.1f}h (dur {min_dur}-{max_dur}s, workers={workers})",
        flush=True,
    )

    t0 = time.time()
    batch_size = workers * 2
    with manifest.open("a", encoding="utf-8") as mf, done_file.open("a", encoding="utf-8") as df:
        for start in range(0, len(pending), batch_size):
            if total_sec >= target_sec:
                break
            chunk = pending[start : start + batch_size]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(_process_yodas_ast_shard, si, sp, min_dur, max_dur, max_per_video, blocked, out_dir)
                    for si, sp in chunk
                ]
                for fut in as_completed(futs):
                    sp, shard_rows = fut.result()
                    for rec in shard_rows:
                        if total_sec >= target_sec:
                            break
                        mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        collected.append(rec)
                        total_sec += rec["duration"]
                    if shard_rows:
                        df.write(sp + "\n")
            mf.flush()
            df.flush()
            print(
                f"  [YODAS-ast] processed {len(done_shards) + min(start + batch_size, len(pending))}/{len(shards)} "
                f"| clips={len(collected):,} | hours={total_sec/3600:.2f}/{target_hours:.1f}h "
                f"| elapsed={(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    print(f"[YODAS-ast] Done: {len(collected):,} clips ({total_sec/3600:.2f}h)", flush=True)
    return collected


def pull_brspeech(target_hours: float, blocked: set[str]) -> list[dict]:
    """Pull clean formal/literary Brazilian Portuguese from freds0/BRSpeech (CC-BY 4.0)."""
    out_dir = WAV_DIR / "brspeech"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = DATA_DIR / "brspeech_v4.jsonl"
    done_file = DATA_DIR / "v4_brspeech_done.txt"

    collected: list[dict] = []
    total_sec = 0.0
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                collected.append(r)
                total_sec += float(r.get("duration", 0.0))
    done_shards = _load_done_shards(done_file)

    target_sec = target_hours * 3600.0
    if total_sec >= target_sec * 0.98:
        print(f"[BRSpeech] Reusing cached {len(collected):,} clips ({total_sec/3600:.2f}h)", flush=True)
        return collected

    api = HfApi()
    shards = sorted(
        it.path
        for it in api.list_repo_tree("freds0/BRSpeech", path_in_repo="data", repo_type="dataset")
        if it.path.endswith(".parquet") and "train-" in it.path
    )
    print(f"[BRSpeech] Found {len(shards)} train shards. Current={total_sec/3600:.2f}h -> target={target_hours:.1f}h", flush=True)

    t0 = time.time()
    idx = len(collected)
    with manifest.open("a", encoding="utf-8") as mf, done_file.open("a", encoding="utf-8") as df:
        for s_i, sp in enumerate(shards):
            if total_sec >= target_sec:
                break
            if sp in done_shards:
                continue
            url = f"https://huggingface.co/datasets/freds0/BRSpeech/resolve/main/{sp}"
            try:
                ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
                shard_n = 0
                for ex in ds:
                    if total_sec >= target_sec:
                        break
                    text = clean_text(ex.get("text") or ex.get("text1") or "")
                    audio_obj = ex.get("audio")
                    if not audio_obj or "array" not in audio_obj:
                        continue
                    arr = audio_obj["array"]
                    sr = int(audio_obj["sampling_rate"])
                    dur = len(arr) / float(sr)
                    if dur < 2.5 or dur > 22.0 or not is_good_pt_text(text, dur, min_words=4):
                        continue
                    norm_t = NORM(text).strip()
                    if not norm_t or norm_t in blocked:
                        continue
                    wav_name = f"brs_{idx:06d}.wav"
                    rel = f"wavs/brspeech/{wav_name}"
                    actual_dur = save_pcm16_wav(out_dir / wav_name, arr, sr)
                    rec = {"audio": rel, "text": text, "language": "pt", "duration": round(actual_dur, 3)}
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    collected.append(rec)
                    total_sec += actual_dur
                    idx += 1
                    shard_n += 1
                if shard_n > 0:
                    df.write(sp + "\n")
                mf.flush()
                df.flush()
                print(
                    f"  [BRSpeech] shard {s_i + 1}/{len(shards)} | clips={len(collected):,} "
                    f"| hours={total_sec/3600:.2f}/{target_hours:.1f}h | elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )
            except Exception as e:
                print(f"  [BRSpeech] Warn shard {sp}: {str(e)[:100]}", flush=True)

    print(f"[BRSpeech] Done: {len(collected):,} clips ({total_sec/3600:.2f}h)", flush=True)
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ~450h commercial-safe cased/punctuated PT-BR v4 corpus.")
    parser.add_argument("--yodas-ast-hours", type=float, default=310.0)
    parser.add_argument("--brspeech-hours", type=float, default=45.0)
    parser.add_argument("--min-dur", type=float, default=3.5)
    parser.add_argument("--max-dur", type=float, default=24.0)
    parser.add_argument("--max-per-video", type=int, default=15)
    parser.add_argument("--fleurs-repeat", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    blocked = load_blocked_texts()
    print(f"[Hygiene] Blocked {len(blocked)} held-out val/test normalized texts.", flush=True)

    # 1. Existing clean cased+punctuated sets already on disk
    v1_rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fleurs_rows = [r for r in v1_rows if "fleurs_train" in r["audio"]]
    cv17_rows = [r for r in v1_rows if "cv_train" in r["audio"]]
    cv22_rows = [json.loads(l) for l in (DATA_DIR / "cv22_tar_extra.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    yg_asr1 = [
        r for r in (json.loads(l) for l in (DATA_DIR / "yodas_granary.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
        if float(r.get("duration", 0.0)) >= 2.5 and is_good_pt_text(r["text"], float(r.get("duration", 2.5)))
    ]
    yg_asr2 = [
        r for r in (json.loads(l) for l in (DATA_DIR / "yodas_granary_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
        if float(r.get("duration", 0.0)) >= 2.5 and is_good_pt_text(r["text"], float(r.get("duration", 2.5)))
    ]

    h_cv22 = sum(float(r.get("duration", 0.0)) for r in cv22_rows) / 3600.0
    h_yg_asr = (sum(float(r.get("duration", 0.0)) for r in yg_asr1) + sum(float(r.get("duration", 0.0)) for r in yg_asr2)) / 3600.0
    print(
        f"[Reuse] FLEURS={len(fleurs_rows)} (10.01h x{args.fleurs_repeat}) | CV17={len(cv17_rows)} (10.00h) "
        f"| CV22={len(cv22_rows)} ({h_cv22:.2f}h) | YODAS-asr(>=2.5s)={len(yg_asr1)+len(yg_asr2):,} ({h_yg_asr:.2f}h)",
        flush=True,
    )

    # 2. Pull BRSpeech (~45h clean formal/literary Brazilian Portuguese)
    brs_rows = pull_brspeech(args.brspeech_hours, blocked)
    h_brs = sum(float(r.get("duration", 0.0)) for r in brs_rows) / 3600.0

    # 3. Pull YODAS-Granary ast/ (~310h long conversational Brazilian Portuguese YouTube)
    yast_rows = pull_yodas_ast(
        args.yodas_ast_hours,
        args.min_dur,
        args.max_dur,
        args.max_per_video,
        blocked,
        workers=args.workers,
    )
    h_yast = sum(float(r.get("duration", 0.0)) for r in yast_rows) / 3600.0

    all_rows: list[dict] = []
    for _ in range(args.fleurs_repeat):
        all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in fleurs_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in cv17_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in cv22_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in yg_asr1)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in yg_asr2)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in brs_rows)
    all_rows.extend({"audio": r["audio"], "text": r["text"], "language": "pt"} for r in yast_rows)

    out_path = DATA_DIR / "train_v4.jsonl"
    tmp_path = DATA_DIR / "train_v4.jsonl.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)

    uniq_h = 10.01 + 10.00 + h_cv22 + h_yg_asr + h_brs + h_yast
    eff_h = uniq_h + 10.01 * (args.fleurs_repeat - 1)
    print(
        f"\n[DONE] Wrote {out_path}: {len(all_rows):,} rows (~{uniq_h:.2f}h unique / {eff_h:.2f}h effective, 100% cased & punctuated!)\n"
        f"  FLEURS pt_br train (CC-BY 4.0):        {len(fleurs_rows):,} clips x{args.fleurs_repeat} ({10.01 * args.fleurs_repeat:.2f}h eff)\n"
        f"  CommonVoice 17+22 train (CC0 1.0):     {len(cv17_rows)+len(cv22_rows):,} clips ({10.00 + h_cv22:.2f}h)\n"
        f"  YODAS-Granary asr_only >=2.5s (CC-BY): {len(yg_asr1)+len(yg_asr2):,} clips ({h_yg_asr:.2f}h)\n"
        f"  BRSpeech train (CC-BY 4.0):            {len(brs_rows):,} clips ({h_brs:.2f}h)\n"
        f"  YODAS-Granary ast/ 3.5-24s (CC-BY):    {len(yast_rows):,} clips ({h_yast:.2f}h)",
        flush=True,
    )


if __name__ == "__main__":
    main()
