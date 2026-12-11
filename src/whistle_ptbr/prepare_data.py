"""Prepare commercial-safe Brazilian Portuguese (pt-BR) ASR datasets for Whistle fine-tuning & evaluation.

Datasets (all ungated, commercial-friendly CC0 / CC-BY 4.0 / MIT):
- Eval (strictly held out, NEVER trained on):
  - data/fleurs_test.jsonl  : Google FLEURS pt_br test split (CC-BY 4.0)
  - data/cv_test.jsonl      : Mozilla Common Voice 17.0 pt test split (CC0, 500 clips)
- Validation:
  - data/val.jsonl          : Google FLEURS pt_br validation split (CC-BY 4.0)
- Training (configurable hours, default ~25h balanced mix):
  - Google FLEURS pt_br train (~7h, CC-BY 4.0, natural punctuation & casing)
  - Mozilla Common Voice 17.0 pt train (CC0, natural punctuation & casing)
  - FalaBrasil CETUC (MIT, 100% Brazilian Portuguese speakers)
  - Multilingual LibriSpeech Portuguese (CC-BY 4.0, clean long-form Portuguese)

Also writes `data/pt_tokens.txt` with Portuguese accented characters + high-frequency PT-BR tokens
that currently trigger 2-byte UTF-8 fallback in Whistle's base 8192 SentencePiece vocabulary.
"""

from __future__ import annotations

import argparse
import json
import os
import wave
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soxr
from datasets import load_dataset
from rich.console import Console

console = Console()

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
TARGET_SR = 16000
MAX_SEC = 28.0
MIN_SEC = 0.6

# Portuguese accented chars + top high-frequency PT-BR accented words/morphemes missing from Whistle's base vocab
PT_TOKENS: tuple[str, ...] = (
    # All lowercase & uppercase Portuguese diacritics
    "á", "à", "â", "ã", "é", "ê", "í", "ó", "ô", "õ", "ú", "ç",
    "Á", "À", "Â", "Ã", "É", "Ê", "Í", "Ó", "Ô", "Õ", "Ú", "Ç",
    # High-frequency PT-BR accented words & morphemes
    "não", "são", "você", "também", "então", "está", "estão", "já", "só", "até",
    "é", "às", "nós", "após", "além", "através", "porém", "será", "há", "mês",
    "três", "número", "país", "saúde", "polícia", "família", "história", "região",
    "população", "informação", "educação", "situação", "condições", "milhões",
    "questão", "relação", "produção", "atenção", "ação", "ações", "coração",
    "manhã", "amanhã", "mão", "mãos", "pão", "avião", "caminhão", "lavagem",
    "horário", "serviço", "preço", "começo", "espaço", "próximo", "último",
    "público", "técnico", "econômico", "música", "vídeo", "página", "código",
    "difícil", "fácil", "possível", "nível", "água", "área", "época", "único",
    "ção", "ções", "ência", "ância", "ável", "ível",
)


def write_wav_16k(path: Path, samples: np.ndarray, sr: int) -> float:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if sr != TARGET_SR:
        arr = soxr.resample(arr, sr, TARGET_SR, quality="HQ")
    dur = len(arr) / float(TARGET_SR)
    if dur < MIN_SEC or dur > MAX_SEC:
        return 0.0
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak < 1e-4:
        return 0.0
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())
    return dur


def export_stream(
    ds,
    out_wav_dir: Path,
    text_keys: tuple[str, ...],
    audio_key: str,
    prefix: str,
    max_hours: float | None = None,
    max_clips: int | None = None,
    language: str = "pt",
) -> tuple[list[dict], float]:
    rows: list[dict] = []
    total_sec = 0.0
    idx = 0
    for item in ds:
        if max_hours is not None and (total_sec / 3600.0) >= max_hours:
            break
        if max_clips is not None and len(rows) >= max_clips:
            break
        text = ""
        for k in text_keys:
            v = item.get(k)
            if isinstance(v, str) and v.strip():
                text = " ".join(v.strip().split())
                break
        if not text or len(text) < 2:
            continue
        aud = item.get(audio_key)
        if not isinstance(aud, dict) or "array" not in aud:
            continue
        wav_path = out_wav_dir / f"{prefix}_{idx:06d}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 1000:
            with wave.open(str(wav_path), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate())
        else:
            dur = write_wav_16k(wav_path, aud["array"], int(aud["sampling_rate"]))
        if dur <= 0.0:
            continue
        rows.append(
            {
                "audio": str(wav_path.relative_to(DATA_DIR)).replace("\\", "/"),
                "text": text,
                "language": language,
                "source": prefix,
                "duration": round(dur, 2),
            }
        )
        total_sec += dur
        idx += 1
        if idx % 500 == 0:
            console.print(f"  [{prefix}] {idx} clips ({total_sec / 3600.0:.2f}h)")
    return rows, total_sec / 3600.0


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"audio": r["audio"], "text": r["text"], "language": r["language"]}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Brazilian Portuguese ASR datasets for Whistle.")
    parser.add_argument("--cv-hours", type=float, default=10.0, help="Hours from Common Voice 17 pt train")
    parser.add_argument("--cetuc-hours", type=float, default=8.0, help="Hours from FalaBrasil CETUC (MIT)")
    parser.add_argument("--mls-hours", type=float, default=6.0, help="Hours from MLS Portuguese (CC-BY 4.0)")
    parser.add_argument("--cv-test-clips", type=int, default=400, help="Clips for Common Voice pt test eval")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Write pt_tokens.txt
    tok_path = DATA_DIR / "pt_tokens.txt"
    tok_path.write_text("\n".join(PT_TOKENS) + "\n", encoding="utf-8")
    console.print(f"[green]Wrote {len(PT_TOKENS)} Portuguese tokens -> {tok_path}[/]")

    # 1. Held-out Eval: FLEURS pt_br test
    console.print("[bold cyan]1. Downloading FLEURS pt_br test (held-out benchmark)...[/]")
    fleurs_test_ds = load_dataset("google/fleurs", "pt_br", split="test", streaming=True, trust_remote_code=True)
    fleurs_test_rows, ft_h = export_stream(
        fleurs_test_ds, DATA_DIR / "wavs" / "fleurs_test", ("raw_transcription", "transcription"), "audio", "fleurs_test"
    )
    write_jsonl(DATA_DIR / "fleurs_test.jsonl", fleurs_test_rows)
    console.print(f"[green]FLEURS test:[/] {len(fleurs_test_rows)} clips ({ft_h:.2f}h)")

    # 2. Validation: FLEURS pt_br validation
    console.print("[bold cyan]2. Downloading FLEURS pt_br validation...[/]")
    fleurs_val_ds = load_dataset("google/fleurs", "pt_br", split="validation", streaming=True, trust_remote_code=True)
    fleurs_val_rows, fv_h = export_stream(
        fleurs_val_ds, DATA_DIR / "wavs" / "fleurs_val", ("raw_transcription", "transcription"), "audio", "fleurs_val"
    )
    write_jsonl(DATA_DIR / "val.jsonl", fleurs_val_rows)
    console.print(f"[green]FLEURS val:[/] {len(fleurs_val_rows)} clips ({fv_h:.2f}h)")

    # 3. Held-out Eval #2: Common Voice 17 pt test
    console.print("[bold cyan]3. Downloading Common Voice 17 pt test (held-out eval #2)...[/]")
    cv_test_ds = load_dataset("fixie-ai/common_voice_17_0", "pt", split="test", streaming=True, trust_remote_code=True)
    cv_test_rows, cvt_h = export_stream(
        cv_test_ds, DATA_DIR / "wavs" / "cv_test", ("sentence",), "audio", "cv_test", max_clips=args.cv_test_clips
    )
    write_jsonl(DATA_DIR / "cv_test.jsonl", cv_test_rows)
    console.print(f"[green]Common Voice test:[/] {len(cv_test_rows)} clips ({cvt_h:.2f}h)")

    # 4. Training mix: FLEURS train + Common Voice train + CETUC (MIT) + MLS Portuguese
    train_rows: list[dict] = []

    console.print("[bold cyan]4a. Downloading FLEURS pt_br train...[/]")
    fleurs_tr_ds = load_dataset("google/fleurs", "pt_br", split="train", streaming=True, trust_remote_code=True)
    r, h = export_stream(
        fleurs_tr_ds, DATA_DIR / "wavs" / "fleurs_train", ("raw_transcription", "transcription"), "audio", "fleurs_train"
    )
    train_rows.extend(r)
    console.print(f"[green]FLEURS train:[/] {len(r)} clips ({h:.2f}h)")

    if args.cv_hours > 0:
        console.print(f"[bold cyan]4b. Downloading Common Voice 17 pt train ({args.cv_hours}h)...[/]")
        cv_tr_ds = load_dataset("fixie-ai/common_voice_17_0", "pt", split="train", streaming=True, trust_remote_code=True)
        r, h = export_stream(
            cv_tr_ds, DATA_DIR / "wavs" / "cv_train", ("sentence",), "audio", "cv_train", max_hours=args.cv_hours
        )
        train_rows.extend(r)
        console.print(f"[green]Common Voice train:[/] {len(r)} clips ({h:.2f}h)")

    if args.cetuc_hours > 0:
        console.print(f"[bold cyan]4c. Downloading FalaBrasil CETUC MIT ({args.cetuc_hours}h)...[/]")
        cetuc_ds = load_dataset("falabrasil/cetuc", split="train", streaming=True, trust_remote_code=True)
        r, h = export_stream(
            cetuc_ds, DATA_DIR / "wavs" / "cetuc_train", ("txt",), "wav", "cetuc_train", max_hours=args.cetuc_hours
        )
        train_rows.extend(r)
        console.print(f"[green]CETUC train:[/] {len(r)} clips ({h:.2f}h)")

    if args.mls_hours > 0:
        console.print(f"[bold cyan]4d. Downloading MLS Portuguese CC-BY ({args.mls_hours}h)...[/]")
        mls_ds = load_dataset("facebook/multilingual_librispeech", "portuguese", split="train", streaming=True, trust_remote_code=True)
        r, h = export_stream(
            mls_ds, DATA_DIR / "wavs" / "mls_train", ("transcript",), "audio", "mls_train", max_hours=args.mls_hours
        )
        train_rows.extend(r)
        console.print(f"[green]MLS train:[/] {len(r)} clips ({h:.2f}h)")

    write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    total_tr_h = sum(r["duration"] for r in train_rows) / 3600.0
    summary = {
        "train_clips": len(train_rows),
        "train_hours": round(total_tr_h, 2),
        "val_clips": len(fleurs_val_rows),
        "val_hours": round(fv_h, 2),
        "fleurs_test_clips": len(fleurs_test_rows),
        "fleurs_test_hours": round(ft_h, 2),
        "cv_test_clips": len(cv_test_rows),
        "cv_test_hours": round(cvt_h, 2),
    }
    (DATA_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(f"[bold green]Dataset ready![/] {summary}")


if __name__ == "__main__":
    main()
