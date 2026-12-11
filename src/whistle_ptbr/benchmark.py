"""Benchmark ASR models on Brazilian Portuguese (FLEURS pt_br test & Common Voice pt test).

Compares:
- Base Cactus Whistle (16.9 MB, zero-shot under `es` and auto-detect)
- Fine-tuned Whistle PT-BR `.cact` (when provided via `--whistle-cact`)
- faster-whisper `tiny` (INT8 CPU)
- faster-whisper `base` (INT8 CPU)
"""

from __future__ import annotations

import argparse
import json
import os
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cactus
import jiwer
import numpy as np
from faster_whisper import WhisperModel
from rich.console import Console
from rich.table import Table
from whisper_normalizer.basic import BasicTextNormalizer

from whistle_ptbr.augment import augment_waveform

console = Console()
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
NORM = BasicTextNormalizer()


@dataclass
class AsrMetrics:
    model: str
    dataset: str
    language_arg: str
    n_clips: int
    audio_sec: float
    wer_pct: float
    cer_pct: float
    rtf: float
    p50_ms: float
    size_mb: float


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            wav = path.parent / r["audio"]
            with wave.open(str(wav), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate())
            rows.append({"wav": str(wav), "text": r["text"], "duration": dur})
            if limit and len(rows) >= limit:
                break
    return rows


def _read_wav_f32(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)


def eval_whistle(
    rows: list[dict],
    dataset_name: str,
    model_label: str,
    weights: str | None = None,
    language: str | None = None,
) -> tuple[AsrMetrics, list[dict]]:
    refs, hyps, times_ms, samples = [], [], [], []
    total_audio = sum(r["duration"] for r in rows)

    # Warmup
    if rows:
        kwargs = {}
        if weights:
            kwargs["weights"] = weights
        if language:
            kwargs["language"] = language
        cactus.transcribe(rows[0]["wav"], **kwargs)

    t_start = time.perf_counter()
    for i, r in enumerate(rows):
        kwargs = {}
        if weights:
            kwargs["weights"] = weights
        if language:
            kwargs["language"] = language
        t0 = time.perf_counter()
        out = cactus.transcribe(r["wav"], **kwargs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hyp = (out.get("text") or "").strip()
        times_ms.append(dt_ms)
        ref_n = NORM(r["text"])
        hyp_n = NORM(hyp)
        refs.append(ref_n)
        hyps.append(hyp_n)
        if i < 12:
            samples.append({"ref": r["text"], "hyp": hyp, "ref_norm": ref_n, "hyp_norm": hyp_n})
        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            console.print(f"    [{i + 1}/{len(rows)}] elapsed {time.perf_counter() - t_start:.1f}s", highlight=False)

    wer = jiwer.wer(refs, hyps) * 100.0
    cer = jiwer.cer(refs, hyps) * 100.0
    total_wall = sum(times_ms) / 1000.0
    p50 = float(sorted(times_ms)[len(times_ms) // 2]) if times_ms else 0.0
    size_mb = (Path(weights).stat().st_size / (1024 * 1024)) if (weights and Path(weights).exists()) else 16.9
    m = AsrMetrics(
        model=model_label,
        dataset=dataset_name,
        language_arg=language or "auto",
        n_clips=len(rows),
        audio_sec=round(total_audio, 1),
        wer_pct=round(wer, 2),
        cer_pct=round(cer, 2),
        rtf=round(total_wall / max(1e-6, total_audio), 4),
        p50_ms=round(p50, 1),
        size_mb=round(size_mb, 2),
    )
    return m, samples


def eval_faster_whisper(
    rows: list[dict],
    dataset_name: str,
    model_size: str,
) -> tuple[AsrMetrics, list[dict]]:
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    # Estimate model binary size from HF cache
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    bins = list(cache_dir.glob(f"*faster-whisper-{model_size}*/snapshots/*/model.bin"))
    size_mb = bins[0].stat().st_size / (1024 * 1024) if bins else (39.0 if model_size == "tiny" else 74.0)

    refs, hyps, times_ms, samples = [], [], [], []
    total_audio = sum(r["duration"] for r in rows)

    if rows:
        segs, _ = model.transcribe(_read_wav_f32(rows[0]["wav"]), language="pt", beam_size=1)
        list(segs)

    t_start = time.perf_counter()
    for i, r in enumerate(rows):
        audio = _read_wav_f32(r["wav"])
        t0 = time.perf_counter()
        segs, _ = model.transcribe(audio, language="pt", beam_size=1, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        ref_n = NORM(r["text"])
        hyp_n = NORM(hyp)
        refs.append(ref_n)
        hyps.append(hyp_n)
        if i < 12:
            samples.append({"ref": r["text"], "hyp": hyp, "ref_norm": ref_n, "hyp_norm": hyp_n})
        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            console.print(f"    [{i + 1}/{len(rows)}] elapsed {time.perf_counter() - t_start:.1f}s", highlight=False)

    wer = jiwer.wer(refs, hyps) * 100.0
    cer = jiwer.cer(refs, hyps) * 100.0
    total_wall = sum(times_ms) / 1000.0
    p50 = float(sorted(times_ms)[len(times_ms) // 2]) if times_ms else 0.0
    m = AsrMetrics(
        model=f"faster-whisper-{model_size}-int8",
        dataset=dataset_name,
        language_arg="pt",
        n_clips=len(rows),
        audio_sec=round(total_audio, 1),
        wer_pct=round(wer, 2),
        cer_pct=round(cer, 2),
        rtf=round(total_wall / max(1e-6, total_audio), 4),
        p50_ms=round(p50, 1),
        size_mb=round(size_mb, 2),
    )
    return m, samples


def _prepare_speaker_sim_rows(rows: list[dict], seed: int = 12345) -> list[dict]:
    """Create deterministic simulated speaker-to-mic + room reverb copies of test WAVs."""
    out_dir = DATA_DIR / "wavs" / "_speaker_sim_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_rows = []
    for i, r in enumerate(rows):
        dst = out_dir / f"sim_{Path(r['wav']).stem}.wav"
        if not dst.exists():
            audio = _read_wav_f32(r["wav"])
            rng = np.random.default_rng(seed + i)
            deg = augment_waveform(audio, sr=16000, mode="speaker_eval", rng=rng)
            pcm = np.clip(np.round(deg * 32767.0), -32768, 32767).astype(np.int16)
            with wave.open(str(dst), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())
        sim_rows.append({**r, "wav": str(dst)})
    return sim_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PT-BR ASR baselines and fine-tuned Whistle.")
    parser.add_argument("--whistle-cact", type=str, default="", help="Optional fine-tuned .cact model to benchmark")
    parser.add_argument("--whistle-label", type=str, default="whistle-ptbr", help="Label for fine-tuned .cact")
    parser.add_argument("--whistle-lang", type=str, default="pt", help="Language arg for fine-tuned .cact")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--speaker-sim", action="store_true", help="Evaluate on deterministic speaker-to-mic + reverb degraded audio")
    parser.add_argument("--limit", type=int, default=200, help="Max clips per test set (0 = all)")
    parser.add_argument("--tag", type=str, default="baseline")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lim = args.limit if args.limit > 0 else None

    datasets_to_eval = []
    for ds_label, fname in [("FLEURS-pt_br-test", "fleurs_test.jsonl"), ("CommonVoice17-pt-test", "cv_test.jsonl")]:
        p = DATA_DIR / fname
        if p.exists():
            loaded = load_jsonl(p, limit=lim)
            if args.speaker_sim:
                loaded = _prepare_speaker_sim_rows(loaded)
                ds_label = f"{ds_label} [speaker-sim]"
            datasets_to_eval.append((ds_label, loaded))

    metrics: list[AsrMetrics] = []
    sample_logs: dict[str, list[dict]] = {}

    for ds_label, rows in datasets_to_eval:
        console.print(f"\n[bold cyan]=== Evaluating on {ds_label} ({len(rows)} clips) ===[/]")
        if not args.skip_baselines:
            for lang in ("es", None):
                lbl = f"whistle-base ({lang or 'auto'})"
                console.print(f"  Running {lbl}...")
                m, s = eval_whistle(rows, ds_label, "whistle-base", weights=None, language=lang)
                metrics.append(m)
                sample_logs[f"{lbl} | {ds_label}"] = s

            for wsize in ("tiny", "base"):
                console.print(f"  Running faster-whisper-{wsize} (int8 CPU)...")
                m, s = eval_faster_whisper(rows, ds_label, wsize)
                metrics.append(m)
                sample_logs[f"faster-whisper-{wsize} | {ds_label}"] = s

        if args.whistle_cact:
            console.print(f"  Running {args.whistle_label} ({args.whistle_cact})...")
            m, s = eval_whistle(
                rows, ds_label, args.whistle_label, weights=args.whistle_cact, language=args.whistle_lang
            )
            metrics.append(m)
            sample_logs[f"{args.whistle_label} | {ds_label}"] = s

    table = Table(title=f"PT-BR ASR Benchmark ({args.tag}) — CPU")
    for col in ["Model", "Lang", "Dataset", "Clips", "WER%", "CER%", "RTF", "p50(ms)", "Size(MB)"]:
        table.add_column(col, justify="right" if col not in ("Model", "Lang", "Dataset") else "left")
    for m in metrics:
        table.add_row(
            m.model, m.language_arg, m.dataset, str(m.n_clips),
            f"{m.wer_pct:.2f}", f"{m.cer_pct:.2f}", f"{m.rtf:.4f}", f"{m.p50_ms:.1f}", f"{m.size_mb:.2f}",
        )
    console.print(table)

    json_path = RESULTS_DIR / f"{args.tag}_benchmark.json"
    json_path.write_text(
        json.dumps({"metrics": [asdict(m) for m in metrics], "samples": sample_logs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_lines = [
        f"# PT-BR ASR Benchmark ({args.tag})",
        "",
        "| Model | Lang | Dataset | Clips | WER % | CER % | RTF (lower=faster) | p50 (ms) | Size (MB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        md_lines.append(
            f"| `{m.model}` | {m.language_arg} | {m.dataset} | {m.n_clips} | **{m.wer_pct:.2f}** | "
            f"{m.cer_pct:.2f} | {m.rtf:.4f} | {m.p50_ms:.1f} | {m.size_mb:.2f} |"
        )
    md_path = RESULTS_DIR / f"{args.tag}_benchmark.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    console.print(f"[bold green]Saved benchmark -> {md_path}[/]")


if __name__ == "__main__":
    main()
