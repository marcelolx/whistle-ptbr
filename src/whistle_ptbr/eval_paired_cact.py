"""Reusable unified native Cactus CPU benchmark with cluster-level paired bootstrap CIs.

Evaluates any list of `--model label=path.cact` models back-to-back in ONE deterministic run
across all 2,418 full-test PT-BR clips (FLEURS Clean 909, CV17 Clean 300, FLEURS Spk-Sim 909,
CV17 Spk-Sim 300) and saves full per-utterance `utterance_stats` for independent auditability.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MATH_SRC = Path(r"C:\Users\marce\projects\math-for-llms\src")
sys.path.insert(0, str(MATH_SRC))

from math_for_llms.eval_whistle_paired import eval_model_utterances, paired_cluster_bootstrap
from whistle_ptbr.benchmark import NORM, _prepare_speaker_sim_rows, load_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="label=path.cact (repeatable, order defines pairs)")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()

    models: list[tuple[str, Path]] = []
    for spec in args.model:
        label, path_str = spec.split("=", 1)
        models.append((label.strip(), Path(path_str.strip())))

    fleurs_rows = load_jsonl(ROOT / "data" / "fleurs_test.jsonl")
    cv_rows = load_jsonl(ROOT / "data" / "cv_test.jsonl")
    fleurs_spk = _prepare_speaker_sim_rows(fleurs_rows, seed=12345)
    cv_spk = _prepare_speaker_sim_rows(cv_rows, seed=12345)

    datasets = [
        ("fleurs_clean", fleurs_rows),
        ("cv17_clean", cv_rows),
        ("fleurs_spk", fleurs_spk),
        ("cv17_spk", cv_spk),
    ]

    raw: dict[str, dict[str, dict]] = {}
    summary_models: dict[str, dict] = {}
    for m_label, m_path in models:
        print(f"\n=== Unified Cactus Eval: {m_label} ({m_path.name}) ===", flush=True)
        raw[m_label] = {}
        summary_models[m_label] = {"cact": str(m_path)}
        wers = []
        for ds_name, rows in datasets:
            r = eval_model_utterances(rows, m_path, NORM, m_label, ds_name)
            raw[m_label][ds_name] = r
            summary_models[m_label][ds_name] = {k: v for k, v in r.items() if k != "utt_stats"}
            wers.append(r["wer_pct"])
        summary_models[m_label]["mean_4bench_wer"] = round(float(np.mean(wers)), 2)
        summary_models[m_label]["mean_2clean_wer"] = round(float(np.mean(wers[:2])), 2)
        print(
            f"  [{m_label}] FLEURS={wers[0]:.2f}% | CV17={wers[1]:.2f}% | "
            f"FLEURS-Spk={wers[2]:.2f}% | CV17-Spk={wers[3]:.2f}% | 4-Mean={summary_models[m_label]['mean_4bench_wer']:.2f}%",
            flush=True,
        )

    comparisons: dict[str, dict] = {}
    print(f"\n=== Cluster-Level Paired Bootstrap 95% CIs ({args.n_boot:,} resamples) ===", flush=True)
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i][0], models[j][0]
            cname = f"{mb}_vs_{ma}"
            comparisons[cname] = {}
            for ds_name, _ in datasets:
                c = paired_cluster_bootstrap(raw[ma][ds_name]["utt_stats"], raw[mb][ds_name]["utt_stats"], n_boot=args.n_boot)
                comparisons[cname][ds_name] = c
                sig = "*" if c["significant_at_0.05"] else "ns"
                print(
                    f"  {cname:36s} | {ds_name:12s} | {c['wer_a_pct']:5.2f}% -> {c['wer_b_pct']:5.2f}% "
                    f"(d={c['diff_b_minus_a_pp']:+.2f} pp, 95% CI [{c['ci95_lo_pp']:+.2f}, {c['ci95_hi_pp']:+.2f}], p={c['p_value_two_sided']:.4f} {sig})",
                    flush=True,
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": summary_models,
        "paired_bootstrap": comparisons,
        "utterance_stats": {
            m: {ds: raw[m][ds]["utt_stats"] for ds, _ in datasets}
            for m, _ in models
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Paired Eval] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
