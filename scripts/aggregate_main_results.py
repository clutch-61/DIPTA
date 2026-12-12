#!/usr/bin/env python3
"""Aggregate unified k=5 RGT main-table JSON outputs."""
from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("DIPTA_OUT_ROOT", ROOT / "code_20" / "results" / "main_rgt"))
K = 5

DATASETS = {
    "cresci15": {"tag": "Cresci-2015", "seeds": [7, 123, 1208, 1006, 904]},
    "mgtab": {"tag": "MGTAB", "seeds": [904, 607, 827, 1208, 1006]},
    "twi20": {"tag": "TwiBot-20", "seeds": [904, 607, 827, 1208, 1006]},
}
METHODS = ["Diffusion"]


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def extract_rgt(payload: dict) -> dict | None:
    metrics = payload.get("metrics", {})
    if "RGT" in metrics:
        block = metrics["RGT"]
    elif "victims" in payload and "RGT" in payload["victims"]:
        block = payload["victims"]["RGT"]
    else:
        return None
    if "asr" not in block:
        return None
    return {
        "asr": float(block["asr"]),
        "stealth": float(block.get("stealth", float("nan"))),
    }


def find_result(dataset: str, method: str, seed: int) -> tuple[dict | None, str]:
    names = [method]
    if method == "Diffusion":
        names.append("DIPTA")
    for name in names:
        path = OUT_ROOT / dataset / f"{name}_k{K}_seed{seed}.json"
        payload = load_json(path)
        if payload is None:
            continue
        rgt = extract_rgt(payload)
        if rgt is not None:
            return rgt, str(path)
    return None, ""


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "std": None, "values": []}
    mean = statistics.mean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": mean, "std": std, "values": values}


def main() -> None:
    report = {"k": K, "victim": "RGT", "datasets": {}}
    missing = []

    for ds, cfg in DATASETS.items():
        ds_block = {"tag": cfg["tag"], "methods": {}}
        for method in METHODS:
            asrs, stealths, per_seed = [], [], {}
            for seed in cfg["seeds"]:
                rgt, src = find_result(ds, method, seed)
                if rgt is None:
                    missing.append(f"{ds}/{method}/seed_{seed}")
                    continue
                asrs.append(rgt["asr"])
                if not math.isnan(rgt["stealth"]):
                    stealths.append(rgt["stealth"])
                per_seed[str(seed)] = {"asr": rgt["asr"], "stealth": rgt["stealth"], "path": src}
            ds_block["methods"][method] = {
                "asr": summarize(asrs),
                "stealth": summarize(stealths),
                "per_seed": per_seed,
            }
        report["datasets"][ds] = ds_block

    report["missing"] = missing
    report["missing_count"] = len(missing)
    report["completed_jobs"] = sum(
        1
        for ds in DATASETS
        for method in METHODS
        for seed in DATASETS[ds]["seeds"]
        if f"{ds}/{method}/seed_{seed}" not in missing
    )
    report["total_jobs"] = sum(len(DATASETS[ds]["seeds"]) for ds in DATASETS) * len(METHODS)

    out_json = OUT_ROOT / "summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(report, f := handle, indent=2)
        f.write("\n")

    print(f"Saved {out_json}")
    print(f"Completed {report['completed_jobs']}/{report['total_jobs']} jobs; missing {report['missing_count']}")
    print("\n=== Unified k=5 RGT ASR (mean ± std) ===")
    for ds, cfg in DATASETS.items():
        print(f"\n{cfg['tag']}:")
        rows = []
        for method in METHODS:
            summary = report["datasets"][ds]["methods"][method]["asr"]
            if summary["n"]:
                rows.append((summary["mean"], method, summary))
        for _, method, summary in sorted(rows, reverse=True):
            print(f"  {method:10s} {summary['mean']:6.2f} ± {summary['std']:5.2f}  (n={summary['n']})")
        if not rows:
            print("  (no data)")


if __name__ == "__main__":
    main()
