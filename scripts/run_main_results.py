#!/usr/bin/env python3
"""Reproduce DIPTA's unified k=5 RGT results (3 datasets x 5 seeds).

Every job runs ``run_attack.py`` in the dataset directory with ``--attack-method Diffusion``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = os.environ.get("DIPTA_PYTHON", sys.executable)
OUT_ROOT = Path(os.environ.get("DIPTA_OUT_ROOT", ROOT / "code_20" / "results" / "main_rgt"))
LOG = OUT_ROOT / "launcher.log"

K = 5
VICTIM = "RGT"
ALL_METHODS = ["Diffusion"]

DATASETS = {
    "cresci15": {
        "tag": "Cresci-2015",
        "dir": ROOT / "code_15",
        "seeds": [7, 123, 1208, 1006, 904],
    },
    "mgtab": {
        "tag": "MGTAB",
        "dir": ROOT / "code_mgtab",
        "seeds": [904, 607, 827, 1208, 1006],
    },
    "twi20": {
        "tag": "TwiBot-20",
        "dir": ROOT / "code_20",
        "seeds": [904, 607, 827, 1208, 1006],
    },
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def out_path(dataset: str, method: str, seed: int) -> Path:
    attack_name = "DIPTA" if method == "Diffusion" else method
    return OUT_ROOT / dataset / f"{attack_name}_k{K}_seed{seed}.json"


def run_one(dataset: str, method: str, seed: int, gpu: int) -> Path:
    cfg = DATASETS[dataset]
    out = out_path(dataset, method, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = OUT_ROOT / "logs" / f"{dataset}_{method}_k{K}_seed{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("DIFFBOT_DATASET_ROOT", str(ROOT.parent / "Dataset"))

    cmd = [
        PY,
        "-u",
        "run_attack.py",
        "--dataset",
        dataset,
        "--attack-method",
        method,
        "--seed",
        str(seed),
        "--gpus",
        str(gpu),
        "--victims",
        VICTIM,
        "--inject-num",
        str(K),
        "--force-subgraph-detect",
        "--save-results",
        str(out),
        ]

    log(f"run gpu={gpu} {' '.join(cmd)} (cwd={cfg['dir']})")
    with log_path.open("w", encoding="utf-8") as handle:
        subprocess.run(cmd, cwd=str(cfg["dir"]), check=True, stdout=handle, stderr=subprocess.STDOUT, env=env)
    return out


def iter_jobs(datasets: list[str], methods: list[str] | None, seeds: list[int] | None, overwrite: bool):
    for ds in datasets:
        cfg = DATASETS[ds]
        seed_list = seeds or cfg["seeds"]
        method_list = methods or ALL_METHODS
        for method in method_list:
            for seed in seed_list:
                out = out_path(ds, method, seed)
                if out.exists() and not overwrite:
                    log(f"skip existing {out}")
                    continue
                yield ds, method, seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified k=5 RGT main-table experiments.")
    parser.add_argument("--datasets", default="cresci15,mgtab,twi20")
    parser.add_argument("--methods", default="", help="Comma-separated method override")
    parser.add_argument("--seeds", default="", help="Comma-separated seed override")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU ids")
    parser.add_argument("--workers", type=int, default=1, help="Parallel jobs")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    methods = [item.strip() for item in args.methods.split(",") if item.strip()] or None
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()] or None
    gpu_ids = [int(item.strip()) for item in args.gpus.split(",") if item.strip()]
    workers = max(1, min(args.workers, len(gpu_ids)))

    jobs = list(iter_jobs(datasets, methods, seeds, args.overwrite))
    log(f"main launcher: {len(jobs)} jobs, k={K}, victim={VICTIM}, gpus={gpu_ids}, workers={workers}")

    if args.dry_run:
        for ds, method, seed in jobs:
            log(f"dry-run: {ds} {method} seed={seed}")
        return

    failed = 0
    gpu_cycle = iter(gpu_ids)

    def next_gpu() -> int:
        nonlocal gpu_cycle
        try:
            return next(gpu_cycle)
        except StopIteration:
            gpu_cycle = iter(gpu_ids)
            return next(gpu_cycle)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_one, ds, method, seed, next_gpu())
            for ds, method, seed in jobs
        ]
        for fut in as_completed(futures):
            try:
                fut.result()
            except subprocess.CalledProcessError:
                failed += 1

    if failed:
        log(f"launcher finished with {failed} failed job(s)")

    agg = Path(__file__).with_name("aggregate_main_results.py")
    if agg.exists() and not args.dry_run:
        env = os.environ.copy()
        env["DIPTA_OUT_ROOT"] = str(OUT_ROOT)
        subprocess.run([PY, str(agg)], check=False, env=env)


if __name__ == "__main__":
    main()
