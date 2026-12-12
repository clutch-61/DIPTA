"""Attack-loop cost profiling: wall time, peak VRAM, victim/surrogate query counts."""
import json
import os
import time

import numpy as np
import torch


class TargetCostTracker:
    """Per-target counters for one attack worker."""

    def __init__(self):
        self.reset_target()

    def reset_target(self):
        self.surrogate_forwards = 0
        self.stealth_victim_forwards = 0
        self.victim_queries = 0
        self._t0 = None
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def begin_target(self):
        self.reset_target()
        self._t0 = time.perf_counter()

    def end_target(self, target_id):
        elapsed = time.perf_counter() - self._t0 if self._t0 is not None else 0.0
        peak_mb = 0.0
        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        return {
            "target_id": int(target_id),
            "elapsed_sec": float(elapsed),
            "peak_vram_mb": float(peak_mb),
            "victim_queries": int(self.victim_queries),
            "surrogate_forwards": int(self.surrogate_forwards),
            "stealth_victim_forwards": int(self.stealth_victim_forwards),
        }

    def wrap_surrogate(self, fn):
        def wrapped(*args, **kwargs):
            self.surrogate_forwards += 1
            return fn(*args, **kwargs)

        return wrapped


def aggregate_profile_rows(rows):
    if not rows:
        empty = {"mean": 0.0, "std": 0.0, "sum": 0.0}
        return {k: dict(empty) for k in (
            "elapsed_sec", "peak_vram_mb", "victim_queries",
            "surrogate_forwards", "stealth_victim_forwards",
        )}

    def _stats(key):
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "sum": float(vals.sum()),
        }

    return {
        "elapsed_sec": _stats("elapsed_sec"),
        "peak_vram_mb": _stats("peak_vram_mb"),
        "victim_queries": _stats("victim_queries"),
        "surrogate_forwards": _stats("surrogate_forwards"),
        "stealth_victim_forwards": _stats("stealth_victim_forwards"),
    }


def write_cost_profile(path, meta, rows):
    per_target = aggregate_profile_rows(rows)
    payload = dict(meta)
    payload["n_targets"] = len(rows)
    payload["per_target"] = per_target
    payload["totals"] = {
        "elapsed_sec": per_target["elapsed_sec"]["sum"],
        "victim_queries_attack_eval": int(per_target["victim_queries"]["sum"]),
        "surrogate_forwards": int(per_target["surrogate_forwards"]["sum"]),
        "stealth_victim_forwards": int(per_target["stealth_victim_forwards"]["sum"]),
    }
    payload["rows"] = rows
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
