"""Collateral / non-target flip metrics for graph-injection attacks.

Protocol (2-hop subgraph, matching victim eval):
  - Before: hard labels on the original-graph 2-hop neighborhood of the target.
  - After: hard labels on the same original nodes (id < n_nodes, id != target)
    inside the post-attack 2-hop eval subgraph.
  - Injected nodes (id >= n_nodes) are excluded.
"""
from __future__ import annotations

from typing import Dict, Mapping, MutableMapping, Optional


def empty_collateral_counts() -> Dict[str, int]:
    return {
        "n_scored": 0,
        "n_changed": 0,
        "n_bot_to_human": 0,
        "n_human_to_bot": 0,
        "n_targets": 0,
        "n_bot_before": 0,
        "n_human_before": 0,
    }


def accumulate_pair(
    counts: MutableMapping[str, int],
    pred_before: int,
    pred_after: int,
) -> None:
    counts["n_scored"] += 1
    if pred_before == 1:
        counts["n_bot_before"] += 1
    else:
        counts["n_human_before"] += 1
    if pred_before == pred_after:
        return
    counts["n_changed"] += 1
    if pred_before == 1 and pred_after == 0:
        counts["n_bot_to_human"] += 1
    elif pred_before == 0 and pred_after == 1:
        counts["n_human_to_bot"] += 1


def score_non_target_flips(
    before: Mapping[int, int],
    after: Mapping[int, int],
    *,
    target_id: int,
    n_nodes: int,
) -> Dict[str, int]:
    """Compare before/after hard preds on original non-target nodes."""
    out = empty_collateral_counts()
    out["n_targets"] = 1
    for gid, pb in before.items():
        gid = int(gid)
        if gid == int(target_id) or gid >= int(n_nodes):
            continue
        if gid not in after:
            continue
        accumulate_pair(out, int(pb), int(after[gid]))
    return out


def merge_collateral(dst: MutableMapping[str, int], src: Mapping[str, int]) -> None:
    for k, v in src.items():
        dst[k] = int(dst.get(k, 0)) + int(v)


def summarize_collateral(counts: Mapping[str, int]) -> Dict[str, float]:
    """Derive rates (percent) from aggregated integer counts."""
    n_scored = int(counts.get("n_scored", 0))
    n_changed = int(counts.get("n_changed", 0))
    n_targets = int(counts.get("n_targets", 0))
    n_b2h = int(counts.get("n_bot_to_human", 0))
    n_h2b = int(counts.get("n_human_to_bot", 0))
    n_bot_before = int(counts.get("n_bot_before", 0))
    n_human_before = int(counts.get("n_human_before", 0))

    def pct(num: int, den: int) -> Optional[float]:
        if den <= 0:
            return None
        return 100.0 * num / den

    return {
        "n_scored": n_scored,
        "n_changed": n_changed,
        "n_bot_to_human": n_b2h,
        "n_human_to_bot": n_h2b,
        "n_targets": n_targets,
        "n_bot_before": n_bot_before,
        "n_human_before": n_human_before,
        "flip_rate_pct": pct(n_changed, n_scored),
        "bot_to_human_rate_pct": pct(n_b2h, n_bot_before),
        "human_to_bot_rate_pct": pct(n_h2b, n_human_before),
        "mean_flips_per_target": (n_changed / n_targets) if n_targets > 0 else None,
        "mean_scored_per_target": (n_scored / n_targets) if n_targets > 0 else None,
    }
