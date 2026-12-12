"""Write per-target attack evaluation records for multi-victim analyses."""
import json
import os


def write_per_target_log(path, meta, records):
    payload = dict(meta)
    payload["records"] = records
    payload["total_targets"] = len(records)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
