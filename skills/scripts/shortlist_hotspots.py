#!/usr/bin/env python3
"""Select main-model experiments from the union of size and GEMM hotspots."""

import argparse
import json
import math
from pathlib import Path


def shortlist(groups, top, budget, objective):
    if top < 1 or budget < 0 or objective not in ("size", "latency"):
        raise ValueError("Expected a positive ranking depth, nonnegative budget and supported objective")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Expected a mapping of disjoint physical groups")
    eligible = []
    for name, row in groups.items():
        if type(row["payload_bytes"]) is not int or row["payload_bytes"] < 0 or type(row["eligible"]) is not bool:
            raise ValueError(f"{name}: expected actual tensor bytes and an eligibility decision")
        for key in ("weighted_gemm_us", "saved_bytes", "saved_us"):
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"{name}: invalid {key}")
        if row.get("weighted_gemm_us") is not None and row["weighted_gemm_us"] < 0:
            raise ValueError(f"{name}: negative baseline time")
        if row["eligible"]:
            eligible.append(name)

    def ranked(names, key):
        measured = (name for name in names if (groups[name].get(key) or 0) > 0)
        return sorted(measured, key=lambda name: (-groups[name][key], name))

    size = ranked(eligible, "payload_bytes")[:top]
    time = ranked(eligible, "weighted_gemm_us")[:top]
    hotspots = set(size) | set(time)
    gain = "saved_bytes" if objective == "size" else "saved_us"
    choices = ranked(hotspots, gain)[:budget]
    return {"size_hotspots": size, "time_hotspots": time, "selected": choices,
            "pending_gain_evidence": sorted(name for name in hotspots if groups[name].get(gain) is None)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("--top", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--objective", choices=("size", "latency"), required=True)
    args = parser.parse_args()
    print(json.dumps(shortlist(json.loads(args.groups.read_text()), args.top, args.budget, args.objective),
                     ensure_ascii=False, indent=2))
