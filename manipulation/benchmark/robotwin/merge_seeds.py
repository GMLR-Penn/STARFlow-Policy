#!/usr/bin/env python3
"""Merge scan_seeds.py outputs (seeds/<task>_<start>.jsonl) into seeds/<task>.json: the first N
expert-successful seeds in seed order, numbered ordinal 0..N-1, i.e. the episodes one sequential
run of the official RoboTwin eval loop (seeds 100000, 100001, ... skipping expert failures) would
evaluate.

    python merge_seeds.py --task adjust_bottle --num 100 --seeds_dir <out>/seeds
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--num", type=int, default=100)
    ap.add_argument("--seeds_dir", required=True, help="directory of a run's scan records; <task>.json is written there")
    ap.add_argument("--start", type=int, default=100000, help="the scan must cover every seed from here on without gaps")
    a = ap.parse_args()

    recs = {}
    for path in sorted(glob.glob(os.path.join(a.seeds_dir, f"{a.task}_*.jsonl"))):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                recs[r["seed"]] = r
    seeds = sorted(recs)
    if not seeds:
        raise SystemExit(f"no scan records for {a.task} in {a.seeds_dir}")
    # contiguous coverage from --start: a gap would change which seeds are "the first N"
    covered = []
    s = a.start
    while s in recs:
        covered.append(s)
        s += 1
    chosen = [recs[x] for x in covered if recs[x]["ok"]][: a.num]
    n_unstable = sum(recs[x]["unstable"] for x in covered)
    n_fail = sum((not recs[x]["ok"]) and (not recs[x]["unstable"]) for x in covered)
    episodes = [
        {"ordinal": i, "seed": r["seed"], "instruction": r["instruction"], "info": r["info"]}
        for i, r in enumerate(chosen)
    ]
    out = os.path.join(a.seeds_dir, f"{a.task}.json")
    with open(out, "w") as f:
        json.dump({"task": a.task, "start": a.start, "scanned_contiguous": len(covered), "last_seed": covered[-1],
                   "expert_ok": len([x for x in covered if recs[x]["ok"]]), "expert_fail": n_fail,
                   "unstable": n_unstable, "episodes": episodes}, f, indent=1)
    status = "OK" if len(chosen) == a.num else f"ONLY {len(chosen)} < {a.num}: scan more seeds from {covered[-1] + 1}"
    print(f"{a.task}: {len(covered)} contiguous seeds from {a.start} ({len(covered) - n_unstable - n_fail} expert ok, "
          f"{n_fail} expert fail, {n_unstable} unstable) -> {len(episodes)} episodes in {out} [{status}]")


if __name__ == "__main__":
    main()
