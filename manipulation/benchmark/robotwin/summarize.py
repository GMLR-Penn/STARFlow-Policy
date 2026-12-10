#!/usr/bin/env python3
"""results/<task>_w*.jsonl (+ seeds/<task>.json) -> summary.md / summary.json.

    python summarize.py <bench_dir> [--title TEXT] [--num N] [--tasks ...]

--num N restricts every task to ordinals < N (the first N official-protocol episodes). The latest
record of an ordinal counts; episodes whose latest record carries an error (the rollout did not run to
success or to the step limit) are listed but not counted as trials.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load(bench_dir: str, task: str, num: int | None) -> dict:
    recs = {}
    for path in sorted(glob.glob(os.path.join(bench_dir, "results", f"{task}_w*.jsonl"))):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if r["ordinal"] not in recs or r.get("time", 0) >= recs[r["ordinal"]].get("time", 0):
                    recs[r["ordinal"]] = r
    return {k: v for k, v in recs.items() if num is None or k < num}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench_dir")
    ap.add_argument("--title", default="RoboTwin benchmark")
    ap.add_argument("--num", type=int, default=None)
    ap.add_argument("--tasks", nargs="*", default=None, help="default: every task with results")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    tasks = a.tasks or sorted({os.path.basename(p).rsplit("_w", 1)[0] for p in glob.glob(os.path.join(a.bench_dir, "results", "*_w*.jsonl"))})
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
    summary = {"title": a.title, "num_filter": a.num, "tasks": {}, "mean_over_tasks": None, "total": None}
    rows, rates, n_tot, s_tot, e_tot = [], [], 0, 0, 0
    for task in tasks:
        recs = load(a.bench_dir, task, a.num)
        if not recs:
            continue
        ordered = [recs[k] for k in sorted(recs)]
        errors = [r for r in ordered if r.get("error")]
        rs = [r for r in ordered if not r.get("error")]
        succ = [r for r in rs if r["success"]]
        fail = [r for r in rs if not r["success"]]
        seeds_path = os.path.join(a.bench_dir, "seeds", f"{task}.json")
        expert = None
        if os.path.exists(seeds_path):
            sj = json.load(open(seeds_path))
            expert = {"expert_ok": sj["expert_ok"], "scanned": sj["scanned_contiguous"], "unstable": sj["unstable"], "expert_fail": sj["expert_fail"]}
        n = len(rs)
        rate = len(succ) / n if n else None
        if n:
            rates.append(rate)
        n_tot += n; s_tot += len(succ); e_tot += len(errors)
        info = {
            "episodes": n, "success": len(succ), "rate": rate,
            "mean_steps_success": mean([r["steps"] for r in succ]),
            "mean_steps_fail": mean([r["steps"] for r in fail]),
            "step_lim": next((r["step_lim"] for r in ordered if r.get("step_lim")), None),
            "mean_queries": mean([r["queries"] for r in rs]),
            "policy_seconds": mean([r["policy_seconds"] for r in rs if r.get("policy_seconds") is not None]),
            "denoise_step_rms": mean([r["denoise_step_rms"] for r in rs if r.get("denoise_step_rms") is not None]),
            "mean_wall_time": mean([r["wall_time"] for r in rs if r.get("wall_time")]),
            "errors": len(errors),
            "expert": expert,
            "episodes_detail": [{k: r.get(k) for k in ("ordinal", "seed", "success", "steps", "queries", "instruction", "error", "video")} for r in ordered],
        }
        summary["tasks"][task] = info
        ex = "-" if expert is None else f"{expert['expert_ok']} / {expert['scanned']}"
        rows.append(f"| {task} | {n} | {len(succ)} | {'-' if rate is None else f'{100 * rate:.0f}%'} | {f(info['mean_steps_success'], 0)} | "
                    f"{f(info['mean_steps_fail'], 0)} | {info['step_lim']} | {f(info['mean_queries'])} | {ex} | "
                    f"{f(info['policy_seconds'], 2)} | {f(info['mean_wall_time'], 0)} | {len(errors)} |")

    lines = [f"# {a.title}", ""]
    if a.num is not None:
        lines += [f"Episodes with ordinal < {a.num} only.", ""]
    if rates:
        low, high = wilson(s_tot, n_tot)
        summary["mean_over_tasks"] = sum(rates) / len(rates)
        summary["total"] = {"episodes": n_tot, "success": s_tot, "rate": s_tot / n_tot, "wilson95": [low, high], "errors": e_tot, "tasks": len(rates)}
        lines += [f"**Mean success rate over {len(rates)} tasks: {100 * summary['mean_over_tasks']:.1f}%** "
                  f"({s_tot}/{n_tot} episodes = {100 * s_tot / n_tot:.1f}%, Wilson 95% interval [{100 * low:.1f}, {100 * high:.1f}]%; "
                  f"{e_tot} errored episodes not counted)", ""]
    lines += ["| task | episodes | success | rate | mean steps (success) | mean steps (fail) | step limit | queries / ep | expert ok / scanned | "
              "policy s / query | wall s / ep | errors |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    head = len(lines)
    for task, info in summary["tasks"].items():
        lines += [f"## {task}: {info['success']}/{info['episodes']}", "", "| ordinal | seed | instruction | success | steps | queries | note |", "|---|---|---|---|---|---|---|"]
        for e in info["episodes_detail"]:
            lines.append(f"| {e['ordinal']} | {e['seed']} | {e['instruction']} | {'yes' if e['success'] else 'no'} | {e['steps']} | {e['queries']} | {e['error'] or ''} |")
        lines.append("")
    suffix = "" if a.num is None else f"_first{a.num}"
    with open(os.path.join(a.bench_dir, f"summary{suffix}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.bench_dir, f"summary{suffix}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    if not a.quiet:
        print("\n".join(lines[:head]))


if __name__ == "__main__":
    main()
