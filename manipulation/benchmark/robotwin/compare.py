#!/usr/bin/env python3
"""One benchmarked checkpoint against others on the same episodes (same seeds and instructions per task and
setting). Standard library only.

    python benchmark/robotwin/compare.py experiments/<run>/benchmark/ckpt-<step> [--against [label=]DIR ...] [--num 10]

A benchmark directory holds <setting>/results/<task>_w*.jsonl (what run.sh writes to
experiments/<run>/benchmark/<ckpt>/). Compared against: every sibling directory ckpt-* with results
(--no_siblings turns that off) plus the --against directories; a directory is labelled by its name unless
label= is given, e.g. for the results that lie directly in a benchmark directory:

    python benchmark/robotwin/compare.py experiments/<run>/benchmark/ckpt-94000 --against ckpt-28000=experiments/<run>/benchmark

Only ordinals below --num are compared (default 10: the episodes every published number shares). Writes
comparison.md / .json to the directory of the first argument (--out): per setting the success of every
checkpoint on the episodes all of them finished, the paired outcomes of this checkpoint against each other
one with an exact McNemar test, and the per-task counts. Episodes with an error in any checkpoint, or whose
seed or instruction differ, are left out.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial test on the discordant pairs (b: only A succeeds, c: only B succeeds)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(bench_dir: str, num: int) -> dict[str, dict[int, dict]]:
    """task -> ordinal -> latest record without an error, ordinals below num."""
    out: dict[str, dict[int, dict]] = {}
    for path in sorted(glob.glob(os.path.join(bench_dir, "results", "*_w*.jsonl"))):
        task = os.path.basename(path).rsplit("_w", 1)[0]
        recs = out.setdefault(task, {})
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if r["ordinal"] < num and (r["ordinal"] not in recs or r.get("time", 0) >= recs[r["ordinal"]].get("time", 0)):
                    recs[r["ordinal"]] = r
    return {t: {k: v for k, v in recs.items() if not v.get("error")} for t, recs in out.items()}


def labelled(spec: str) -> tuple[str, str]:
    """"[label=]dir" -> (label, absolute dir)."""
    label, sep, path = spec.partition("=")
    if not sep:
        path, label = spec, os.path.basename(os.path.normpath(os.path.abspath(spec)))
    return label, os.path.abspath(path)


def step_order(label: str):
    match = re.fullmatch(r"ckpt-(\d+)", label)
    return (0, int(match.group(1)), label) if match else (1, 0, label)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("this", help="[label=]benchmark directory of the checkpoint to report on")
    ap.add_argument("--against", nargs="*", default=[], help="[label=]benchmark directories to compare with")
    ap.add_argument("--no_siblings", action="store_true", help="do not add the ckpt-* directories next to `this`")
    ap.add_argument("--num", type=int, default=10)
    ap.add_argument("--settings", nargs="*", default=["demo_clean", "demo_randomized"])
    ap.add_argument("--out", default=None, help="directory for comparison.md / .json (default: `this`)")
    a = ap.parse_args()

    this, this_dir = labelled(a.this)
    dirs = {this: this_dir}
    for spec in a.against:
        label, path = labelled(spec)
        if dirs.setdefault(label, path) != path:
            raise SystemExit(f"two directories labelled {label}: {dirs[label]} and {path}")
    if not a.no_siblings:
        for path in glob.glob(os.path.join(os.path.dirname(this_dir), "ckpt-*")):
            if os.path.isdir(path) and os.path.abspath(path) not in dirs.values():
                dirs.setdefault(os.path.basename(path), os.path.abspath(path))
    names = sorted(dirs, key=step_order)
    out_dir = a.out or this_dir

    earlier = [n for n in names if n != this]
    lines = [f"# {this} against {', '.join(earlier) or 'nothing'}, same episodes (ordinals below {a.num})", ""]
    summary: dict = {}
    per_task: dict[str, dict[str, dict]] = {}
    for setting in a.settings:
        res = {n: load(os.path.join(dirs[n], setting), a.num) for n in names}
        used = [n for n in names if res[n]]  # checkpoints with results in this setting
        if this not in used:
            lines += [f"## {setting}", "", "no results yet", ""]
            continue
        succ = {n: 0 for n in used}
        pairs = mismatched = 0
        outcome = {n: {"both": 0, "only_this": 0, "only_other": 0, "neither": 0, "up": 0, "down": 0, "equal": 0} for n in used if n != this}
        for task in sorted(res[this]):
            k = {n: 0 for n in used}
            n_task = 0
            for o in sorted(res[this][task]):
                recs = {n: res[n].get(task, {}).get(o) for n in used}
                if any(r is None for r in recs.values()):
                    continue
                ref = recs[this]
                if any(r["seed"] != ref["seed"] or r["instruction"] != ref["instruction"] for r in recs.values()):
                    mismatched += 1
                    continue
                n_task += 1
                for n in used:
                    k[n] += bool(recs[n]["success"])
                for n in outcome:
                    s_this, s_other = bool(ref["success"]), bool(recs[n]["success"])
                    outcome[n]["both" if s_this and s_other else "only_this" if s_this else "only_other" if s_other else "neither"] += 1
            if not n_task:
                continue
            per_task.setdefault(task, {})[setting] = {"episodes": n_task, **k}
            pairs += n_task
            for n in used:
                succ[n] += k[n]
            for n in outcome:
                outcome[n]["up" if k[this] > k[n] else "down" if k[this] < k[n] else "equal"] += 1
        if not pairs:
            lines += [f"## {setting}", "", "no paired episodes yet", ""]
            continue
        n_tasks = len([t for t in per_task if setting in per_task[t]])
        summary[setting] = {"paired_episodes": pairs, "tasks": n_tasks, "mismatched_episodes": mismatched, "checkpoints": {}, "against": {}}
        lines += [f"## {setting}", "",
                  f"{pairs} episodes over {n_tasks} tasks finished by every checkpoint"
                  + (f" ({mismatched} episodes with a different seed or instruction left out)" if mismatched else "") + ".", "",
                  "| checkpoint | success | rate | Wilson 95 % |", "|---|---|---|---|"]
        for n in used:
            lo, hi = wilson(succ[n], pairs)
            summary[setting]["checkpoints"][n] = {"success": succ[n], "rate": succ[n] / pairs, "wilson95": [lo, hi]}
            name = f"**{n}**" if n == this else n
            lines.append(f"| {name} | {succ[n]} / {pairs} | {100 * succ[n] / pairs:.1f} % | {100 * lo:.1f} - {100 * hi:.1f} % |")
        lines.append("")
        for n, o in outcome.items():
            p = mcnemar_exact(o["only_other"], o["only_this"])
            summary[setting]["against"][n] = {**o, "mcnemar_exact_p": p}
            lines += [f"Against {n}: both succeed {o['both']}, only {this} {o['only_this']}, only {n} {o['only_other']}, neither {o['neither']}; "
                      f"exact McNemar test on the {o['only_this'] + o['only_other']} discordant episodes: p = {p:.2g}. "
                      f"Tasks: {this} higher on {o['up']}, lower on {o['down']}, equal on {o['equal']}.", ""]
    settings = [s for s in a.settings if s in summary]
    if settings:
        short = lambda n: n.split("-", 1)[1] if n.startswith("ckpt-") else n  # noqa: E731
        cols = [(s, n) for s in settings for n in summary[s]["checkpoints"]]
        lines += ["## Per task (successes on the episodes finished by every checkpoint)", "",
                  "| task | " + " | ".join(f"{s} {short(n)}" for s, n in cols) + " |", "|---|" + "---|" * len(cols)]
        for task in sorted(per_task):
            cells = []
            for s, n in cols:
                d = per_task[task].get(s)
                cells.append("-" if d is None else f"{d[n]}/{d['episodes']}")
            lines.append(f"| {task} | " + " | ".join(cells) + " |")
        lines.append("")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "comparison.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "comparison.json"), "w") as fh:
        json.dump({"num": a.num, "checkpoint": this, "directories": dirs, "settings": summary, "per_task": per_task}, fh, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
