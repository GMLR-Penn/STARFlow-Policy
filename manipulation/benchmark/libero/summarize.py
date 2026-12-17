#!/usr/bin/env python3
"""Build summary.md / summary.json from the LIBERO client logs in results/<suite>.txt.

Parses the per-episode lines ("[OK] Task 3 Ep 0: SUCCESS (steps=187)") written by
evaluation/libero/libero_client.py, so a partially finished suite still gets a
partial table (marked as such). Task names come from the installed LIBERO package
when it is importable (run with the `libero` env python); otherwise task ids only.

  python summarize.py --results-dir results --out summary --num-trials 50
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
EP_RE = re.compile(r"\[(OK|FAIL)\] Task (\d+) Ep (\d+): (SUCCESS|FAILURE) \(steps=(\d+)\)")
TOTAL_RE = re.compile(r"Total success rate: (\d+)/(\d+)")


def task_names(suite: str, n: int) -> list[str]:
    try:
        from libero.libero import benchmark  # type: ignore

        bench = benchmark.get_benchmark_dict()[suite]()
        return [bench.get_task(i).language for i in range(bench.n_tasks)]
    except Exception:
        return [f"task {i}" for i in range(n)]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def parse_suite(path: Path, num_trials: int) -> dict:
    episodes = defaultdict(list)  # task_id -> [(ep, success, steps)]
    total = None
    if path.exists():
        for line in path.read_text(errors="ignore").splitlines():
            m = EP_RE.search(line)
            if m:
                episodes[int(m.group(2))].append((int(m.group(3)), m.group(4) == "SUCCESS", int(m.group(5))))
                continue
            m = TOTAL_RE.search(line)
            if m:
                total = (int(m.group(1)), int(m.group(2)))
    tasks = {}
    for tid, eps in sorted(episodes.items()):
        succ = sum(1 for _, s, _ in eps if s)
        tasks[tid] = {
            "episodes": len(eps),
            "successes": succ,
            "success_rate": succ / len(eps),
            "mean_steps_success": (sum(st for _, s, st in eps if s) / succ) if succ else None,
        }
    n_eps = sum(t["episodes"] for t in tasks.values())
    n_succ = sum(t["successes"] for t in tasks.values())
    complete = total is not None
    expected = None
    return {
        "log": str(path),
        "complete": complete,
        "episodes": n_eps,
        "successes": n_succ,
        "success_rate": (n_succ / n_eps) if n_eps else None,
        "ci95": wilson(n_succ, n_eps) if n_eps else None,
        "client_total": total,
        "tasks": tasks,
        "expected_episodes": expected,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="summary", help="prefix for <out>.md / <out>.json")
    ap.add_argument("--num-trials", type=int, default=50)
    ap.add_argument("--title", default="LIBERO benchmark: runs/context_nf_context_all_20261003/ckpt-200000 (context NF, shallow context, 1D RoPE, step 200000, score-based denoising)")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    summary = {"title": args.title, "num_trials": args.num_trials, "suites": {}}
    lines = [f"# {args.title}", ""]
    lines.append(f"Protocol: {args.num_trials} rollouts per task (init states `ep % 50`, seed 7), "
                 "max 800 steps (900 for libero_10) + 10 settle steps, replan every 5 steps, chunk of 10; "
                 "one Tweedie denoising step with sigma = 0.05 (checkpoint `noise_std`) in normalized action space.")
    lines.append("")
    lines.append("| suite | success | rate | 95% CI (Wilson) | status |")
    lines.append("|---|---|---|---|---|")

    rates = []
    for suite in SUITES:
        res = parse_suite(results_dir / f"{suite}.txt", args.num_trials)
        summary["suites"][suite] = res
        if res["episodes"]:
            lo, hi = res["ci95"]
            status = "complete" if res["complete"] else f"partial ({len(res['tasks'])}/10 tasks seen)"
            lines.append(f"| {suite} | {res['successes']}/{res['episodes']} | {100 * res['success_rate']:.1f}% "
                         f"| [{100 * lo:.1f}, {100 * hi:.1f}] | {status} |")
            if res["complete"]:
                rates.append(res["success_rate"])
        else:
            lines.append(f"| {suite} | - | - | - | not run |")
    if rates:
        mean = sum(rates) / len(rates)
        summary["mean_of_complete_suites"] = {"n_suites": len(rates), "success_rate": mean}
        lines.append(f"| **mean of {len(rates)} complete suites** | | **{100 * mean:.1f}%** | | |")
    lines.append("")

    for suite in SUITES:
        res = summary["suites"][suite]
        if not res["tasks"]:
            continue
        names = task_names(suite, 10)
        lines.append(f"## {suite}")
        lines.append("")
        lines.append("| id | task | success | rate | mean steps (success) |")
        lines.append("|---|---|---|---|---|")
        for tid, t in sorted(res["tasks"].items()):
            name = names[tid] if tid < len(names) else f"task {tid}"
            steps = f"{t['mean_steps_success']:.0f}" if t["mean_steps_success"] else "-"
            lines.append(f"| {tid} | {name} | {t['successes']}/{t['episodes']} | {100 * t['success_rate']:.0f}% | {steps} |")
        lines.append("")

    out = Path(args.out)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))
    print(f"wrote {out.with_suffix('.md')} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
