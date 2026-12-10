#!/usr/bin/env python3
"""Expert check of a RoboTwin seed range (simulator env = $CLIENT_PY), the first half of the official
eval protocol of RoboTwin/scripts/eval_policy_xpolicylab.py::eval_remote_policy:

    for each seed: setup_demo(seed, is_test=True); info = play_once(); ok = plan_success and check_success()

Writes one JSON line per seed to --out: seed, ok, plan_success, unstable, episode info, the instruction
the official loop would use (build_instruction(args, info, <eval_instruction of the task config: "seen"
for demo_clean, "unseen" for demo_randomized>, test_num=100, seed)) and timings.
Seed ranges are independent, so several scans can run in parallel; merge_seeds.py then keeps the
first N successful seeds in seed order (= what one sequential official run would evaluate).

    python scan_seeds.py --task adjust_bottle --start 100000 --count 400 --stop_after_ok 10 --out seeds/adjust_bottle_100000.jsonl

--stop_after_ok N ends the scan at the first seed that brings the file to N successful seeds, so the
file covers the range from --start without gaps up to exactly the seeds merge_seeds.py needs. Re-running
continues after the last seed in the file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

ROBOTWIN = os.environ.get("ROBOTWIN") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "RoboTwin"))
OUT_CWD = os.getcwd()
os.chdir(ROBOTWIN)  # relative asset paths inside RoboTwin
for p in (ROBOTWIN, os.path.join(ROBOTWIN, "scripts"), os.path.join(ROBOTWIN, "description", "utils")):
    sys.path.insert(0, p)
from eval_policy_xpolicylab import build_instruction, class_decorator, load_task_args, resolve_eval_instruction  # noqa: E402
from envs.utils.create_actor import UnStableError  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task_config", default="demo_clean")
    ap.add_argument("--instruction_type", default=None, choices=["seen", "unseen"], help="default: eval_instruction of the task config")
    ap.add_argument("--test_num", type=int, default=100, help="max_descriptions of the instruction generator (official: test_num)")
    ap.add_argument("--clear_cache_freq", type=int, default=5)
    ap.add_argument("--stop_after_ok", type=int, default=None, help="stop once the file holds this many successful seeds")
    a = ap.parse_args()
    out = a.out if os.path.isabs(a.out) else os.path.join(OUT_CWD, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done, n_ok = set(), 0
    if os.path.exists(out):
        records = [json.loads(l) for l in open(out) if l.strip()]
        done = {r["seed"] for r in records}
        n_ok = sum(bool(r["ok"]) for r in records)
    if a.stop_after_ok is not None and n_ok >= a.stop_after_ok:
        print(f"[{a.task}] {n_ok} successful seeds already in {out}", flush=True)
        return

    usr_args = {"task_name": a.task, "policy_name": "starflow", "task_config": a.task_config, "seed": 0}
    args, _ = load_task_args(usr_args)
    args["eval_mode"] = True
    args["render_freq"] = 0
    instruction_type = resolve_eval_instruction({"instruction_type": a.instruction_type}, args)
    print(f"[{a.task}] task config {a.task_config}, {instruction_type} instructions", flush=True)
    env = class_decorator(a.task)
    for i, seed in enumerate(range(a.start, a.start + a.count)):
        if seed in done:
            continue
        rec = {"task": a.task, "task_config": a.task_config, "instruction_type": instruction_type, "seed": seed, "ok": False, "plan_success": None, "unstable": False, "error": None,
               "info": None, "instruction": None, "t_setup": None, "t_play": None}
        t0 = time.time()
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            rec["t_setup"] = round(time.time() - t0, 2)
            t1 = time.time()
            episode_info = env.play_once()
            rec["t_play"] = round(time.time() - t1, 2)
            rec["plan_success"] = bool(env.plan_success)
            rec["ok"] = bool(env.plan_success and env.check_success())
            rec["info"] = episode_info
            if rec["ok"]:
                rec["instruction"] = build_instruction(args, episode_info, instruction_type, a.test_num, seed)
        except UnStableError as e:
            rec["unstable"] = True
            rec["error"] = str(e)[:200]
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            traceback.print_exc()
        finally:
            try:
                env.close_env(clear_cache=((i + 1) % a.clear_cache_freq == 0))
            except Exception:  # noqa: BLE001
                pass
        n_ok += int(rec["ok"])
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{a.task}] seed {seed}: ok={rec['ok']} plan={rec['plan_success']} unstable={rec['unstable']} "
              f"setup {rec['t_setup']}s play {rec['t_play']}s ({n_ok} ok so far) {rec['error'] or ''}", flush=True)
        if a.stop_after_ok is not None and n_ok >= a.stop_after_ok:
            break


if __name__ == "__main__":
    main()
