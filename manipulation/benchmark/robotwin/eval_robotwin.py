#!/usr/bin/env python3
"""RoboTwin eval client (simulator env = $CLIENT_PY) for the joint-space starflow policy served by
serve_starflow_robotwin.py.

    $CLIENT_PY benchmark/robotwin/eval_robotwin.py --task adjust_bottle --task_config demo_randomized --out_dir <out> --max_episodes 10

The RoboTwin 2.0 checkout is $ROBOTWIN (default: RoboTwin next to this repository).

The process started this way only schedules: every --episodes_per_process episodes (default 1) run in a
child process of this same script with its own SAPIEN env (see "GPU memory" below).

Protocol (the policy half of RoboTwin/scripts/eval_policy_xpolicylab.py::eval_remote_policy with
action_type "joint"; the expert-check half is scan_seeds.py + merge_seeds.py, whose seeds/<task>.json
this reads):
  * the --task_config task config (demo_randomized or demo_clean), aloha-agilex, eval_mode (step_lim from
    _eval_step_limit.yml; unseen background textures where the config randomizes them), is_test
  * the instruction the official loop builds for the seed (seeds/<task>.json; "unseen" for demo_randomized)
  * each query: get_obs() -> the raw 320x240 frames of head_camera, left_camera, right_camera and the
    instruction -> server -> [50, 14] absolute joint targets [left arm 6, left gripper, right arm 6,
    right gripper]; the first --exec_steps rows (default: all 50) are executed open-loop, one
    take_action(row, action_type="qpos") each, then re-observe and re-query. No proprioception is sent.
  * success = env.eval_success (check_success() during execution); the episode ends at step_lim
    take_action calls
  * the latent of query q of an episode is seeded with seed * 1000 + q, so an episode is reproducible
    on its own, whatever ran before it

GPU memory. The benchmark was written for one 16 GB GPU that the simulator shares with the 9 GB policy,
hence two measures, neither of which changes a rollout (smoke/planner_check.py: bit-identical frames and
joint states):
  * the env is built without the curobo motion planners (--curobo keeps them, +1.7 GB). Joint-space
    control never calls them: take_action("qpos") uses the mplib TOPP planners, and the only other
    planner call is plan_grippers (a linspace), which the stand-in provides;
  * one process per episode: a SAPIEN env takes 2.6-2.8 GB in its first episode and 3.1-3.9 GB from the
    second one on, whatever is cleared in between. --episodes_per_process N reuses a process for N
    episodes (as the official loop does) when the GPU has the room; a new process costs a few seconds.

Results: results/<task>_w<worker>.jsonl, one line per episode attempt; the latest line of an ordinal
counts. Re-running skips the ordinals whose latest line has no error; an episode whose rollout raised
(or whose process died) is run again, up to --retries times within one call. Videos:
videos/<task>/ep<ordinal>_seed<seed>_<success|failure>.mp4 (head camera, one frame per take_action call,
10 fps).
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import os
import sys
import time
import traceback

import subprocess

import numpy as np

BENCH = os.path.dirname(os.path.abspath(__file__))
ROBOTWIN = os.environ.get("ROBOTWIN") or os.path.abspath(os.path.join(BENCH, "..", "..", "..", "..", "RoboTwin"))
CAMS = ("head_camera", "left_camera", "right_camera")


def robotwin():
    """Import the simulator (SAPIEN, torch, curobo modules); only the per-episode processes do."""
    os.chdir(ROBOTWIN)  # relative asset paths inside RoboTwin
    for p in (ROBOTWIN, os.path.join(ROBOTWIN, "scripts"), os.path.join(ROBOTWIN, "description", "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from envs.utils.create_actor import UnStableError
    from eval_policy_xpolicylab import class_decorator, load_task_args

    return class_decorator, load_task_args, UnStableError


def skip_curobo() -> None:
    """Build the robot with the mplib (TOPP) planners only; see the module docstring."""
    from envs.robot import robot as robot_module
    from envs.robot.planner import MplibPlanner

    class GripperOnly:
        """CuroboPlanner.plan_grippers, the one planner call joint-space evaluation makes."""

        def plan_grippers(self, now_val, target_val):
            num_step = 200
            return {"num_step": num_step, "per_step": (target_val - now_val) / num_step,
                    "result": np.linspace(now_val, target_val, num_step)}

    def set_planner(self, scene=None):
        if getattr(self, "left_mplib_planner", None) is not None:
            return  # Robot.reset() asks again every episode; the original keeps its first planners too
        self.communication_flag = False  # one robot file for both arms (aloha-agilex): in-process planners
        self.left_planner, self.right_planner = GripperOnly(), GripperOnly()
        self.left_mplib_planner = MplibPlanner(
            self.left_urdf_path, self.left_srdf_path, self.left_move_group, self.left_entity_origion_pose,
            self.left_entity, self.left_planner_type, scene)
        self.right_mplib_planner = MplibPlanner(
            self.right_urdf_path, self.right_srdf_path, self.right_move_group, self.right_entity_origion_pose,
            self.right_entity, self.right_planner_type, scene)

    robot_module.Robot.set_planner = set_planner


def enc(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    return {"__ndarray__": True, "data": a.tobytes(), "dtype": str(a.dtype), "shape": list(a.shape)}


class PolicyClient:
    def __init__(self, host: str, port: int):
        import msgpack
        from websockets.sync.client import connect

        self.msgpack = msgpack
        self.ws = connect(f"ws://{host}:{port}", max_size=None, compression=None, open_timeout=60, ping_interval=None)
        self.meta = self.msgpack.unpackb(self.ws.recv(), raw=False)

    def infer(self, obs: dict, prompt: str, seed: int) -> dict:
        request = {"images": {c: enc(obs["observation"][c]["rgb"]) for c in CAMS}, "prompt": prompt, "seed": int(seed)}
        self.ws.send(self.msgpack.packb(request, use_bin_type=True))
        reply = self.ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"server: {reply}")
        reply = self.msgpack.unpackb(reply, raw=False)
        reply["actions"] = np.asarray(reply["actions"], dtype=np.float32)
        return reply

    def close(self):
        self.ws.close()


def latest_records(results_dir: str, task: str) -> dict:
    """ordinal -> its latest record."""
    last = {}
    for path in sorted(glob.glob(os.path.join(results_dir, f"{task}_w*.jsonl"))):
        for line in open(path):
            if line.strip():
                rec = json.loads(line)
                if rec["ordinal"] not in last or rec.get("time", 0) >= last[rec["ordinal"]].get("time", 0):
                    last[rec["ordinal"]] = rec
    return last


def schedule(a, episodes: list, out_path: str) -> int:
    """Run the pending episodes in child processes; returns the number of episodes left with an error."""
    results_dir = os.path.dirname(out_path)

    def pending():
        last = latest_records(results_dir, a.task)
        return [e for e in episodes if e["ordinal"] % a.num_workers == a.worker
                and (e["ordinal"] not in last or last[e["ordinal"]].get("error"))]

    todo = pending()
    print(f"[{a.task} w{a.worker}/{a.num_workers}] {len(todo)} episodes to run ({len(episodes) - len(todo)} already done of {len(episodes)})", flush=True)
    for attempt in range(1 + a.retries):
        if attempt and todo:
            print(f"[{a.task} w{a.worker}] pass {attempt + 1}: {len(todo)} errored episodes again", flush=True)
        for start in range(0, len(todo), a.episodes_per_process):
            group = [e["ordinal"] for e in todo[start : start + a.episodes_per_process]]
            began = time.time()
            code = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), *sys.argv[1:],
                                   "--ordinals", ",".join(map(str, group))]).returncode
            last = latest_records(results_dir, a.task)
            for e in todo[start : start + a.episodes_per_process]:
                if last.get(e["ordinal"], {}).get("time", 0) < began:  # the process died before writing the record
                    rec = {"task": a.task, "ordinal": e["ordinal"], "seed": e["seed"], "instruction": e["instruction"],
                           "success": False, "steps": 0, "queries": 0, "step_lim": None, "wall_time": round(time.time() - began, 1),
                           "error": f"episode process exited with code {code} without a record", "time": round(time.time(), 1)}
                    with open(out_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"[{a.task} w{a.worker}] ep {e['ordinal']} seed {e['seed']}: {rec['error']}", flush=True)
        todo = pending()
        if not todo:
            break
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", default=None, help="seeds/<task>.json from merge_seeds.py (default: <out_dir>/seeds/<task>.json)")
    ap.add_argument("--out_dir", required=True, help="results/, videos/ (and by default seeds/) of this run")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8330)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--exec_steps", type=int, default=50, help="actions executed per query (<= the chunk length, 50)")
    ap.add_argument("--max_episodes", type=int, default=None, help="cap on the task's episodes (ordinals < cap)")
    ap.add_argument("--video_per_task", type=int, default=-1, help="-1: every episode")
    ap.add_argument("--task_config", default="demo_clean")
    ap.add_argument("--clear_cache_freq", type=int, default=1, help="free SAPIEN's GPU caches every N episodes (official: 5)")
    ap.add_argument("--curobo", action="store_true", help="keep the curobo planners (+1.7 GB of GPU memory, never called)")
    ap.add_argument("--episodes_per_process", type=int, default=1, help="episodes per SAPIEN process (see the module docstring)")
    ap.add_argument("--retries", type=int, default=1, help="extra passes over episodes that ended with an error")
    ap.add_argument("--ordinals", default=None, help="(internal) run exactly these ordinals in this process")
    a = ap.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)  # robotwin() changes the working directory before the episodes

    seeds_path = a.seeds or os.path.join(a.out_dir, "seeds", f"{a.task}.json")
    episodes = json.load(open(seeds_path))["episodes"]
    if a.max_episodes is not None:
        episodes = [e for e in episodes if e["ordinal"] < a.max_episodes]
    results_dir = os.path.join(a.out_dir, "results")
    video_dir = os.path.join(a.out_dir, "videos", a.task)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"{a.task}_w{a.worker}.jsonl")
    if a.ordinals is None:
        sys.exit(1 if schedule(a, episodes, out_path) else 0)

    import imageio

    wanted = {int(k) for k in a.ordinals.split(",")}
    mine = [e for e in episodes if e["ordinal"] in wanted]
    client = PolicyClient(a.host, a.port)
    horizon = int(client.meta["action_horizon"])
    exec_steps = min(a.exec_steps, horizon)
    if min(wanted) == 0:
        print(f"server: {client.meta}\nexec_steps {exec_steps} of {horizon}", flush=True)

    class_decorator, load_task_args, UnStableError = robotwin()
    if not a.curobo:
        skip_curobo()
    usr_args = {"task_name": a.task, "policy_name": "starflow", "task_config": a.task_config, "seed": 0}
    args, _ = load_task_args(usr_args)
    args["eval_mode"] = True
    args["render_freq"] = 0
    env = class_decorator(a.task)
    quiet = io.StringIO()  # take_action prints a "step: k / N" line per call

    n_done, n_errors = 0, 0
    for ep in mine:
        ordinal, seed, instruction = ep["ordinal"], ep["seed"], ep["instruction"]
        rec = {"task": a.task, "ordinal": ordinal, "seed": seed, "instruction": instruction, "success": False,
               "steps": 0, "queries": 0, "exec_steps": exec_steps, "error": None, "wall_time": None, "step_lim": None,
               "policy_seconds": None, "nll_sampled": None, "denoise_step_rms": None}
        t0 = time.time()
        seconds, nlls, rms = [], [], []
        record = a.video_per_task < 0 or ordinal < a.video_per_task
        tmp_video = os.path.join(video_dir, f"ep{ordinal:03d}_seed{seed}_running.mp4")
        writer = None

        def put(obs):
            nonlocal writer
            if not record:
                return
            if writer is None:
                writer = imageio.get_writer(tmp_video, fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=None)
            writer.append_data(obs["observation"]["head_camera"]["rgb"])

        try:
            env.setup_demo(now_ep_num=ordinal, seed=seed, is_test=True, **args)
            env.set_instruction(instruction)
            rec["step_lim"] = int(env.step_lim)
            while not (env.eval_success or env.take_action_cnt >= env.step_lim):
                obs = env.get_obs()
                put(obs)
                reply = client.infer(obs, instruction, seed * 1000 + rec["queries"])
                rec["queries"] += 1
                seconds.append(reply["seconds"])
                nlls.append(reply["nll_sampled"])
                rms.append(reply["step_rms"])
                rows = reply["actions"][:exec_steps]
                for i, row in enumerate(rows):
                    with contextlib.redirect_stdout(quiet):
                        env.take_action(row, action_type="qpos")
                    if env.eval_success or env.take_action_cnt >= env.step_lim or i + 1 == len(rows):
                        break
                    obs = env.get_obs()  # the official loop observes after every action
                    put(obs)
                quiet.seek(0)
                quiet.truncate(0)
            rec["success"] = bool(env.eval_success)
            rec["steps"] = int(env.take_action_cnt)
            put(env.get_obs())
        except UnStableError as e:
            rec["error"] = f"UnStableError: {e}"[:300]
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            traceback.print_exc()
        finally:
            try:
                env.close_env(clear_cache=((n_done + 1) % a.clear_cache_freq == 0))
            except Exception:  # noqa: BLE001
                pass
        n_done += 1
        n_errors += int(bool(rec["error"]))
        rec["wall_time"] = round(time.time() - t0, 1)
        rec["time"] = round(time.time(), 1)
        if seconds:
            rec["policy_seconds"] = round(float(np.mean(seconds)), 3)
            rec["nll_sampled"] = round(float(np.mean(nlls)), 1)
            rec["denoise_step_rms"] = round(float(np.mean(rms)), 4)
        if writer is not None:
            writer.close()
            tag = "error" if rec["error"] else ("success" if rec["success"] else "failure")
            path = os.path.join(video_dir, f"ep{ordinal:03d}_seed{seed}_{tag}.mp4")
            os.replace(tmp_video, path)
            rec["video"] = os.path.relpath(path, a.out_dir)
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{a.task} w{a.worker}] ep {ordinal} seed {seed}: {'SUCCESS' if rec['success'] else 'fail'} "
              f"steps {rec['steps']}/{rec['step_lim']} queries {rec['queries']} {rec['wall_time']}s "
              f"(policy {rec['policy_seconds']}s/query, denoise step rms {rec['denoise_step_rms']}) {rec['error'] or ''}", flush=True)
    client.close()
    sys.exit(1 if n_errors else 0)


if __name__ == "__main__":
    main()
