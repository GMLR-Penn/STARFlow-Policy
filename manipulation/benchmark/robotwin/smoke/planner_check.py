#!/usr/bin/env python3
"""Is the eval env without the curobo planners (eval_robotwin.skip_curobo) the same simulator for
joint-space control? (simulator env = $CLIENT_PY)

    $CLIENT_PY benchmark/robotwin/smoke/planner_check.py curobo   <task> <seed> [task_config=demo_clean]
    $CLIENT_PY benchmark/robotwin/smoke/planner_check.py nocurobo <task> <seed> [task_config=demo_clean]

Each call runs two episodes of the task with a fixed pseudo-random joint trajectory (40 take_action
calls, grippers closing half way) and prints, per episode, the md5 of every frame of the three policy
cameras and of every joint-state vector along the way, plus the process's GPU memory. The two variants
must print the same digests.
"""
import hashlib
import os
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from eval_robotwin import CAMS, robotwin, skip_curobo  # noqa: E402

class_decorator, load_task_args, UnStableError = robotwin()
argv = sys.argv[1:]


def gpu_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return next((int(l.split(",")[1]) for l in out.strip().splitlines() if int(l.split(",")[0]) == os.getpid()), 0)


mode, task, seed = argv[0], argv[1], int(argv[2])
task_config = argv[3] if len(argv) > 3 else "demo_clean"
if mode == "nocurobo":
    skip_curobo()
args, _ = load_task_args({"task_name": task, "policy_name": "starflow", "task_config": task_config, "seed": 0})
args["eval_mode"] = True
args["render_freq"] = 0
env = class_decorator(task)
episode = 0
while episode < 2:
    try:
        env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **args)
    except UnStableError:
        env.close_env()
        seed += 1
        continue
    frames, joints = hashlib.md5(), hashlib.md5()
    rng = np.random.default_rng(seed)
    obs = env.get_obs()
    target = np.asarray(obs["joint_action"]["vector"], dtype=np.float64).copy()
    for k in range(40):
        for cam in CAMS:
            frames.update(np.ascontiguousarray(obs["observation"][cam]["rgb"]).tobytes())
        joints.update(np.asarray(obs["joint_action"]["vector"], dtype=np.float64).tobytes())
        target = target + np.r_[rng.uniform(-0.04, 0.04, 6), 0, rng.uniform(-0.04, 0.04, 6), 0]
        target[[6, 13]] = 1.0 if k < 20 else 0.0
        env.take_action(target.astype(np.float32), action_type="qpos")
        obs = env.get_obs()
    print(f"\n{mode} {task_config} {task} seed {seed}: frames {frames.hexdigest()} joints {joints.hexdigest()} "
          f"final {np.round(np.asarray(obs['joint_action']['vector']), 4).tolist()} success {env.eval_success} gpu {gpu_mib()} MiB", flush=True)
    env.close_env(clear_cache=True)
    episode += 1
    seed += 1
