#!/usr/bin/env python3
"""Is the action interface of eval_robotwin.py the one the demonstrations (= the training targets) use?
(simulator env = $CLIENT_PY)

    $CLIENT_PY benchmark/robotwin/smoke/replay_demo.py <task> <episode> [<episode> ...]

Rebuilds the scene of a demo_clean demonstration under $ROBOTWIN/data from its seed (seed.txt) with the eval client's
env (no curobo planners) and feeds the demonstration's own joint targets, state[1:], through the path the
policy's chunks take: one take_action(row, action_type="qpos") per row, rows being
[left arm 6, left gripper, right arm 6, right gripper]. The model is not involved.

If the format is right, the open-loop replay solves the task and the simulator frames stay close to the
recorded ones. Reported: success, steps, and the mean absolute pixel difference between the head-camera
frame of the simulator (after the server's JPEG round trip) and the recorded frame at the same step.
"""
import contextlib
import glob
import io
import os
import sys

sys.dont_write_bytecode = True
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, BENCH)
import cv2  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from eval_robotwin import ROBOTWIN, robotwin, skip_curobo  # noqa: E402

class_decorator, load_task_args, UnStableError = robotwin()
sys.path.insert(0, os.path.join(ROBOTWIN, "data"))
from decode_image_bit import decode_image_bit  # noqa: E402

STATE = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")
task, episodes = sys.argv[1], [int(x) for x in sys.argv[2:]]
root = os.path.join(ROBOTWIN, "data/demo_clean", task, "aloha_agilex")
seeds = [int(x) for x in open(os.path.join(root, "seed.txt")).read().split()]
skip_curobo()
args, _ = load_task_args({"task_name": task, "policy_name": "starflow", "task_config": "demo_clean", "seed": 0})
args["eval_mode"] = True
args["render_freq"] = 0
env = class_decorator(task)
quiet = io.StringIO()
for episode in episodes:
    with h5py.File(os.path.join(root, f"data/episode_{episode:07d}.hdf5"), "r") as f:
        vector = np.concatenate([f[f"state/{k}"][:] for k in STATE], axis=1).astype(np.float32)
        recorded = [decode_image_bit(f["vision/cam_head/colors"][t]) for t in range(len(vector))]
    env.setup_demo(now_ep_num=episode, seed=seeds[episode], is_test=True, **args)
    diffs, t = [], 0
    while True:
        obs = env.get_obs()
        if t < len(recorded):
            frame = cv2.imdecode(cv2.imencode(".jpg", np.ascontiguousarray(obs["observation"]["head_camera"]["rgb"]))[1], cv2.IMREAD_COLOR)
            diffs.append(np.abs(frame.astype(np.int16) - recorded[t].astype(np.int16)).mean())
        if t == 0:
            start_gap = np.abs(np.asarray(obs["joint_action"]["vector"]) - vector[0]).max()
        if env.eval_success or t + 1 >= len(vector):
            break
        with contextlib.redirect_stdout(quiet):
            env.take_action(vector[t + 1], action_type="qpos")
        t += 1
    print(f"\n{task} episode {episode} (seed {seeds[episode]}, {len(vector)} recorded frames): replay "
          f"{'SUCCESS' if env.eval_success else 'no success'} after {env.take_action_cnt} actions | "
          f"|initial joint state - state[0]| max {start_gap:.4f} | head frame vs recording, mean abs diff (0-255): "
          f"first {diffs[0]:.2f}, mean {np.mean(diffs):.2f}, last {diffs[-1]:.2f}", flush=True)
    env.close_env(clear_cache=True)
