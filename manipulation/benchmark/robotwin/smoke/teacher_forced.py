#!/usr/bin/env python3
"""Offline check on local demo_clean demonstrations (no simulator): does the benchmark's inference path
match what the checkpoint was trained on?

    $SERVER_PY benchmark/robotwin/smoke/teacher_forced.py --checkpoint runs/<run>/ckpt-<step>

Frames come from $ROBOTWIN/data/demo_clean/<task>/aloha_agilex (XPolicyLab layout: vision/cam_*/colors,
state/*_joint_states); state[t] is joint_action/vector[t] of the layout the model was trained on, so the
target of frame t is state[t+1 : t+51], padded with the last row.

A. Likelihood of the demonstrated chunk (+ N(0, noise_std^2), the training objective) under variants of
   the image path. The training path should be at or near the minimum; the controls (swapped wrist
   cameras, instruction of another task, no images) show how much the likelihood reacts to a wrong input.
B. Sampled chunks against the demonstration: raw sample, after the score step, and the z = 0 chunk.
C. Round trip: sample(encode(a)) - a, i.e. how exactly the KV-cached sampler inverts the likelihood pass
   in this precision.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
ROBOTWIN = Path(os.environ.get("ROBOTWIN") or BENCH.parents[3] / "RoboTwin")
sys.path.insert(0, str(ROBOTWIN / "data"))

import cv2  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from decode_image_bit import decode_image_bit  # noqa: E402  (the reference decoder, returns RGB)

from starflow_infer import StarFlowRunner, crop_box, prepare_images  # noqa: E402

CAMERAS = {"head_camera": "cam_head", "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist"}
STATE = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")


def load_frames(tasks, episodes_per_task, frames_per_episode, horizon, rng):
    samples = []
    for task in tasks:
        root = ROBOTWIN / "data/demo_clean" / task / "aloha_agilex"
        paths = sorted(glob.glob(str(root / "data/episode_*.hdf5")))
        for path in [paths[i] for i in rng.choice(len(paths), episodes_per_task, replace=False)]:
            seen = json.loads((root / "instruction" / (Path(path).stem + ".json")).read_text())["seen"]
            with h5py.File(path, "r") as f:
                vector = np.concatenate([f[f"state/{k}"][:] for k in STATE], axis=1).astype(np.float64)
                length = len(vector)
                for t in sorted(rng.choice(length - 1, frames_per_episode, replace=False).tolist()):
                    chunk = vector[t + 1 : t + 1 + horizon]
                    chunk = np.concatenate([chunk, np.repeat(chunk[-1:], horizon - len(chunk), axis=0)])
                    frames = [decode_image_bit(f[f"vision/{cam}/colors"][t]) for cam in CAMERAS.values()]
                    samples.append({"task": task, "episode": Path(path).stem, "t": t, "length": length, "frames": frames,
                                    "chunk": chunk, "instruction": seen[int(rng.integers(len(seen)))]})
    return samples


def pixels_for(frames, variant, size):
    if variant == "no_images":
        return torch.zeros(len(frames), 3, *size, dtype=torch.uint8)
    if variant == "swap_wrists":
        frames = [frames[0], frames[2], frames[1]]
        variant = "crop_linear"
    if variant == "crop_floor_linear":  # floor instead of round for the crop box
        out = []
        for image in frames:
            h, w = image.shape[:2]
            ch, cw = int(h * math.sqrt(0.9)), int(w * math.sqrt(0.9))
            crop = image[(h - ch) // 2 : (h - ch) // 2 + ch, (w - cw) // 2 : (w - cw) // 2 + cw]
            out.append(torch.from_numpy(cv2.resize(crop, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1))
        return torch.stack(out)
    if variant == "resize_crop_resize_linear":  # resize to the model size first, crop there, resize back
        out = []
        for image in frames:
            big = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
            top, left, ch, cw = crop_box(*size)
            out.append(torch.from_numpy(cv2.resize(big[top : top + ch, left : left + cw], (size[1], size[0]),
                                                   interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1))
        return torch.stack(out)
    if variant.startswith("area"):  # crop of another area fraction
        return prepare_images(frames, size, center_crop=True, interpolation="linear", crop_area=float(variant[4:]) / 100)
    crop, interpolation = variant.split("_")
    return prepare_images(frames, size, center_crop=crop == "crop", interpolation=interpolation)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--episodes_per_task", type=int, default=5)
    ap.add_argument("--frames_per_episode", type=int, default=6)
    ap.add_argument("--sample_frames", type=int, default=84, help="frames used for B and C")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    tasks = a.tasks or sorted(p.name for p in (ROBOTWIN / "data/demo_clean").iterdir() if p.is_dir())
    runner = StarFlowRunner.from_checkpoint(a.checkpoint)
    size, horizon, dim = tuple(runner.config.image_size), runner.horizon, runner.action_dim
    normalizer, sigma = runner.normalizer, runner.noise_std
    samples = load_frames(tasks, a.episodes_per_task, a.frames_per_episode, horizon, rng)
    print(f"{len(samples)} frames from {len(tasks)} tasks ({', '.join(tasks)}), {a.episodes_per_task} episodes each")

    def prompt(instruction):
        batch = runner.processor([instruction])
        return batch["input_ids"].to(runner.device), batch["attention_mask"].to(runner.device)

    def state_for(sample, variant, instruction=None):
        ids, mask = prompt(instruction or sample["instruction"])
        return runner.encode_prefix(ids, mask, pixels_for(sample["frames"], variant, size).unsqueeze(0).to(runner.device))

    # ---- A: likelihood under image-path variants ---------------------------------------------------
    variants = ["crop_linear", "crop_area", "crop_cubic", "crop_lanczos", "crop_floor_linear", "resize_crop_resize_linear",
                "area85", "area95", "plain_linear", "swap_wrists", "wrong_instruction", "no_images"]
    noise = torch.Generator().manual_seed(a.seed)
    nll = {v: [] for v in variants}
    for i, s in enumerate(samples):
        target = torch.from_numpy(normalizer.normalize(s["chunk"]))[None]
        noisy = (target + sigma * torch.randn(target.shape, generator=noise)).to(runner.device)
        other = samples[(i + len(samples) // 2) % len(samples)]
        for v in variants:
            if v == "wrong_instruction":
                wrong = next(x for x in samples[::-1] if x["task"] != s["task"])["instruction"] if len(tasks) > 1 else "do nothing"
                state = state_for(s, "crop_linear", wrong)
            else:
                state = state_for(s, v)
            with torch.no_grad():
                value, _ = runner.nll(state, noisy)
            nll[v].append(float(value[0]) / (horizon * dim))
        del other
    base = np.asarray(nll["crop_linear"])
    print("\nA. NLL of the noised demonstration, nats per dimension (lower is better); paired difference to crop_linear")
    print(f"   {'variant':28s} {'mean':>9s} {'diff':>9s} {'stderr':>8s} {'worse on':>9s}")
    for v in variants:
        x = np.asarray(nll[v])
        d = x - base
        print(f"   {v:28s} {x.mean():9.4f} {d.mean():+9.4f} {d.std(ddof=1) / math.sqrt(len(d)):8.4f} {100 * (d > 0).mean():8.0f}%")
    print("   per task (crop_linear / plain_linear): " + ", ".join(
        f"{t} {np.mean([n for n, s in zip(nll['crop_linear'], samples) if s['task'] == t]):.3f} / "
        f"{np.mean([n for n, s in zip(nll['plain_linear'], samples) if s['task'] == t]):.3f}" for t in tasks))

    # ---- B + C: samples against the demonstration, round trip --------------------------------------
    subset = [samples[i] for i in np.linspace(0, len(samples) - 1, min(a.sample_frames, len(samples))).astype(int)]
    joints, grippers = normalizer.joint_dims, normalizer.gripper_dims
    rows = {k: [] for k in ("raw", "denoised", "z0", "z0_denoised")}
    rough = {k: [] for k in ("demo", "raw", "denoised")}
    round_trip, nll_drop, step_rms = [], [], []
    for k, s in enumerate(subset):
        state = state_for(s, "crop_linear")
        target = normalizer.normalize(s["chunk"])
        raw = runner.sample(state, runner.prior_sample(1000 + k))
        den, nll_before = runner.denoise(state, raw)
        zero = runner.sample(state, torch.zeros(1, horizon, dim, device=runner.device))
        zero_den, _ = runner.denoise(state, zero)
        with torch.no_grad():
            nll_after, _ = runner.nll(state, den)
            _, z = runner.nll(state, torch.from_numpy(target)[None].to(runner.device))
            back = runner.sample(state, z)
        round_trip.append(float((back.cpu() - torch.from_numpy(target)[None]).abs().max()))
        nll_drop.append(float(nll_before[0] - nll_after[0]) / (horizon * dim))
        step_rms.append(float((den - raw).pow(2).mean().sqrt()))
        for name, value in (("raw", raw), ("denoised", den), ("z0", zero), ("z0_denoised", zero_den)):
            pred = normalizer.unnormalize(value[0].float().cpu().numpy())
            real = s["chunk"].copy()
            real[:, grippers] = real[:, grippers] > normalizer.gripper_threshold
            valid = min(horizon, s["length"] - 1 - s["t"])  # steps before the padding
            rows[name].append((np.abs(pred[:, joints] - real[:, joints]).mean(), np.abs(pred[:5, joints] - real[:5, joints]).mean(),
                               (pred[:, grippers] == real[:, grippers]).mean(), valid))
            if name in rough:
                rough[name].append(np.abs(np.diff(pred[:, joints], n=2, axis=0)).mean())
        rough["demo"].append(np.abs(np.diff(s["chunk"][:, joints], n=2, axis=0)).mean())
    print(f"\nB. sampled chunks against the demonstration, {len(subset)} frames (joint error in rad over the 50 steps / first 5 steps)")
    for name, items in rows.items():
        items = np.asarray(items)
        print(f"   {name:12s} joint L1 {items[:, 0].mean():.4f} / {items[:, 1].mean():.4f} rad   gripper agreement {100 * items[:, 2].mean():.1f}%")
    print("   mean |second difference| of the joint targets (rad, roughness): " + ", ".join(f"{k} {np.mean(v):.5f}" for k, v in rough.items()))
    print(f"   score step: nll per dimension lowered by {np.mean(nll_drop):.3f} (min {np.min(nll_drop):.3f}), rms step {np.mean(step_rms):.4f} "
          f"normalised units (noise_std {sigma})")
    print(f"\nC. round trip |sample(encode(a)) - a|, normalised units: mean of per-chunk max {np.mean(round_trip):.4f}, max {np.max(round_trip):.4f}")
    print(f"\npeak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
