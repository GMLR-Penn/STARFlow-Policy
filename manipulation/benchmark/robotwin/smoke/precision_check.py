#!/usr/bin/env python3
"""What does running the VLM in bf16 on the GPU cost against the repository's float32 inference?

The checkpoint does not fit a 16 GB GPU in float32, so the reference runs on the CPU:

    $SERVER_PY benchmark/robotwin/smoke/precision_check.py --checkpoint <ckpt> --phase cpu --out <file.npz>   # float32, CPU, ~1.5 min per frame
    $SERVER_PY benchmark/robotwin/smoke/precision_check.py --checkpoint <ckpt> --phase gpu --out <file.npz>   # benchmark configuration, compares

Same frames, instruction, latent z and noise in both phases; compared: the likelihood of the noised
demonstration, the sampled chunk, and the chunk after the score step.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
SMOKE = Path(__file__).resolve().parent
sys.path.insert(0, str(SMOKE.parent))
sys.path.insert(0, str(SMOKE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from teacher_forced import load_frames, pixels_for  # noqa: E402

from starflow_infer import StarFlowRunner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--phase", required=True, choices=["cpu", "gpu"])
    ap.add_argument("--tasks", nargs="*", default=["adjust_bottle", "blocks_ranking_rgb", "handover_block", "place_dual_shoes"])
    ap.add_argument("--out", required=True, help="reference file: written by --phase cpu, read by --phase gpu")
    a = ap.parse_args()

    cpu = a.phase == "cpu"
    runner = StarFlowRunner.from_checkpoint(a.checkpoint, device="cpu" if cpu else "cuda", vlm_precision="fp32" if cpu else "bf16")
    samples = load_frames(a.tasks, 1, 1, runner.horizon, np.random.default_rng(1))
    size, sigma = tuple(runner.config.image_size), runner.noise_std
    noise = torch.Generator().manual_seed(0)
    out = {"nll": [], "raw": [], "denoised": []}
    for k, s in enumerate(samples):
        tick = time.time()
        batch = runner.processor([s["instruction"]])
        state = runner.encode_prefix(batch["input_ids"].to(runner.device), batch["attention_mask"].to(runner.device),
                                     pixels_for(s["frames"], "crop_linear", size).unsqueeze(0).to(runner.device))
        target = torch.from_numpy(runner.normalizer.normalize(s["chunk"]))[None]
        noisy = (target + sigma * torch.randn(target.shape, generator=noise)).to(runner.device)
        with torch.no_grad():
            nll, _ = runner.nll(state, noisy)
        raw = runner.sample(state, runner.prior_sample(500 + k))
        den, _ = runner.denoise(state, raw)
        out["nll"].append(float(nll[0]) / (runner.horizon * runner.action_dim))
        out["raw"].append(raw[0].float().cpu().numpy())
        out["denoised"].append(den[0].float().cpu().numpy())
        print(f"{a.phase} frame {k} ({s['task']} {s['episode']} t={s['t']}): nll/dim {out['nll'][-1]:.4f}, {time.time() - tick:.0f}s", flush=True)
    if cpu:
        np.savez(a.out, **{k: np.asarray(v) for k, v in out.items()})
        print(f"wrote {a.out}")
        return
    ref = np.load(a.out)
    joints = runner.normalizer.joint_dims
    unnorm = runner.normalizer.unnormalize
    print("\nbf16 VLM on the GPU (benchmark) against float32 on the CPU (repository default), same z:")
    print(f"   nll per dimension of the noised demonstration: {np.round(out['nll'], 4).tolist()} vs {np.round(ref['nll'], 4).tolist()} "
          f"(max |diff| {np.abs(np.asarray(out['nll']) - ref['nll']).max():.4f})")
    for name in ("raw", "denoised"):
        mine, theirs = np.asarray(out[name]), ref[name]
        d = np.abs(mine - theirs)
        rad = np.abs(unnorm(mine)[..., joints] - unnorm(theirs)[..., joints])
        grip = (unnorm(mine)[..., runner.normalizer.gripper_dims] == unnorm(theirs)[..., runner.normalizer.gripper_dims]).mean()
        print(f"   {name:9s} chunk: |diff| mean {d.mean():.4f} max {d.max():.4f} normalised units; joints mean {rad.mean():.5f} max {rad.max():.4f} rad; "
              f"gripper commands identical on {100 * grip:.1f}%")
    step = np.abs(ref["raw"] - ref["denoised"]).mean()
    print(f"   for scale: the score step moves the float32 chunk by {step:.4f} normalised units on average (noise_std {sigma})")


if __name__ == "__main__":
    main()
