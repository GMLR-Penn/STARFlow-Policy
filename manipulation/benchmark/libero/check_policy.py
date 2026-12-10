#!/usr/bin/env python3
"""Offline check of serve_policy.Policy on the real weights (no simulator; run in the policy env).

    python benchmark/libero/check_policy.py --checkpoint <ckpt> [--norm-stats <json>]

Loads the checkpoint and runs the server's inference on a synthetic LIBERO observation (two 224 x 224 uint8
frames, an 8-D state, a LIBERO instruction): the chunk's shape and scale, how far the Tweedie step moves it,
the NLL per element before and after the step, the request path, its latency and the peak GPU memory.

For ``context_nf_context_all_20261003/ckpt-200000`` nfvla's own check of its server printed: mean |x0| 0.416,
mean |x1 - x0| 0.0219 (sigma 0.05), NLL per element -1.7772 -> -1.9847, 87 ms per inference, 2.80 GiB.
The latent differs from that run's, so the numbers here are close to those, not equal.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

import serve_policy  # noqa: E402  (puts the repository on sys.path)
from starflow_policy.context_processor import prepare_images  # noqa: E402


def main() -> None:
    parser = serve_policy.build_parser()
    parser.description = __doc__
    parser.add_argument("--n", type=int, default=5, help="timed inferences")
    args = parser.parse_args()
    policy = serve_policy.Policy(args)
    wrapped, model = policy.policy, policy.policy.model
    config, device = model.config, policy.policy.device
    print(f"sigma used for the Tweedie step: {policy.noise_std} | precision {wrapped.precision} | resize {wrapped.interpolation}")

    rng = np.random.default_rng(0)  # nfvla's check: the same frames, state and instruction
    img0 = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    img1 = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    state = np.array([-0.05, 0.0, 0.95, 3.1, 0.0, 0.0, 0.04, -0.04], dtype=np.float32)
    prompt = "pick up the black bowl between the plate and the ramekin and place it on the plate"

    # the server's inference step by step, to measure the Tweedie displacement in normalised space
    pixels = prepare_images([img0, img1], tuple(config.image_size), wrapped.interpolation).unsqueeze(0).to(device)
    input_ids = wrapped.processor([prompt])["input_ids"].to(device)
    proprio = torch.from_numpy(wrapped.normalizer.normalize_state(state)).unsqueeze(0).to(device)
    z = torch.randn(1, config.num_actions, config.action_dim, generator=torch.Generator().manual_seed(0)).to(device)
    use_amp = wrapped.precision == "bf16" and device.type == "cuda"
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        context = model.condition(input_ids, pixels, proprio)
        x0 = model.flow_decode(context, z)
        if policy.score_denoise and policy.denoise_strength > 0:
            x1, nll0 = model.denoise(context, x0, strength=policy.denoise_strength, noise_std=policy.noise_std)
        else:  # --no-score-denoise: the chunk as sampled
            x1, (nll0, _) = x0, model.nll(context, x0)
        nll1, _ = model.nll(context, x1)
    elements = config.num_actions * config.action_dim
    print(f"context {tuple(context.shape)} | normalised chunk {tuple(x0.shape)}; |x0| mean {x0.abs().mean():.3f}, |x1-x0| mean "
          f"{(x1 - x0).abs().mean():.4f} (sigma={policy.noise_std}), NLL/elem before {float(nll0) / elements:.4f} after {float(nll1) / elements:.4f}")
    a0 = wrapped.normalizer.unnormalize_actions(x0[0].float().cpu().numpy())
    a1 = wrapped.normalizer.unnormalize_actions(x1[0].float().cpu().numpy())
    print(f"un-normalised chunk {a0.shape}; first action (raw)     {np.array2string(a0[0], precision=3)}")
    print(f"                             first action (tweedie) {np.array2string(a1[0], precision=3)}")
    print(f"gripper channel range raw [{a0[:, 6].min():.2f}, {a0[:, 6].max():.2f}]")

    # the request path: same latent for request 0 as above when --seed is 0
    out, stats = policy.act(img0, img1, state, prompt, return_stats=True)
    assert out.shape == (policy.num_actions, policy.dim_action), out.shape
    assert np.isfinite(out).all()
    if policy.seed == 0 and policy.score_denoise:
        print(f"act() equals the step-by-step result: {bool(np.allclose(out, a1, atol=1e-6))} | step rms {stats['step_rms']:.4f}")
    short = policy.act(img0, img1, state[:7], prompt)  # a short state is padded, as nfvla's server did
    assert short.shape == out.shape and np.isfinite(short).all()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.n):
        policy.act(img0, img1, state, prompt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    memory = f", GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if device.type == "cuda" else ""
    print(f"act(): {1000 * (time.perf_counter() - t0) / args.n:.1f} ms per inference "
          f"(score denoising {'on' if policy.score_denoise else 'off'}){memory}")
    print("check_policy OK")


if __name__ == "__main__":
    main()
