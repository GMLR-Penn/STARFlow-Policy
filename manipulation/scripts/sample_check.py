"""Offline check of a checkpoint on dataset frames (no simulator).

    python scripts/sample_check.py runs/<run>/ckpt-<step> --tasks stack_blocks_two --num_frames 32
    python scripts/sample_check.py Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean --low_memory --precision bf16

The checkpoint is a directory, or a checkpoint on the Hugging Face Hub (``starflow_policy/hub.py``).

Reports
  * round trip: encode the demonstrated chunk to z, decode z with the KV-cached sampler and
    compare with the demonstration. In float32 this is a property of the flow, not of how well
    it is trained, and must be ~1e-3 or less for any checkpoint; with --precision bf16 it shows
    how much reduced precision perturbs sampling for this checkpoint.
  * 0.5 * z^2 of the demonstrated chunks by action-token position (which tokens fit worst).
  * error of sampled chunks against the demonstration at the requested temperatures.
  * seconds to sample one chunk.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starflow_policy.data import Collator, RoboTwinDataset, load_metas  # noqa: E402
from starflow_policy.policy import StarFlowPolicy, action_errors  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="a checkpoint directory, or <user>/<repo>/<folder> on the Hugging Face Hub")
    parser.add_argument("--metas_path", default="data/metas/robotwin.json")
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.0])
    parser.add_argument("--no_center_crop", action="store_true", help="for checkpoints trained without image_aug")
    parser.add_argument("--instruction_split", default="seen", choices=["seen", "unseen"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"],
                        help="float32 (exact inverse, the inference default) or bf16 autocast (faster, perturbs samples)")
    parser.add_argument("--low_memory", action="store_true",
                        help="full checkpoints: fill the model tensor by tensor (host memory of about the token "
                             "table, not twice the checkpoint); with --precision bf16 the VLM is stored in bf16, "
                             "8.7 GB of the GPU for the 18 GB RoboTwin checkpoint")
    args = parser.parse_args()

    policy = StarFlowPolicy.from_checkpoint(
        args.checkpoint, device=args.device, center_crop=not args.no_center_crop, precision=args.precision,
        low_memory=args.low_memory,
    )  # fmt: skip
    model, config = policy.model, policy.model.config
    dataset = RoboTwinDataset(
        load_metas(args.metas_path, splits=args.splits, tasks=args.tasks), policy.normalizer, config.cameras,
        config.image_size, config.num_actions, training=False, center_crop=policy.center_crop,
        instruction_split=args.instruction_split,
    )  # fmt: skip
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator)[: args.num_frames].tolist()
    collate = Collator(policy.processor)
    print(f"{args.checkpoint}: {len(indices)} frames from {len(dataset.episodes)} episodes")

    round_trip, nll_tokens, seconds = [], [], []
    errors = {t: [] for t in args.temperatures}
    for start in range(0, len(indices), args.batch_size):
        batch = collate([dataset[i] for i in indices[start : start + args.batch_size]])
        batch = {k: v.to(args.device) for k, v in batch.items()}
        prompt = (batch["input_ids"], batch["attention_mask"], batch["images"])
        use_amp = args.precision == "bf16" and args.device == "cuda"
        with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16, enabled=use_amp):
            z, _, _ = model.encode(*prompt, batch["actions"])
            decoded = model.sample(*prompt, z=z)
            round_trip.append((decoded - batch["actions"]).abs().amax(dim=(1, 2)).cpu())
            # where along the chunk the demonstration is least likely (clean actions, no input noise)
            nll_tokens.append(0.5 * z.pow(2).mean(dim=2).cpu())
            for temperature in args.temperatures:
                tick = time.time()
                sampled = model.sample(*prompt, temperature=temperature)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                seconds.append((time.time() - tick) / len(sampled))
                errors[temperature].append((action_errors(sampled, batch["actions"], policy.normalizer), len(sampled)))

    round_trip = torch.cat(round_trip)
    print(f"round trip |sample(encode(a)) - a| (normalised units): max {round_trip.max():.4f}, "
          f"mean of per-chunk max {round_trip.mean():.4f}")  # fmt: skip
    per_token = torch.cat(nll_tokens).mean(0)
    print("0.5 * z^2 by action token (first 5 / middle / last 5): "
          f"{[round(v, 3) for v in per_token[:5].tolist()]} / {per_token[5:-5].mean():.3f} / "
          f"{[round(v, 3) for v in per_token[-5:].tolist()]}")  # fmt: skip
    for temperature, items in errors.items():
        total = sum(n for _, n in items)
        mean = {k: sum(m[k] * n for m, n in items) / total for k in items[0][0]}
        print(f"temperature {temperature}: " + " ".join(f"{k}={v:.4f}" for k, v in mean.items()))
    print(f"sampling ({args.precision}): {sum(seconds) / len(seconds):.2f} s per chunk at batch {args.batch_size}")


if __name__ == "__main__":
    main()
