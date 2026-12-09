"""Train the 3-point tracking TarFlow policy by exact maximum likelihood on tracker BC windows (torchrun, one process
per GPU).

Recipe: AdamW lr 2e-4, betas (0.9, 0.95), weight decay 0, grad clip 1.0, 500 warmup steps then cosine to 10 % of the
peak over exactly this run's steps, bf16 autocast (affine parameters in fp32), EMA of the weights for evaluation.
Reported model: hidden 1024, shallow 3 x 2, deep 8, sigma 0.1, 16 goal frames, no past action in the
observation history (obs_action_frames 0), 100k steps at 4 GPUs x batch 512.

  torchrun --standalone --nproc_per_node 4 scripts/vla/train_vla.py --data-dir data/vla_bc --out runs/g3_flow --shallow-order FRF
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import tyro
from torch import nn

from supermimic.vla.data import Goal3Windows
from supermimic.vla.model import LADDER, TarFlowVLA, VLAConfig, checkpoint_order


class NLL(nn.Module):
    """forward = model.nll, so DDP's reducer sees the training pass."""

    def __init__(self, model: TarFlowVLA):
        super().__init__()
        self.model = model

    def forward(self, actions, goal, obs, goal_mask):
        return self.model.nll(actions, goal, obs, goal_mask)


def main(data_dir: Path, out: Path, shards: str = "shard_*_pass0.pt", hidden: int = 1024, steps: int = 100_000,
         batch: int = 512, lr: float = 2e-4, warmup: int = 500, min_lr_factor: float = 0.1, sigma: float = 0.1,
         shallow_layers: int = 2, chunk: int = 16, goal_frames: int = 16, obs_action_frames: int = 0,
         ema_decay: float = 0.9999, grad_checkpoint: bool = True, log_every: int = 50, check_every: int = 1000,
         ckpt_every: int = 1000, resume: bool = True, seed: int = 0, shallow_order: str | None = None) -> None:
    """batch = windows per GPU. obs_action_frames: history frames that keep their previous-action term (0 = none).
    shallow_order: shallow scans after the deep block (RFR on fresh runs, saved order on resume)."""
    ddp = "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = f"cuda:{torch.cuda.current_device()}"
    torch.backends.cuda.matmul.allow_tf32 = True
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.glob(shards))
    data = Goal3Windows(files, chunk=chunk, goal_frames=goal_frames, device=device, seed=seed + rank)
    ck_path = out / "ckpt_latest.pt"
    ck = torch.load(ck_path, map_location=device, weights_only=False) if resume and ck_path.exists() else None
    if ck is not None:
        shallow_order = checkpoint_order(ck["config"], shallow_order)
    cfg = VLAConfig(**LADDER[hidden], sigma=sigma, shallow_layers=shallow_layers, shallow_order=shallow_order,
                    grad_checkpoint=grad_checkpoint, chunk=chunk,
                    text_dim=27, text_tokens=goal_frames, obs_action_frames=obs_action_frames)
    model = TarFlowVLA(cfg).to(device)
    model.act_mean.copy_(data.act_mean)
    model.act_std.copy_(data.act_std)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    ema = TarFlowVLA(cfg).to(device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    step = 0
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.load_state_dict(ck["ema"])
        step = ck["step"]
        print(f"[rank {rank}] resumed at step {step}", flush=True)
    del ck
    net = NLL(model)
    if ddp:
        net = nn.parallel.DistributedDataParallel(net, device_ids=[torch.cuda.current_device()])
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"params {n_params / 1e6:.1f}M | hidden {cfg.hidden} deep {cfg.deep_layers} shallow {cfg.shallow_blocks}x{cfg.shallow_layers} {cfg.shallow_order} | "
              f"world {world} | batch/rank {batch} -> {batch * world * cfg.chunk / 1e3:.0f}k action tokens/step | steps {steps}", flush=True)
        (out / "config.json").write_text(json.dumps({"vla": asdict(cfg), "steps": steps, "batch": batch, "world": world, "lr": lr,
                                                     "warmup": warmup, "min_lr_factor": min_lr_factor, "data": [str(f) for f in files]}, indent=1))

    def lr_at(s: int) -> float:
        if s < warmup:
            return lr * (s + 1) / warmup
        p = min(1.0, (s - warmup) / max(1, steps - warmup))
        return lr * (min_lr_factor + (1 - min_lr_factor) * 0.5 * (1 + math.cos(math.pi * p)))

    t0, acc = time.time(), {}
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        b = data.batch(batch)
        keep = torch.rand(batch, device=device) >= cfg.text_dropout  # classifier-free guidance: drop the whole goal
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = net(b["actions"], b["goal"], b["obs"], keep[:, None].expand(-1, goal_frames))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            d = min(ema_decay, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        for k, v in {"nll": loss.detach(), "gn": gn.detach(), **stats}.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        if step % log_every == 0 and rank == 0:
            msg = " | ".join(f"{k} {v / log_every:.4f}" for k, v in acc.items())
            print(f"step {step} | lr {lr_at(step):.2e} | {msg} | {(time.time() - t0) / log_every:.3f} s/step", flush=True)
            acc, t0 = {}, time.time()
        if step % check_every == 0 and rank == 0:
            v = data.batch(256)
            ema.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = ema.sample(v["goal"], v["obs"], torch.ones(256, goal_frames, dtype=torch.bool, device=device))
            err = ((pred - v["actions"]) / ema.act_std).pow(2).mean((0, 2)).sqrt()  # standardised rms per chunk position
            print(f"check step {step}: sampled-vs-tracker rms (std units) first {err[0]:.3f} mid {err[len(err) // 2]:.3f} last {err[-1]:.3f}", flush=True)
        if (step % ckpt_every == 0 or step == steps) and rank == 0:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "config": asdict(cfg)}, ck_path)
            if step % (5 * ckpt_every) == 0 or step == steps:
                torch.save({"model": ema.state_dict(), "step": step, "config": asdict(cfg)}, out / f"ckpt_{step:07d}.pt")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    tyro.cli(main)
