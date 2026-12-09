"""Train the sequence-packed TarFlow policy (text -> action) on the BC store (single node, torchrun DDP).

Recipe: AdamW lr 2e-4, betas (0.9, 0.95), weight decay 0, grad clip 1.0, 500 warmup steps then cosine to 10 % of the
peak, bf16 autocast, EMA. Reported model: hidden 1536 (12 deep layers), packed sequences of 8 text slots
x 208 tokens + 2048 states + 240 chunks x 16, half of the units whole clips and half single temporal segments, texts
human 25 / short 15 / medium 20 / detailed 40 %, 10 % text dropout, 8 GPUs x 4 sequences.

  torchrun --standalone --nproc_per_node 8 scripts/vla/train_seq_vla.py --store-dir data/seq_store --out runs/seq_vla --shallow-order FRF

Held-out check: clips whose action name (clip name without take / actor / mirror suffix) hashes into the last
``val_frac`` are never trained on; their packed NLL is reported every ``check_every`` steps.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import tyro

from supermimic.vla.model import LADDER, checkpoint_order
from supermimic.vla.seq_data import ClipStore, ClipTexts, QwenText, SeqPacker, pad_texts
from supermimic.vla.seq_model import SeqTarFlowVLA, SeqVLAConfig, block_mask


def action_name(clip: str) -> str:
    return clip.rsplit("__", 1)[0].rsplit("_", 1)[0]


def is_val(clip: str, frac: float) -> bool:
    return int(hashlib.md5(action_name(clip).encode()).hexdigest(), 16) % 10_000 < frac * 10_000


class NLL(nn.Module):
    def __init__(self, model: SeqTarFlowVLA):
        super().__init__()
        self.model = model

    def forward(self, batch, mask):
        return self.model.nll(batch, mask)


def main(store_dir: Path, out: Path, texts: Path = Path("data/text/texts.pt"), captions: Path = Path("data/text/captions.json"),
         paraphrases: Path | None = Path("data/text/paraphrases.json"), segments: Path | None = Path("data/text/segments.pt"),
         hidden: int = 1536, shallow_layers: int = 2, steps: int = 60_000, batch: int = 4, lr: float = 2e-4, warmup: int = 500,
         min_lr_factor: float = 0.1, sigma: float = 0.1, ema_decay: float = 0.9999, max_steps: int = 2000, gap_max: int = 16,
         p_human: float = 0.5, text_dropout: float = 0.1, slots: int = 8, text_len: int = 208, state_len: int = 2048, chunks: int = 240,
         p_segment: float = 0.5, dynamic_weight: float = 1.0, kind_weights: tuple[float, float, float, float] = (0.25, 0.15, 0.20, 0.40),
         p_duration: float = 0.5, val_frac: float = 0.02, val_batches: int = 8, log_every: int = 50, check_every: int = 1000,
         ckpt_every: int = 1000, resume: bool = True, init_from: Path | None = None, seed: int = 0, shallow_order: str | None = None) -> None:
    """batch = packed sequences per GPU. p_segment: fraction of packed units that are single temporal segments (cut by
    time, own segment text). init_from: warm start (weights + EMA) with a fresh optimizer and schedule.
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
    torch.manual_seed(seed + rank)
    out.mkdir(parents=True, exist_ok=True)

    store = ClipStore(store_dir, device, warm=ddp and int(os.environ.get("LOCAL_RANK", 0)) == 0)
    if ddp:
        dist.barrier()  # one rank per node fills the page cache before random access
    val_ids = [i for i, n in enumerate(store.names) if is_val(n, val_frac)]
    vset = set(val_ids)
    train_ids = [i for i in range(len(store.names)) if i not in vset]
    if not train_ids:
        raise ValueError("The action-name split contains no training clips")
    tx = ClipTexts(texts, captions, paraphrases, kind_weights=kind_weights, max_tokens=text_len - 1)
    ck_path = out / "ckpt_latest.pt"
    resuming = resume and ck_path.exists()
    source = ck_path if resuming else init_from
    ck = torch.load(source, map_location=device, weights_only=False) if source is not None else None
    if ck is not None:
        shallow_order = checkpoint_order(ck["config"], shallow_order)
    cfg = SeqVLAConfig(**LADDER[hidden], shallow_layers=shallow_layers, shallow_order=shallow_order,
                       sigma=sigma, slots=slots, text_len=text_len, state_len=state_len, chunks=chunks)
    seg_table = torch.load(segments, weights_only=False) if (segments and p_segment > 0) else None
    packer = SeqPacker(store, tx, cfg, seed=seed + 1000 * rank, gap_max=gap_max, p_human=p_human, text_dropout=text_dropout, clip_ids=train_ids,
                       segments=seg_table, p_segment=p_segment, dynamic_weight=dynamic_weight, max_steps=max_steps, p_duration=p_duration)
    enc = QwenText(device)

    model = SeqTarFlowVLA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    step = 0
    if resuming:
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"[rank {rank}] resumed at step {step}", flush=True)
    elif init_from is not None:
        print(f"[rank {rank}] initialised from {init_from} (step {ck.get('step', '?')}), fresh optimizer", flush=True)
    if ck is not None:
        model.load_state_dict(ck["model"])  # retain the checkpoint's normalization on resume and across training stages
    elif rank == 0:
        for name, value in store.normalization_stats(train_ids).items():
            getattr(model, name).copy_(value)
    net = NLL(model)
    if ddp:
        net = nn.parallel.DistributedDataParallel(net, device_ids=[torch.cuda.current_device()])  # syncs buffers from rank 0
    ema = SeqTarFlowVLA(cfg).to(device)
    ema.load_state_dict(ck.get("ema", ck["model"]) if ck is not None else model.state_dict())
    ema.requires_grad_(False)
    del ck
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"params {n_params / 1e6:.1f}M | hidden {cfg.hidden} deep {cfg.deep_layers} shallow {cfg.shallow_blocks}x{cfg.shallow_layers} {cfg.shallow_order} | "
              f"seq {cfg.seq_len} tokens x {batch} x {world} | clips train {len(train_ids)} val {len(val_ids)} | steps {steps}", flush=True)
        (out / "config.json").write_text(json.dumps({"seq_vla": asdict(cfg), "steps": steps, "batch": batch, "world": world, "lr": lr,
                                                     "warmup": warmup, "min_lr_factor": min_lr_factor, "max_steps": max_steps, "gap_max": gap_max,
                                                     "p_human": p_human, "text_dropout": text_dropout, "val_frac": val_frac, "p_segment": p_segment,
                                                     "dynamic_weight": dynamic_weight, "init_from": str(init_from), "kind_weights": kind_weights,
                                                     "p_duration": p_duration, "store": str(store_dir)}, indent=1))

    def lr_at(s: int) -> float:
        if s < warmup:
            return lr * (s + 1) / warmup
        p = min(1.0, (s - warmup) / max(1, steps - warmup))
        return lr * (min_lr_factor + (1 - min_lr_factor) * 0.5 * (1 + math.cos(math.pi * p)))

    def make_batch(pk: SeqPacker, n: int) -> dict:
        packs = [pk.pack_one() for _ in range(n)]
        ts, tv = enc(pad_texts(packs, cfg.slots), cfg.text_len - 1)
        b = pk.collate(packs, ts, tv)
        b["util"] = (sum(sum(c[2] for c in p["clips"]) for p in packs) / (n * cfg.state_len), sum(len(p["chunks"]) for p in packs) / (n * cfg.chunks),
                     sum(len(p["clips"]) for p in packs) / n)
        return b

    t0, acc = time.time(), {}
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        b = make_batch(packer, batch)
        mask = block_mask(b["meta"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = net(b, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            d = min(ema_decay, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        su, cu, nc = b["util"]
        for k, v in {"nll": loss.detach(), "gn": gn.detach(), **stats, "state_util": su, "chunk_util": cu, "clips": nc}.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        if step % log_every == 0 and rank == 0:
            msg = " | ".join(f"{k} {v / log_every:.4f}" for k, v in acc.items())
            print(f"step {step} | lr {lr_at(step):.2e} | {msg} | {(time.time() - t0) / log_every:.3f} s/step", flush=True)
            acc, t0 = {}, time.time()
        if step % check_every == 0 and rank == 0 and val_ids:
            vals = []
            for net_ in (model, ema):  # the same fixed held-out packs, action noise and texts at every check
                net_.eval()
                vpacker = SeqPacker(store, tx, cfg, seed=12345, gap_max=gap_max, p_human=p_human, text_dropout=0.0, clip_ids=val_ids)
                rng_state = torch.random.get_rng_state(), torch.cuda.get_rng_state()
                torch.manual_seed(4321)
                tot = 0.0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(val_batches):
                        vb = make_batch(vpacker, batch)
                        tot += float(net_.nll(vb, block_mask(vb["meta"]))[0])
                torch.random.set_rng_state(rng_state[0])
                torch.cuda.set_rng_state(rng_state[1])
                vals.append(tot / val_batches)
                net_.train()
            print(f"check step {step}: held-out (unseen action names) nll raw {vals[0]:.4f} ema {vals[1]:.4f}", flush=True)
        if (step % ckpt_every == 0 or step == steps) and rank == 0:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "config": asdict(cfg)}, ck_path)
            if step % (5 * ckpt_every) == 0 or step == steps:
                torch.save({"model": ema.state_dict(), "step": step, "config": asdict(cfg)}, out / f"ckpt_{step:07d}.pt")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(tyro.cli(main))
