#!/usr/bin/env python3
"""LIBERO websocket policy server for a context-policy checkpoint: the other end of ``libero_client.py``.

nfvla's LIBERO server (``experiments/context_all_20261003/benchmark/serve_policy.py``), with the policy
taken from this repository (``starflow_policy.context_policy.ContextPolicy``) instead of nfvla's ``models``.
Wire protocol, flags and the ``READY`` line are the same, so the client is nfvla's file unchanged.

One request = one observation -> one chunk of 10 end-effector delta actions:

  1. the two frames (agent view, wrist; rotated by 180 degrees and padded / resized to 224 x 224 by the
     client) are resized to the model's 384 x 384 with PIL's bilinear kernel, as nfvla's server did
     (``--interpolation bicubic`` is the kernel of training); ImageNet normalisation is in the model;
  2. the 8-D state is z-scored, the instruction tokenised to 50 ids; SmolVLM + the state give the context;
  3. ``z ~ N(0, temperature^2 I)`` and the flow is inverted (six blocks, each with a KV cache);
  4. score-based denoising, ON by default: one Tweedie step ``a = y + strength * sigma^2 * grad log p(y)``
     in normalised action space, ``sigma`` = the checkpoint's training noise (0.05) unless ``--noise-std``;
  5. un-normalisation with the ``actions`` statistics; the client executes the first 5 actions.

``--precision bf16`` (default) samples and scores under bf16 autocast, as nfvla's server did; ``fp32`` is
exact. Under bf16 this server is close to nfvla's, not equal: nfvla rounded the VLM's weights to bf16 when
it loaded them and ran the flow's output layers in bf16, here the weights stay float32 and the output
layers run in float32 (README.md).

The latent of request ``n`` is ``torch.Generator().manual_seed(seed * 1_000_003 + n)``.

Run in the policy env (torch, transformers >= 5, websockets, msgpack, pillow):

  python benchmark/libero/serve_policy.py --checkpoint Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO --port 8102
                                                                # the released checkpoint, from the Hugging Face Hub
  python benchmark/libero/serve_policy.py --checkpoint <nfvla run>/ckpt-200000 \
      --norm-stats norm_stats/libero.json --port 8102           # the same checkpoint as nfvla wrote it, on the disk
  python benchmark/libero/serve_policy.py --checkpoint runs/context_libero/ckpt-200000      # converted: nothing else needed
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import torch
import websockets

sys.dont_write_bytecode = True
BENCH_DIR = Path(__file__).resolve().parent
REPO = BENCH_DIR.parents[1]  # benchmark/libero -> the directory that holds starflow_policy
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from starflow_policy import hub  # noqa: E402
from starflow_policy.context_policy import ContextPolicy  # noqa: E402
from starflow_policy.context_processor import INTERPOLATIONS  # noqa: E402

logger = logging.getLogger("serve_policy")


def resolve_checkpoint(path_str: str) -> Path:
    """A checkpoint directory, a run directory (its latest ``ckpt-*`` is used), or a checkpoint on the Hugging
    Face Hub (``Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO``, downloaded on first use)."""
    path = Path(path_str).expanduser()
    if not path.exists():
        return hub.resolve_checkpoint(path_str).absolute()  # FileNotFoundError when it is not on the Hub either
    path = path.resolve()
    if (path / "model.safetensors").exists():
        return path
    ckpts = sorted(
        (int(p.name.split("-")[-1]), p)
        for p in path.iterdir()
        if p.is_dir() and p.name.startswith("ckpt-") and p.name.split("-")[-1].isdigit()
        and (p / "model.safetensors").exists()
    )  # fmt: skip
    if not ckpts:
        raise FileNotFoundError(f"no model.safetensors or ckpt-* under {path}")
    return ckpts[-1][1]


class Policy:
    def __init__(self, args: argparse.Namespace):
        self.score_denoise = not args.no_score_denoise
        self.denoise_strength = float(args.denoise_strength)
        self.temperature = float(args.temperature)
        self.seed = int(args.seed)

        self.checkpoint = resolve_checkpoint(args.checkpoint)
        logger.info("loading the context policy from %s", self.checkpoint)
        self.policy = ContextPolicy.from_checkpoint(
            self.checkpoint,
            device=args.device,
            precision=args.precision,
            norm_stats=Path(args.norm_stats).expanduser().resolve() if args.norm_stats else None,
            interpolation=args.interpolation,
        )
        config = self.policy.model.config
        self.noise_std = float(config.noise_std if args.noise_std is None else args.noise_std)
        if self.score_denoise and self.denoise_strength > 0 and self.noise_std <= 0:
            raise ValueError("score denoising needs a positive noise_std (the checkpoint's config has none: pass --noise-std)")
        self.image_size = int(config.image_size[0])
        self.num_actions, self.dim_action, self.state_dim = config.num_actions, config.action_dim, config.proprio_dim

        self.requests = 0  # since the start: the latent of a request depends on it
        self.n_infer, self.infer_seconds, self.n_episodes = 0, 0.0, 0
        logger.info(
            "ready: ckpt=%s image_size=%d num_actions=%d dim_action=%d shallow_context=%s precision=%s "
            "interpolation=%s noise_std(ckpt)=%s sigma=%.4f score_denoise=%s denoise_strength=%.2f temperature=%.2f "
            "seed=%d device=%s",
            self.checkpoint.name, self.image_size, self.num_actions, self.dim_action, config.shallow_context,
            self.policy.precision, self.policy.interpolation, config.noise_std, self.noise_std, self.score_denoise,
            self.denoise_strength, self.temperature, self.seed, self.policy.device,
        )  # fmt: skip

    def act(self, image0: np.ndarray, image1: np.ndarray, state: np.ndarray, prompt: str, return_stats: bool = False):
        """Agent-view frame, wrist frame, raw state, instruction -> ``[num_actions, dim_action]`` raw actions."""
        t0 = time.perf_counter()
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if len(state) < self.state_dim:  # as nfvla's server: a short state is padded with zeros, a long one cut
            state = np.pad(state, (0, self.state_dim - len(state)))
        state = state[: self.state_dim]
        actions, stats = self.policy.predict(
            [image0, image1],
            prompt,
            state,
            temperature=self.temperature,
            seed=self.seed * 1_000_003 + self.requests,
            denoise=self.score_denoise,
            denoise_strength=self.denoise_strength,
            noise_std=self.noise_std if self.score_denoise else None,
            return_stats=True,
        )
        self.requests += 1
        self.n_infer += 1
        self.infer_seconds += time.perf_counter() - t0
        return (actions, stats) if return_stats else actions

    def episode_summary(self, tag: str) -> None:
        if self.n_infer:
            logger.info("%s: %d inferences, %.1f ms each", tag, self.n_infer, 1000.0 * self.infer_seconds / self.n_infer)
        self.n_infer = 0
        self.infer_seconds = 0.0


def decode_numpy(obj: Any) -> Any:
    """An array as openpi's client packs it: ``{"__ndarray__": True, "data": bytes, "dtype": str, "shape": [...]}``."""
    if isinstance(obj, dict) and ("__ndarray__" in obj or b"__ndarray__" in obj):
        get = lambda k: obj[k] if k in obj else obj[k.encode()]  # noqa: E731
        dtype = get("dtype")
        if isinstance(dtype, bytes):
            dtype = dtype.decode()
        return np.frombuffer(get("data"), dtype=np.dtype(dtype)).reshape(tuple(int(s) for s in get("shape")))
    return obj


def as_uint8_image(x: Any) -> np.ndarray:
    x = decode_numpy(x)
    if not isinstance(x, np.ndarray):
        x = np.asarray(x)
    return np.ascontiguousarray(x.astype(np.uint8))


async def handle(policy: Policy, websocket, path=None):
    peer = websocket.remote_address
    logger.info("connection from %s opened", peer)
    policy.n_episodes += 1
    metadata = {
        "model": f"ContextStarFlowPolicy {policy.checkpoint.parent.name}/{policy.checkpoint.name}",
        "action_dim": policy.dim_action,
        "action_horizon": policy.num_actions,
        "image_size": policy.image_size,
    }
    try:
        await websocket.send(msgpack.packb(metadata, use_bin_type=True))
        async for message in websocket:
            try:
                request = msgpack.unpackb(message, raw=False)
                image0 = as_uint8_image(request.get("observation/image"))
                image1 = as_uint8_image(request.get("observation/wrist_image"))
                state = decode_numpy(request.get("observation/state", np.zeros(policy.state_dim)))
                prompt = request.get("prompt", "")
                actions = policy.act(image0, image1, np.asarray(state, dtype=np.float32), prompt)
                await websocket.send(msgpack.packb({"actions": actions.tolist()}, use_bin_type=True))
            except Exception as exc:  # keep serving; the client reports the failed step
                logger.error("inference error: %s", exc)
                traceback.print_exc()
                await websocket.send(f"Error: {exc}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        logger.info("connection from %s closed", peer)


async def serve(policy: Policy, host: str, port: int, stats_every: int) -> None:
    async def _handler(websocket, path=None):
        await handle(policy, websocket, path)

    async def _stats():
        while True:
            await asyncio.sleep(stats_every)
            policy.episode_summary(f"last {stats_every}s")

    async with websockets.serve(_handler, host, port, max_size=None, compression=None):
        print(f"READY ws://{host}:{port} pid={os.getpid()}", flush=True)
        await _stats()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="checkpoint directory (this repository's or nfvla's), a run directory (its latest ckpt-*), or a checkpoint "
                             "on the Hugging Face Hub: Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO")
    parser.add_argument("--norm-stats", default=None, help="normalisation statistics, for a checkpoint that holds no norm_stats.json: a directory written by "
                             "nfvla (norm_stats/libero.json for its LIBERO runs)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8102)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp32"], help="bf16 autocast (as nfvla evaluated) or float32")
    parser.add_argument("--interpolation", default="bilinear", choices=list(INTERPOLATIONS), help="resize kernel: bilinear (as nfvla evaluated) or bicubic (training)")
    parser.add_argument("--noise-std", type=float, default=None, help="Tweedie sigma; default: the checkpoint's noise_std")
    parser.add_argument("--denoise-strength", type=float, default=1.0)
    parser.add_argument("--no-score-denoise", action="store_true", help="disable the Tweedie step (ablation)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--stats-every", type=int, default=300, help="seconds between inference-stat log lines")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    policy = Policy(args)
    try:
        asyncio.run(serve(policy, args.host, args.port, args.stats_every))
    except KeyboardInterrupt:
        print("server interrupted", flush=True)


if __name__ == "__main__":
    main()
