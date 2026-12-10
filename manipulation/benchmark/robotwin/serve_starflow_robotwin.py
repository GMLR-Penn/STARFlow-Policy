#!/usr/bin/env python3
"""Policy server for a starflow-policy checkpoint on RoboTwin 2.0 (policy env = $SERVER_PY, see README.md).

One request = one observation -> one 50-step chunk of absolute joint targets:

    request   {"images": {"head_camera": [240, 320, 3] uint8 RGB, "left_camera": ..., "right_camera": ...},
               "prompt": str, "seed": int}                      (raw simulator frames)
    response  {"actions": [50][14], "nll_sampled": float, "step_rms": float, "seconds": float}

Per request (starflow_infer.StarFlowRunner.infer):
  1. every frame takes the JPEG round trip of the stored demonstrations, the centre crop (90 % of the
     area) and the resize to config.image_size;
  2. z ~ N(0, temperature^2 I) from torch.Generator().manual_seed(seed), the flow is inverted (VLM deep
     block with a KV cache, then the shallow blocks);
  3. score-based denoising: one Tweedie step with sigma = config.noise_std (--denoise_strength 0 disables);
  4. un-normalisation; grippers are hard {0, 1}.

Wire protocol: the websocket / msgpack format of the other benchmark servers (metadata message first;
ndarrays as {__ndarray__, data, dtype, shape}).

    $SERVER_PY benchmark/robotwin/serve_starflow_robotwin.py --checkpoint runs/<run>/ckpt-<step> --port 8330
    $SERVER_PY benchmark/robotwin/serve_starflow_robotwin.py --checkpoint ... --selftest
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import msgpack  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import websockets  # noqa: E402

from starflow_infer import StarFlowRunner, jpeg_roundtrip  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("serve_starflow_robotwin")


def decode_numpy(obj: Any) -> Any:
    """Recursively turn {__ndarray__, data, dtype, shape} encodings into ndarrays."""
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(tuple(int(s) for s in obj["shape"]))
        return {k: decode_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [decode_numpy(v) for v in obj]
    return obj


class Policy:
    def __init__(self, args: argparse.Namespace):
        self.runner = StarFlowRunner.from_checkpoint(
            args.checkpoint,
            device=args.device,
            vlm_precision=args.vlm_precision,
            center_crop=not args.no_center_crop,
            interpolation=args.interpolation,
            noise_std=args.noise_std,
            denoise_strength=args.denoise_strength,
            temperature=args.temperature,
        )
        self.jpeg = not args.no_jpeg
        self.log_every = args.log_every
        self.num_requests = 0
        r = self.runner
        self.metadata = {
            "model": f"starflow-policy {Path(args.checkpoint).resolve().parent.name}/{Path(args.checkpoint).name}",
            "cameras": list(r.config.cameras),
            "action_horizon": r.horizon,
            "action_dim": r.action_dim,
            "image_size": list(r.config.image_size),
            "vlm_precision": r.vlm_precision,
            "center_crop": r.center_crop,
            "interpolation": r.interpolation,
            "jpeg_roundtrip": self.jpeg,
            "temperature": r.temperature,
            "noise_std": r.noise_std,
            "denoise_strength": r.denoise_strength,
        }
        logger.info(f"policy ready: {self.metadata}")

    def __call__(self, images: dict[str, np.ndarray], prompt: str, seed: int | None) -> dict:
        tick = time.time()
        frames = {}
        for camera in self.runner.config.cameras:
            frame = np.asarray(images[camera])
            frames[camera] = jpeg_roundtrip(frame) if self.jpeg else frame
        for attempt in (0, 1):
            try:
                actions, stats = self.runner.infer(frames, prompt, seed=seed, return_stats=True)
                break
            except torch.OutOfMemoryError:
                if attempt:
                    raise
                logger.warning("CUDA out of memory, emptying the cache and retrying once")
                torch.cuda.empty_cache()
                time.sleep(2.0)
        if not np.isfinite(actions).all():
            raise FloatingPointError("non-finite actions")
        result = {
            "actions": actions.astype(np.float32).tolist(),
            "nll_sampled": stats["nll_before"],
            "step_rms": stats["step_rms"],
            "seconds": time.time() - tick,
        }
        self.num_requests += 1
        if self.num_requests % self.log_every == 1:
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            logger.info(
                f"req {self.num_requests}: prefix {stats['t_prefix']:.2f}s sample {stats['t_sample']:.2f}s "
                f"denoise {stats['t_denoise']:.2f}s | nll of the sample {stats['nll_before']} | "
                f"denoise step rms {stats['step_rms']:.4f} | peak allocated {peak:.2f} GiB"
            )
        del stats
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # hand transient blocks back: the simulator shares this GPU
        return result


async def handle_connection(websocket, path=None):
    policy: Policy = handle_connection.policy
    logger.info(f"connection from {websocket.remote_address} opened")
    try:
        await websocket.send(msgpack.packb(policy.metadata, use_bin_type=True))
        async for message in websocket:
            try:
                request = decode_numpy(msgpack.unpackb(message, raw=False))
                result = policy(request["images"], request.get("prompt", ""), request.get("seed"))
                await websocket.send(msgpack.packb(result, use_bin_type=True))
            except Exception as exc:  # the client raises on a text reply
                logger.error(f"inference error: {exc}")
                traceback.print_exc()
                await websocket.send(f"Error: {type(exc).__name__}: {exc}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        logger.info(f"connection from {websocket.remote_address} closed")


async def serve(host: str, port: int):
    async with websockets.serve(handle_connection, host, port, max_size=None, compression=None, ping_interval=None):
        logger.info(f"listening on {host}:{port}")
        await asyncio.Future()


def selftest(policy: Policy) -> None:
    """Random frames: shapes, finiteness, timing, peak memory, reproducibility, and the effect of the score step."""
    rng = np.random.default_rng(0)
    runner = policy.runner
    images = {camera: rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) for camera in runner.config.cameras}
    prompt = "Pick the bottle with ridges near base head-up using the left arm"
    for rep in range(3):
        torch.cuda.reset_peak_memory_stats()
        actions, stats = runner.infer(images, prompt, seed=rep, return_stats=True)
        again = runner.infer(images, prompt, seed=rep)
        with torch.no_grad():
            nll_after, _ = runner.nll(stats["state"], stats["normed"])
        assert actions.shape == (runner.horizon, runner.action_dim) and np.isfinite(actions).all()
        joints = runner.normalizer.joint_dims
        print(
            f"selftest rep {rep}: prefix {stats['t_prefix']:.2f}s sample {stats['t_sample']:.2f}s denoise {stats['t_denoise']:.2f}s | "
            f"nll {stats['nll_before']:.1f} -> {float(nll_after[0]):.1f} after the score step (rms {stats['step_rms']:.4f}) | "
            f"same seed twice: max |diff| {np.abs(actions - again).max():.2e} rad | joints in [{actions[:, joints].min():.2f}, "
            f"{actions[:, joints].max():.2f}] rad, grippers {sorted(set(actions[:, runner.normalizer.gripper_dims].ravel().tolist()))} | "
            f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB",
            flush=True,
        )
        del stats
    result = policy(images, prompt, 0)
    print(f"selftest request path: {len(result['actions'])} x {len(result['actions'][0])} actions in {result['seconds']:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="ckpt-* directory (model.safetensors, config.json, norm_stats.json, tokenizer/), or a checkpoint on the "
                             "Hugging Face Hub: Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8330)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vlm_precision", default="bf16", choices=["bf16", "fp32"],
                        help="bf16: the numerics of the training forward pass, 8.7 GB; fp32 needs 18 GB of GPU memory")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--noise_std", type=float, default=None, help="sigma of the score step; default: config.noise_std")
    parser.add_argument("--denoise_strength", type=float, default=1.0, help="0 disables score-based denoising")
    parser.add_argument("--interpolation", default="linear", choices=["linear", "area", "cubic", "lanczos"],
                        help="resize kernel after the centre crop; linear = all published numbers, cubic = the training kernel")
    parser.add_argument("--no_center_crop", action="store_true", help="for checkpoints trained without image_aug")
    parser.add_argument("--no_jpeg", action="store_true", help="skip the JPEG round trip of the frames")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--selftest", action="store_true", help="run a few random-frame requests and exit")
    args = parser.parse_args()

    policy = Policy(args)
    if args.selftest:
        selftest(policy)
        return
    handle_connection.policy = policy
    asyncio.run(serve(args.host, args.port))


if __name__ == "__main__":
    main()
