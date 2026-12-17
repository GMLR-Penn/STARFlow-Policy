#!/usr/bin/env python3
"""Policy server for an xArm7 starflow-policy checkpoint: the other end of ``client.py``.

Runs in the environment that trains this repository (plus ``websockets`` and ``msgpack``), not in the
client's:

    python deploy-xarm/policy_server.py --checkpoint runs/<run>/ckpt-<step>
    python deploy-xarm/policy_server.py --checkpoint ... --episode <episode dir>    # check on a demonstration, then exit
    python deploy-xarm/policy_server.py --checkpoint ... --selftest                 # check against the repository's sampler

One request = one observation -> one chunk of absolute joint targets (wire format: ``policy_client.py``):

    request   {"images": {"left": uint8 [448, 448, 3] RGB, "wrist": ...}, "prompt": str, "seed": int | None}
    answer    {"actions": [50][8], "seconds", "nll_sampled", "step_rms", "t_prefix", "t_sample", "t_denoise"}

Per request (``Runner.infer``):
  1. the frames take the test-time image path of training (``starflow_policy.data.robotwin.prepare_images``:
     centre crop of 90 % of the area, resize to ``config.image_size``); no JPEG round trip, the
     demonstrations' frames come from video and the client sends its frames as they are;
  2. z ~ N(0, temperature^2 I) from ``torch.Generator().manual_seed(seed)``, and the flow is inverted: the VLM
     deep block token by token with a KV cache, then the shallow blocks;
  3. score-based denoising (TARFlow, Zhai et al. 2024): the flow was trained on actions + N(0, noise_std^2),
     so a sample carries that noise, independently per step and joint. One Tweedie step with the model's
     own likelihood removes it: ``a = y + noise_std^2 * grad_y log p(y | images, instruction)``;
  4. un-normalisation with the checkpoint's ``norm_stats.json``: joints in rad, gripper a hard {0, 1}.

Steps 2 and 3 are ``StarFlowRunner`` of ``benchmark/starflow_infer.py`` (branch ``main``), which this branch
does not have. Its loader reads full checkpoints only; this one also reads a LoRA checkpoint, whose
adapters are folded into the VLM they were trained on (in float32, before any rounding): the pretrained
one of ``config.vlm_path``, or that of the checkpoint named by ``config.finetune_from``.
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository: starflow_policy

import msgpack  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

from policy_client import decode_arrays  # noqa: E402
from starflow_policy.data.robotwin import prepare_images  # noqa: E402
from starflow_policy.flow import coupling_decode, coupling_encode, full_precision  # noqa: E402
from starflow_policy.hub import resolve_checkpoint  # noqa: E402
from starflow_policy.model import NORM_STATS_NAME, Prefix, QwenStarFlowPolicy  # noqa: E402
from starflow_policy.normalize import ActionNormalizer  # noqa: E402
from starflow_policy.policy import TOKENIZER_DIR, build_processor  # noqa: E402
from starflow_policy.processor import PolicyProcessor  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("policy_server")
for chatty in ("websockets", "httpx"):  # every connection, every request to the Hugging Face hub
    logging.getLogger(chatty).setLevel(logging.WARNING)


def load_model(checkpoint: Path, device: str, precision: str) -> QwenStarFlowPolicy:
    """The checkpoint as a plain full model on ``device``; LoRA adapters are merged into their VLM.

    ``precision``: ``fp32`` keeps every weight in float32 (17 GiB). ``bf16`` stores the weights of the
    VLM's Linear / Conv layers in bfloat16 (9.5 GiB in all), which the VLM calls under autocast would
    round them to anyway; the flow, the couplings and every other parameter stay float32.

    The model is put together in host memory (18 GB of float32 for half a minute) and moved to the GPU
    in its final precision, so the GPU never holds more than it keeps.
    """
    model = QwenStarFlowPolicy.from_checkpoint(checkpoint, device="cpu", merge_lora=True)
    model.eval().requires_grad_(False)
    if precision == "bf16":
        for module in model.vlm.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                module.to(torch.bfloat16)
    return model.to(device)


@dataclass
class PrefixState:
    """The encoded prompt: everything the action tokens need from the images and the instruction."""

    prefix: Prefix
    cache: object  # DynamicCache holding [prompt ; <sos>]
    hidden_sos: torch.Tensor  # [B, 1, C] VLM output at <sos> (parameters of u_0)
    prompt_len: int


class Runner:
    """Sampling and score-based denoising with one prompt pass: its KV cache serves both."""

    def __init__(
        self,
        model: QwenStarFlowPolicy,
        processor: PolicyProcessor,
        normalizer: ActionNormalizer,
        precision: str = "bf16",
        center_crop: bool = True,
        temperature: float = 1.0,
        noise_std: float | None = None,
        denoise_strength: float = 1.0,
    ):
        self.model, self.processor, self.normalizer = model, processor, normalizer
        self.config = model.config
        self.device = model.sos.device
        self.precision = precision
        self.center_crop = center_crop  # True for checkpoints trained with image_aug (random 90 % crops)
        self.temperature = float(temperature)
        self.noise_std = float(self.config.noise_std if noise_std is None else noise_std)
        self.denoise_strength = float(denoise_strength)
        self.horizon, self.action_dim = self.config.num_actions, self.config.action_dim

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, device: str = "cuda", precision: str = "bf16", **kwargs) -> "Runner":
        """``checkpoint``: a directory, or a checkpoint on the Hugging Face Hub (``<user>/<repo>/<folder>``)."""
        checkpoint = resolve_checkpoint(checkpoint)
        model = load_model(checkpoint, device, precision)
        tokenizer = checkpoint / TOKENIZER_DIR
        processor = build_processor(model, tokenizer if tokenizer.is_dir() else None)
        return cls(model, processor, ActionNormalizer.load(checkpoint / NORM_STATS_NAME), precision=precision, **kwargs)

    def autocast(self):
        """bf16 autocast around the VLM calls only; the flow blocks, deep_in and the couplings run in float32."""
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16")

    def model_inputs(self, images: list[np.ndarray], instruction: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frames in the order of ``config.cameras`` + instruction -> ``input_ids``, ``attention_mask``, ``images``."""
        pixels = prepare_images(images, tuple(self.config.image_size), image_aug=False, center_crop=self.center_crop)
        batch = self.processor([instruction])
        return batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device), pixels.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def encode_prefix(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, images: torch.Tensor) -> PrefixState:
        """Vision tower + one pass over [prompt ; <sos>] (the first half of ``QwenStarFlowPolicy.sample``)."""
        from transformers import DynamicCache

        model, lm = self.model, self.model.language_model
        bsz, prompt_len = input_ids.shape
        with self.autocast():
            prefix = model._embed_prefix(input_ids, attention_mask, images)
            cache = DynamicCache(config=lm.config)
            embeds = torch.cat([prefix.embeds, model.sos.expand(bsz, 1, -1).to(prefix.embeds.dtype)], dim=1)
            hidden = lm(
                inputs_embeds=embeds,
                attention_mask=prefix.attention_mask[:, : prompt_len + 1],
                position_ids=prefix.position_ids[:, :, : prompt_len + 1],
                visual_pos_masks=F.pad(prefix.visual_mask, (0, 1), value=False),
                deepstack_visual_embeds=prefix.deepstack,
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state[:, -1:]
        return PrefixState(prefix, cache, hidden, prompt_len)

    @torch.no_grad()
    def sample(self, state: PrefixState, z: torch.Tensor) -> torch.Tensor:
        """Invert the flow for the latent ``z [B, H, D]`` -> normalised chunk ``[B, H, D]``, still with the training noise."""
        model, lm, prefix = self.model, self.model.language_model, state.prefix
        cache = copy.deepcopy(state.cache)  # the prompt's cache stays as it is for the likelihood pass
        hidden = state.hidden_sos
        z = full_precision(z)
        u = torch.empty_like(z)
        for j in range(self.horizon):
            raw, shift = model.deep_head(hidden)
            u[:, j] = coupling_decode(z[:, j], raw[:, 0], shift[:, 0], self.config.use_softplus)
            if j == self.horizon - 1:
                break
            end = state.prompt_len + j + 2
            token = model.deep_in(u[:, j : j + 1]).to(prefix.embeds.dtype)
            with self.autocast():
                hidden = lm(
                    inputs_embeds=token,
                    attention_mask=prefix.attention_mask[:, :end],
                    position_ids=prefix.position_ids[:, :, end - 1 : end],
                    past_key_values=cache,
                    use_cache=True,
                ).last_hidden_state
        x = u
        for block in reversed(model.shallow):
            x = block.reverse(x)
        return x

    def nll(self, state: PrefixState, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Negative log-likelihood of normalised chunks given the prompt, in nats summed over the H x D
        dimensions (without the ``0.5 log 2 pi`` constant) -> ``(nll [B], z [B, H, D])``.

        ``QwenStarFlowPolicy.encode`` with the prompt taken from the cache: the graph of a gradient with
        respect to ``actions`` then spans the H action tokens only.
        """
        model, lm, prefix = self.model, self.model.language_model, state.prefix
        x = full_precision(actions)
        logdet_shallow = x.new_zeros(x.shape[0])
        for block in model.shallow:
            x, logdet = block(x)
            logdet_shallow = logdet_shallow + logdet
        tokens = model.deep_in(x[:, :-1]).to(prefix.embeds.dtype)  # deep_in(u_0) ... deep_in(u_{H-2})
        start, end = state.prompt_len + 1, state.prompt_len + self.horizon
        with self.autocast():
            hidden = lm(
                inputs_embeds=tokens,
                attention_mask=prefix.attention_mask[:, :end],
                position_ids=prefix.position_ids[:, :, start:end],
                past_key_values=copy.deepcopy(state.cache),
                use_cache=True,
            ).last_hidden_state
        raw, shift = model.deep_head(torch.cat([state.hidden_sos.to(hidden.dtype), hidden], dim=1))
        z, neg_log_sigma = coupling_encode(x, raw, shift, self.config.use_softplus)
        per_dim = 0.5 * z.pow(2).mean(dim=(1, 2)) - logdet_shallow - neg_log_sigma.mean(dim=(1, 2))
        return per_dim * (self.horizon * self.action_dim), z

    def denoise(self, state: PrefixState, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One Tweedie step: ``sample + strength * sigma^2 * grad log p(sample)`` -> ``(denoised, nll of the sample [B])``."""
        y = sample.detach().float().requires_grad_(True)
        with torch.enable_grad():
            nll, _ = self.nll(state, y)
            (grad,) = torch.autograd.grad(nll.sum(), y)
        return (y - self.denoise_strength * self.noise_std**2 * grad).detach(), nll.detach()

    def prior_sample(self, seed: int | None) -> torch.Tensor:
        """``z ~ N(0, temperature^2 I)``, drawn on the CPU so that a seed gives the same latent on any device."""
        generator = None if seed is None else torch.Generator().manual_seed(int(seed))
        return (torch.randn(1, self.horizon, self.action_dim, generator=generator) * self.temperature).to(self.device)

    def infer(self, images: list[np.ndarray], instruction: str, seed: int | None = None) -> tuple[np.ndarray, dict]:
        """RGB frames in the order of ``config.cameras`` + instruction -> ``[H, D]`` joint targets and what it took."""
        tick = time.time()
        state = self.encode_prefix(*self.model_inputs(images, instruction))
        t_prefix = self._now()
        sampled = self.sample(state, self.prior_sample(seed))
        t_sample = self._now()
        if self.denoise_strength > 0:
            normed, nll = self.denoise(state, sampled)
        else:  # the likelihood of the sample is reported either way
            with torch.no_grad():
                normed, (nll, _) = sampled, self.nll(state, sampled)
        t_denoise = self._now()
        actions = self.normalizer.unnormalize(normed[0].float().cpu().numpy())
        return actions, {
            "nll_sampled": float(nll[0]),  # of the sample as drawn, before the score step
            "step_rms": float((normed - sampled).pow(2).mean().sqrt()),  # size of the score step, normalised units
            "t_prefix": t_prefix - tick,
            "t_sample": t_sample - t_prefix,
            "t_denoise": t_denoise - t_sample,
        }

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.time()


class Policy:
    """A request of ``client.py`` -> its answer. One query at a time, whoever asks."""

    def __init__(self, runner: Runner, checkpoint: str | Path):
        checkpoint = Path(checkpoint)  # a directory or a Hub reference: its last two names label the model
        self.runner = runner
        self.cameras = list(runner.config.cameras)
        self.num_requests = 0
        self._lock = threading.Lock()
        self.metadata = {
            "model": f"starflow-policy {checkpoint.resolve().parent.name}/{checkpoint.name}",
            "cameras": self.cameras,
            "action_horizon": runner.horizon,
            "action_dim": runner.action_dim,
            "image_size": list(runner.config.image_size),
            "precision": runner.precision,
            "center_crop": runner.center_crop,
            "temperature": runner.temperature,
            "noise_std": runner.noise_std,
            "denoise_strength": runner.denoise_strength,
        }

    def __call__(self, request: dict) -> dict:
        tick = time.time()
        images = request.get("images") or {}
        frames = []
        for camera in self.cameras:
            if camera not in images:
                raise ValueError(f"no image of camera {camera!r} (got {sorted(images)})")
            frame = np.asarray(images[camera])
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"{camera}: expected uint8 [H, W, 3] RGB, got {frame.dtype} {list(frame.shape)}")
            frames.append(frame)
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("no prompt")
        with self._lock:
            actions, stats = self.runner.infer(frames, prompt, request.get("seed"))
            self.num_requests += 1
            count = self.num_requests
        if not np.isfinite(actions).all():
            raise FloatingPointError("the model returned non-finite actions")
        seconds = time.time() - tick
        if count == 1 or count % 20 == 0:
            logger.info(
                f"query {count}: {seconds:.2f} s (prompt {stats['t_prefix']:.2f}, sampling {stats['t_sample']:.2f}, "
                f"denoising {stats['t_denoise']:.2f}) | frames {[list(f.shape) for f in frames]} | {prompt!r}"
            )
        return {"actions": actions.astype(np.float32).tolist(), "seconds": seconds, **stats}


def make_server(policy: Policy, host: str, port: int):
    """A websocket server answering with ``policy``; ``serve_forever()`` runs it, ``shutdown()`` ends it."""

    def handle(websocket) -> None:
        peer = "%s:%s" % websocket.remote_address[:2]  # not available any more once the connection is closed
        logger.info(f"connection from {peer} opened")
        try:
            websocket.send(msgpack.packb(policy.metadata, use_bin_type=True))
            for message in websocket:
                try:
                    reply = msgpack.packb(policy(decode_arrays(msgpack.unpackb(message, raw=False))), use_bin_type=True)
                except Exception as exc:  # the client raises on a text frame
                    logger.error(f"query failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                    reply = f"Error: {type(exc).__name__}: {exc}"
                websocket.send(reply)
        except ConnectionClosed:
            pass
        finally:
            logger.info(f"connection from {peer} closed")

    return serve(handle, host, port, max_size=None, compression=None, ping_interval=None)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def grey_frames(policy: Policy, side: int = 448) -> dict[str, np.ndarray]:
    return {camera: np.full((side, side, 3), 96, np.uint8) for camera in policy.cameras}


def selftest(policy: Policy) -> None:
    """Grey frames: this file's sampler and likelihood against the repository's, the same seed twice, time, memory."""
    runner, model = policy.runner, policy.runner.model
    images, prompt = grey_frames(policy), "put the blue cube on the cabinet"
    inputs = runner.model_inputs([images[camera] for camera in policy.cameras], prompt)
    z = runner.prior_sample(0)
    state = runner.encode_prefix(*inputs)
    sampled = runner.sample(state, z)
    with torch.no_grad(), runner.autocast():  # the repository's own path, in the precision of this server
        reference = model.sample(*inputs, z=z)
        z_back, logdet_shallow, logdet_deep = model.encode(*inputs, sampled)
        nll_reference = (0.5 * z_back.pow(2).mean(dim=(1, 2)) - logdet_shallow - logdet_deep) * z[0].numel()
        nll, z_cached = runner.nll(state, sampled)
    print(
        f"sampler against QwenStarFlowPolicy.sample: max |diff| {(sampled - reference).abs().max():.2e} (normalised units) | "
        f"likelihood against QwenStarFlowPolicy.encode: {float(nll[0]):.2f} vs {float(nll_reference[0]):.2f} nats | "
        f"round trip |encode(sample(z)) - z|: max {(z_cached - z).abs().max():.2e}"
    )
    for rep in range(3):
        if runner.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        first = policy({"images": images, "prompt": prompt, "seed": rep})
        again = policy({"images": images, "prompt": prompt, "seed": rep})
        actions = np.asarray(first["actions"])
        assert actions.shape == (runner.horizon, runner.action_dim) and np.isfinite(actions).all()
        joints, grippers = runner.normalizer.joint_dims, runner.normalizer.gripper_dims
        peak = torch.cuda.max_memory_allocated() / 2**30 if runner.device.type == "cuda" else 0.0
        print(
            f"request {rep}: {first['seconds']:.2f} s (prompt {first['t_prefix']:.2f}, sampling {first['t_sample']:.2f}, "
            f"denoising {first['t_denoise']:.2f}) | nll of the sample {first['nll_sampled']:.1f} nats, score step rms "
            f"{first['step_rms']:.4f} | same seed twice: max |diff| {np.abs(actions - np.asarray(again['actions'])).max():.2e} rad | "
            f"joints in [{actions[:, joints].min():.2f}, {actions[:, joints].max():.2f}] rad, gripper "
            f"{sorted(set(actions[:, grippers].ravel().tolist()))} | peak allocated {peak:.2f} GiB"
        )


def check_episode(policy: Policy, directory: Path, rows: list[int] | None, seed: int) -> None:
    """Open loop on a demonstration: its frames through the request path, the answer against what the operator did."""
    from starflow_policy.data.xarm7 import ACTIONS_FILE, VIDEO_FILE, episode_actions, read_frame

    runner, normalizer = policy.runner, policy.runner.normalizer
    with np.load(directory / ACTIONS_FILE) as data:
        demo = episode_actions(data["q"], data["gripper_desired"])  # [R - 1, 8]
    instruction = (directory / "instruction.txt").read_text().strip()
    if rows is None:
        rows = sorted({int(round(f * (len(demo) - 1))) for f in (0.0, 0.2, 0.4, 0.6, 0.8)})
    joints, grippers, dims = normalizer.joint_dims, normalizer.gripper_dims, runner.horizon * runner.action_dim
    print(f'{directory.name}: {len(demo)} actions, "{instruction}"')
    for t in rows:
        images = {camera: read_frame(directory / VIDEO_FILE.format(camera=camera), t) for camera in policy.cameras}
        target = demo[t : t + runner.horizon]
        target = np.concatenate([target, np.repeat(target[-1:], runner.horizon - len(target), axis=0)])
        reply = policy({"images": images, "prompt": instruction, "seed": seed})
        actions = np.asarray(reply["actions"])
        error = np.abs(actions[:, joints] - target[:, joints])
        state = runner.encode_prefix(*runner.model_inputs([images[camera] for camera in policy.cameras], instruction))
        with torch.no_grad():
            nll_demo, _ = runner.nll(state, torch.from_numpy(normalizer.normalize(target)).unsqueeze(0).to(runner.device))
        gripper = (actions[:, grippers] == (target[:, grippers] > normalizer.gripper_threshold)).mean()
        print(
            f"  row {t:4d}: joints off by {error.mean():.4f} rad on average, {error.max():.3f} at most, {error[0].max():.4f} "
            f"at the first target | gripper agrees on {100 * gripper:.0f} % of the steps | nats per dimension: "
            f"demonstration {float(nll_demo[0]) / dims:.3f}, sample {reply['nll_sampled'] / dims:.3f} | {reply['seconds']:.2f} s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True,
                        help="ckpt-* directory (model.safetensors, config.json, vlm_config.json, norm_stats.json, tokenizer/), "
                             "or a checkpoint on the Hugging Face Hub: <user>/<repo>/<folder>")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    parser.add_argument("--port", type=int, default=8330)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp32"],
                        help="of the VLM: bf16 as in training (9.5 GiB of GPU memory) or float32 (17 GiB, slower); the flow is float32 either way")
    parser.add_argument("--temperature", type=float, default=1.0, help="std of the latent; 0 = the same chunk for every seed")
    parser.add_argument("--denoise-strength", type=float, default=1.0, help="of the score step; 0 switches it off")
    parser.add_argument("--noise-std", type=float, default=None, help="sigma of the score step (default: the checkpoint's noise_std)")
    parser.add_argument("--no-center-crop", action="store_true", help="for checkpoints trained without image_aug")
    parser.add_argument("--selftest", action="store_true", help="check against the repository's sampler on grey frames, then exit")
    parser.add_argument("--episode", type=Path, default=None, help="check on this demonstration (an episode directory), then exit")
    parser.add_argument("--rows", type=int, nargs="+", default=None, help="--episode: the rows to query (default: five along the episode)")
    parser.add_argument("--seed", type=int, default=0, help="--episode: seed of the latents")
    args = parser.parse_args()

    tick = time.time()
    runner = Runner.from_checkpoint(
        args.checkpoint, device=args.device, precision=args.precision, center_crop=not args.no_center_crop,
        temperature=args.temperature, noise_std=args.noise_std, denoise_strength=args.denoise_strength,
    )  # fmt: skip
    policy = Policy(runner, args.checkpoint)
    memory = f", {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the GPU" if runner.device.type == "cuda" else ""
    logger.info(f"loaded in {time.time() - tick:.0f} s{memory}: {policy.metadata}")
    if args.selftest or args.episode is not None:
        if args.selftest:
            selftest(policy)
        if args.episode is not None:
            check_episode(policy, args.episode, args.rows, args.seed)
        return

    first = policy({"images": grey_frames(policy), "prompt": "warm up", "seed": 0})  # the first query of a process is slow
    again = policy({"images": grey_frames(policy), "prompt": "warm up", "seed": 0})
    policy.num_requests = 0
    logger.info(f"warm-up queries: {first['seconds']:.2f} s, then {again['seconds']:.2f} s")
    with make_server(policy, args.host, args.port) as server:
        logger.info(f"listening on ws://{args.host}:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
