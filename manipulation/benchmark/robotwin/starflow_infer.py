"""Inference for the RoboTwin benchmark of a starflow-policy checkpoint (imports ``starflow_policy`` from the
repository this directory is part of).

What lives here and why it is not ``starflow_policy.policy.StarFlowPolicy``:

* ``load_model``      ``starflow_policy.lowmem.load_low_memory``, which was written here first.
                      The checkpoint is 4.55 B float32 parameters (18.2 GB); the machine the benchmark was
                      written on has one 16 GB GPU and 30 GB of RAM, so ``QwenStarFlowPolicy.from_checkpoint``
                      (random-initialised model + a second full copy from ``load_file``) fits neither. The
                      model is built on the meta device and filled tensor by tensor (which is also the fast
                      way to load it on a larger machine). With ``vlm_precision="bf16"`` the weights and
                      biases of the VLM's Linear / Conv layers are stored in bfloat16 and the VLM runs under
                      bf16 autocast; every other parameter (norm gains, position tables, the token-embedding
                      table, the shallow flow, deep_in, <sos>, deep_head) stays float32. That is the numerics
                      of the training forward pass (accelerate bf16 autocast over float32 weights: autocast
                      casts exactly those weights to bf16 at every call). The token-embedding table (389 M
                      parameters, lookups only) is kept in host memory.
* ``prepare_images``  the test-time image path: centre crop of 90 % of the area, resize to ``image_size``,
                      uint8. Same crop box as ``starflow_policy.data.robotwin.prepare_images``; the resize
                      kernel is a parameter here. The benchmark default is bilinear, the one all published
                      numbers were produced with (this file was written when ``starflow_policy/data/`` was
                      not yet in the repository); ``interpolation="cubic"`` is the training kernel for
                      240 x 320 frames. See README.md, "Inference".
* ``StarFlowRunner``   the sampler of ``QwenStarFlowPolicy.sample`` (same calls in the same order) plus
                      score-based denoising, which the repository does not implement.

Score-based denoising (TARFlow, Zhai et al. 2024, sec. 3.3). The flow is trained on actions perturbed by
Gaussian noise of std ``noise_std`` (normalised units), so a sample ``y`` follows the noisy distribution.
One Tweedie step gives the posterior mean of the clean chunk::

    a_hat = y + sigma^2 * grad_y log p(y | images, instruction),      sigma = noise_std

``log p`` is the model's own exact likelihood (shallow blocks + VLM deep block). The prompt is encoded once
and its key/value cache is reused for the 50 sampling steps and for the likelihood pass, whose graph then
only spans the action tokens.
"""

from __future__ import annotations

import copy
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

REPO = Path(__file__).resolve().parents[2]  # benchmark/robotwin -> the directory that holds starflow_policy
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from starflow_policy.flow import coupling_decode, coupling_encode, full_precision  # noqa: E402
from starflow_policy.hub import resolve_checkpoint  # noqa: E402
from starflow_policy.lowmem import HostEmbedding, load_low_memory  # noqa: E402,F401  (HostEmbedding: re-exported)
from starflow_policy.model import NORM_STATS_NAME, Prefix, QwenStarFlowPolicy  # noqa: E402
from starflow_policy.normalize import ActionNormalizer  # noqa: E402
from starflow_policy.processor import PolicyProcessor  # noqa: E402

TOKENIZER_DIR = "tokenizer"
CROP_AREA = 0.9  # starflow_policy.data.robotwin.CROP_AREA: random 90 % crops in training, the centre crop at test time
INTERPOLATIONS = {
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
    "nearest": cv2.INTER_NEAREST,
}


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def jpeg_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """What a training frame went through between the simulator and the model.

    The RoboTwin 2.0 demonstrations store every frame as a JPEG written by ``cv2.imencode(".jpg", rgb)``
    (default quality; the "legacy" byte format of RoboTwin/data/decode_image_bit.py) and are read back with
    ``cv2.imdecode``. Simulator frames at evaluation time are raw renders, so they take the same round trip.
    """
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb))
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def crop_box(height: int, width: int, area: float = CROP_AREA) -> tuple[int, int, int, int]:
    """Centred box covering ``area`` of the image at the image's aspect ratio -> (top, left, h, w)."""
    scale = math.sqrt(area)
    crop_h, crop_w = int(round(height * scale)), int(round(width * scale))
    return (height - crop_h) // 2, (width - crop_w) // 2, crop_h, crop_w


def prepare_images(
    images: list[np.ndarray],
    image_size: tuple[int, int],
    center_crop: bool = True,
    interpolation: str = "linear",
    crop_area: float = CROP_AREA,
) -> torch.Tensor:
    """``(H, W, 3)`` uint8 RGB frames -> uint8 ``[N, 3, image_h, image_w]`` (test-time path, no augmentation)."""
    height, width = image_size
    out = []
    for image in images:
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected (H, W, 3) uint8, got {image.shape} {image.dtype}")
        if center_crop:
            top, left, crop_h, crop_w = crop_box(image.shape[0], image.shape[1], crop_area)
            image = image[top : top + crop_h, left : left + crop_w]
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=INTERPOLATIONS[interpolation])
        out.append(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))
    return torch.stack(out)


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #
def load_model(
    checkpoint: str | Path, device: str = "cuda", vlm_precision: str = "bf16", verbose: bool = True
) -> QwenStarFlowPolicy:
    """Strict, low-memory load of a checkpoint (a directory, or ``<user>/<repo>/<folder>`` on the Hugging Face
    Hub). ``vlm_precision``: ``bf16`` (see module docstring) or ``fp32``."""
    return load_low_memory(checkpoint, device=device, vlm_precision=vlm_precision, verbose=verbose)


def build_processor(model: QwenStarFlowPolicy, tokenizer_path: str | Path) -> PolicyProcessor:
    """``starflow_policy.policy.build_processor`` without importing that module (it pulls in the training data code)."""
    config = model.config
    vision = model.vlm.config.vision_config
    return PolicyProcessor.from_pretrained(
        str(tokenizer_path),
        image_size=config.image_size,
        num_cameras=len(config.cameras),
        prompt_template=config.prompt_template,
        patch_size=vision.patch_size,
        merge_size=vision.spatial_merge_size,
    )


# --------------------------------------------------------------------------- #
# Sampling + score-based denoising
# --------------------------------------------------------------------------- #
@dataclass
class PrefixState:
    """The encoded prompt: everything the action tokens need from the images and the instruction."""

    prefix: Prefix
    cache: object  # DynamicCache holding [prompt ; <sos>]
    hidden_sos: torch.Tensor  # [B, 1, C] VLM output at <sos> (parameters of u_0)
    prompt_len: int


class StarFlowRunner:
    def __init__(
        self,
        model: QwenStarFlowPolicy,
        processor: PolicyProcessor,
        normalizer: ActionNormalizer,
        vlm_precision: str = "bf16",
        center_crop: bool = True,
        interpolation: str = "linear",
        noise_std: float | None = None,
        denoise_strength: float = 1.0,
        temperature: float = 1.0,
    ):
        self.model = model
        self.processor = processor
        self.normalizer = normalizer
        self.config = model.config
        self.device = model.sos.device
        self.amp = vlm_precision == "bf16" and self.device.type == "cuda"
        self.vlm_precision = vlm_precision
        self.center_crop = center_crop
        self.interpolation = interpolation
        self.noise_std = float(self.config.noise_std if noise_std is None else noise_std)
        self.denoise_strength = float(denoise_strength)
        self.temperature = float(temperature)
        self.horizon, self.action_dim = self.config.num_actions, self.config.action_dim

    @classmethod
    def from_checkpoint(cls, checkpoint: str | Path, device: str = "cuda", vlm_precision: str = "bf16", **kwargs):
        """``checkpoint``: a directory, or a checkpoint on the Hugging Face Hub (``<user>/<repo>/<folder>``)."""
        checkpoint = resolve_checkpoint(checkpoint)
        model = load_model(checkpoint, device=device, vlm_precision=vlm_precision)
        processor = build_processor(model, checkpoint / TOKENIZER_DIR)
        normalizer = ActionNormalizer.load(checkpoint / NORM_STATS_NAME)
        return cls(model, processor, normalizer, vlm_precision=vlm_precision, **kwargs)

    def autocast(self):
        """bf16 autocast around the VLM calls only; flow blocks, deep_in and the couplings run in float32."""
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    # ---- inputs ----------------------------------------------------------------
    def model_inputs(self, images: dict[str, np.ndarray] | list[np.ndarray], instruction: str):
        """Camera frames (dict keyed by ``config.cameras`` or a list in that order) + instruction -> tensors."""
        cameras = self.config.cameras
        if isinstance(images, dict):
            images = [images[camera] for camera in cameras]
        if len(images) != len(cameras):
            raise ValueError(f"expected {len(cameras)} images ({cameras}), got {len(images)}")
        pixels = prepare_images(
            images, tuple(self.config.image_size), center_crop=self.center_crop, interpolation=self.interpolation
        )
        batch = self.processor([instruction])
        return (
            batch["input_ids"].to(self.device),
            batch["attention_mask"].to(self.device),
            pixels.unsqueeze(0).to(self.device),
        )

    # ---- deep-block plumbing ------------------------------------------------------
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
        """Invert the flow for latent ``z [B, H, D]`` -> normalised (noisy-distribution) chunk ``[B, H, D]``."""
        model, lm, prefix = self.model, self.model.language_model, state.prefix
        use_softplus = self.config.use_softplus
        cache = copy.deepcopy(state.cache)  # the prefix cache stays intact for the likelihood pass
        hidden = state.hidden_sos
        z = full_precision(z)
        u = torch.empty_like(z)
        for j in range(self.horizon):
            raw, shift = model.deep_head(hidden)
            u[:, j] = coupling_decode(z[:, j], raw[:, 0], shift[:, 0], use_softplus)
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
        """Exact negative log-likelihood of normalised chunks given the prompt, in nats, summed over the
        H x D dimensions (without the ``0.5 log 2 pi`` constant) -> ``(nll [B], z [B, H, D])``.

        Equal to ``QwenStarFlowPolicy.encode`` (teacher forcing), but the prompt comes from the cache, so the
        autograd graph of a gradient with respect to ``actions`` covers the H action tokens only.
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
        """One Tweedie step: ``sample + strength * sigma^2 * grad log p(sample)`` -> ``(denoised, nll of sample [B])``."""
        y = sample.detach().float().requires_grad_(True)
        with torch.enable_grad():
            nll, _ = self.nll(state, y)
            (grad,) = torch.autograd.grad(nll.sum(), y)
        return (y - self.denoise_strength * self.noise_std**2 * grad).detach(), nll.detach()

    # ---- one request -------------------------------------------------------------
    def prior_sample(self, seed: int | None, batch: int = 1) -> torch.Tensor:
        """``z ~ N(0, temperature^2 I)``, drawn on the CPU so a seed gives the same latent on any device."""
        generator = None if seed is None else torch.Generator().manual_seed(int(seed))
        z = torch.randn(batch, self.horizon, self.action_dim, generator=generator) * self.temperature
        return z.to(self.device)

    def infer(
        self,
        images: dict[str, np.ndarray] | list[np.ndarray],
        instruction: str,
        seed: int | None = None,
        denoise: bool = True,
        return_stats: bool = False,
    ):
        """RGB frames + instruction -> ``[H, 14]`` absolute joint targets (hard {0, 1} grippers)."""
        tick = time.time()
        state = self.encode_prefix(*self.model_inputs(images, instruction))
        t_prefix = time.time()
        sampled = self.sample(state, self.prior_sample(seed))
        t_sample = time.time()
        if denoise and self.denoise_strength > 0:
            normed, nll_before = self.denoise(state, sampled)
        else:
            normed, nll_before = sampled, None
            if return_stats:  # the likelihood of the sample is reported with or without the score step
                with torch.no_grad():
                    nll_before, _ = self.nll(state, sampled)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_denoise = time.time()
        actions = self.normalizer.unnormalize(normed[0].float().cpu().numpy())
        if not return_stats:
            return actions
        stats = {
            "t_prefix": t_prefix - tick,
            "t_sample": t_sample - t_prefix,
            "t_denoise": t_denoise - t_sample,
            "nll_before": float(nll_before[0]),  # of the sample, before the score step if there is one
            "step_rms": float((normed - sampled).pow(2).mean().sqrt()),
            "sampled": sampled,
            "normed": normed,
            "state": state,
        }
        return actions, stats
