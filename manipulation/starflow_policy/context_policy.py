"""Inference wrapper of the context policy: frames + instruction + robot state -> an action chunk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .context_model import ContextStarFlowPolicy, is_nfvla_config
from .context_processor import INTERPOLATIONS, ContextProcessor, prepare_images
from .hub import resolve_checkpoint
from .model import CONFIG_NAME, NORM_STATS_NAME
from .normalize import ZScoreNormalizer

TOKENIZER_DIR = "tokenizer"


class ContextPolicy:
    """A checkpoint behind one call: RGB frames, an instruction and the robot state -> ``[H, D]`` actions.

    The defaults are the training-time inputs in float32. They are not the configuration nfvla evaluated
    on LIBERO, which resized with ``interpolation="bilinear"``, sampled under bf16 autocast and applied a
    score-denoising step that this repository does not have for this policy.
    """

    def __init__(
        self,
        model: ContextStarFlowPolicy,
        processor: ContextProcessor,
        normalizer: ZScoreNormalizer,
        precision: str = "fp32",
        interpolation: str = "bicubic",
    ):
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"precision must be fp32 or bf16, got {precision!r}")
        if interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}")
        config = model.config
        if (normalizer.action_dim, normalizer.state_dim) != (config.action_dim, config.proprio_dim):
            raise ValueError(
                f"the normalisation statistics are for {normalizer.action_dim}-D actions and a "
                f"{normalizer.state_dim}-D state, the model for {config.action_dim} and {config.proprio_dim}"
            )
        self.model = model.eval()
        self.processor = processor
        self.normalizer = normalizer
        self.precision = precision  # float32 inverts the flow exactly; bf16 is faster and perturbs the samples
        self.interpolation = interpolation

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str = "cuda",
        precision: str = "fp32",
        norm_stats: str | Path | None = None,
        interpolation: str = "bicubic",
    ) -> "ContextPolicy":
        """``path``: a checkpoint of this repository, or one written by nfvla; a directory, or a checkpoint on
        the Hugging Face Hub, downloaded on first use: ``Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO``
        (``starflow_policy/hub.py``).

        nfvla wrote neither the normalisation statistics nor the tokenizer into its checkpoints. ``norm_stats``
        names the JSON the run was trained with; it is not needed when that file is in the checkpoint as
        ``norm_stats.json``, where the LIBERO checkpoint on the Hub has it (``norm_stats/libero.json`` is the
        same file, for a directory nfvla wrote). The tokenizer is read from the VLM path in the config.
        ``scripts/convert_nfvla.py`` writes a directory that holds both.
        """
        path = resolve_checkpoint(path)
        nfvla = is_nfvla_config(json.loads((path / CONFIG_NAME).read_text()))
        if norm_stats is None:
            norm_stats = path / NORM_STATS_NAME
            if nfvla and not norm_stats.is_file():
                raise ValueError(
                    f"{path} is an nfvla checkpoint, which does not hold its normalisation statistics: "
                    "pass norm_stats=<the JSON it was trained with> (norm_stats/libero.json for the LIBERO checkpoint)"
                )
        if nfvla:
            model = ContextStarFlowPolicy.from_nfvla_checkpoint(path, device=device)
        else:
            model = ContextStarFlowPolicy.from_checkpoint(path, device=device)
        normalizer = ZScoreNormalizer.load(norm_stats)
        tokenizer = path / TOKENIZER_DIR
        processor = ContextProcessor.from_pretrained(
            tokenizer if tokenizer.is_dir() else model.config.vlm_path, model.config.max_text_tokens
        )
        return cls(model, processor, normalizer, precision=precision, interpolation=interpolation)

    @property
    def device(self) -> torch.device:
        return self.model.vlm_proj.weight.device

    @torch.no_grad()
    def predict(
        self,
        images: dict[str, np.ndarray] | list[np.ndarray],
        instruction: str,
        proprio: np.ndarray,
        temperature: float = 1.0,
        seed: int | None = None,
        denoise: bool = False,
        denoise_strength: float = 1.0,
        noise_std: float | None = None,
        return_stats: bool = False,
    ):
        """``images``: ``(H, W, 3)`` uint8 RGB per camera, as a dict keyed by ``config.cameras`` or a list in
        that order. ``proprio``: the raw robot state, ``[proprio_dim]``. Returns raw actions ``[H, D]``.

        ``denoise`` applies one score-based denoising step to the sample (``ContextStarFlowPolicy.denoise``;
        ``noise_std=None``: the checkpoint's). With ``return_stats`` the result is ``(actions, stats)``:
        the NLL of the sample in nats, the RMS of the step, and the normalised chunk before and after it.
        """
        config = self.model.config
        if isinstance(images, dict):
            images = [images[camera] for camera in config.cameras]
        if len(images) != len(config.cameras):
            raise ValueError(f"expected {len(config.cameras)} images ({config.cameras}), got {len(images)}")
        proprio = np.asarray(proprio, dtype=np.float32)
        if proprio.shape != (config.proprio_dim,):
            raise ValueError(f"expected a state of {config.proprio_dim} values, got shape {proprio.shape}")
        pixels = prepare_images(images, tuple(config.image_size), self.interpolation)
        input_ids = self.processor([instruction])["input_ids"].to(self.device)
        state = torch.from_numpy(self.normalizer.normalize_state(proprio)).unsqueeze(0).to(self.device)
        shape = (1, config.num_actions, config.action_dim)
        if seed is not None:  # drawn on the CPU, so a seed gives the same latent on any device
            z = (torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * temperature).to(self.device)
        else:
            z = torch.randn(shape, device=self.device) * temperature
        use_amp = self.precision == "bf16" and self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            context = self.model.condition(input_ids, pixels.unsqueeze(0).to(self.device), state)
            sampled = self.model.flow_decode(context, z)
            normed, nll = sampled, None
            if denoise and denoise_strength > 0:
                normed, nll = self.model.denoise(context, sampled, strength=denoise_strength, noise_std=noise_std)
            elif return_stats:  # the likelihood of the sample is reported with or without the step
                nll, _ = self.model.nll(context, sampled)
        actions = self.normalizer.unnormalize_actions(normed[0].float().cpu().numpy())
        if not return_stats:
            return actions
        sampled, normed = sampled[0].float().cpu().numpy(), normed[0].float().cpu().numpy()
        stats = {
            "nll_sampled": float(nll[0]),
            "step_rms": float(np.sqrt(((normed - sampled) ** 2).mean())),
            "sampled": sampled,
            "normed": normed,
        }
        return actions, stats
