"""Inference wrapper and action-error metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data.robotwin import prepare_images
from .hub import resolve_checkpoint
from .lowmem import load_low_memory
from .model import NORM_STATS_NAME, QwenStarFlowPolicy
from .normalize import ActionNormalizer
from .processor import PolicyProcessor

TOKENIZER_DIR = "tokenizer"


def build_processor(model: QwenStarFlowPolicy, tokenizer_path: str | Path | None = None) -> PolicyProcessor:
    """The processor matching a model's camera count, image size and prompt template."""
    config = model.config
    vision = model.vlm.config.vision_config
    return PolicyProcessor.from_pretrained(
        str(tokenizer_path or config.vlm_path),
        image_size=config.image_size,
        num_cameras=len(config.cameras),
        prompt_template=config.prompt_template,
        patch_size=vision.patch_size,
        merge_size=vision.spatial_merge_size,
    )


def action_errors(predicted: torch.Tensor, target: torch.Tensor, normalizer: ActionNormalizer) -> dict[str, float]:
    """Compare normalised action chunks ``[B, H, D]``: joint error in radians and gripper agreement."""
    pred_raw = normalizer.unnormalize_torch(predicted)
    target_raw = normalizer.unnormalize_torch(target)
    joints = torch.as_tensor(normalizer.joint_dims, device=predicted.device)
    grippers = torch.as_tensor(normalizer.gripper_dims, device=predicted.device)
    return {
        "sample_mse_norm": (predicted.float() - target.float()).pow(2).mean().item(),
        "sample_joint_l1_rad": (pred_raw[..., joints] - target_raw[..., joints]).abs().mean().item(),
        "sample_gripper_acc": (pred_raw[..., grippers] == target_raw[..., grippers]).float().mean().item(),
    }


class StarFlowPolicy:
    """A checkpoint behind one call: RGB frames + an instruction -> ``[H, 14]`` absolute joint targets."""

    def __init__(
        self,
        model: QwenStarFlowPolicy,
        processor: PolicyProcessor,
        normalizer: ActionNormalizer,
        center_crop: bool = True,
        precision: str = "fp32",
    ):
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"precision must be fp32 or bf16, got {precision!r}")
        self.model = model.eval()
        self.processor = processor
        self.normalizer = normalizer
        self.center_crop = center_crop  # True for checkpoints trained with image_aug (random 90% crops)
        # Sampling inverts 50 autoregressive steps and three shallow blocks, so rounding errors feed
        # forward. float32 inverts the flow exactly; bf16 is faster but perturbs the sampled actions.
        self.precision = precision

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str = "cuda",
        center_crop: bool = True,
        precision: str = "fp32",
        low_memory: bool = False,
    ) -> "StarFlowPolicy":
        """``path``: a checkpoint directory, or a checkpoint on the Hugging Face Hub, downloaded on first use:
        ``Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean`` (``starflow_policy/hub.py``).

        ``low_memory`` (full checkpoints only) fills the model tensor by tensor instead of holding two
        copies of it in host memory, and stores the VLM in ``precision``: with ``bf16`` the 18 GB RoboTwin
        checkpoint takes 8.7 GB of a GPU (``starflow_policy/lowmem.py``). The sampled actions are those of
        the same ``precision`` without it."""
        path = resolve_checkpoint(path)
        if low_memory:
            if precision == "bf16" and torch.device(device).type != "cuda":
                # predict() only enables autocast on cuda, and bf16 weights cannot run without it
                raise ValueError("low_memory with precision='bf16' needs a cuda device; use precision='fp32' on the CPU")
            model = load_low_memory(path, device=device, vlm_precision=precision)
        else:
            # a LoRA checkpoint is merged into its pretrained VLM: same actions, no adapter cost per sampling step
            model = QwenStarFlowPolicy.from_checkpoint(path, device=device, merge_lora=True)
        tokenizer_dir = path / TOKENIZER_DIR
        processor = build_processor(model, tokenizer_dir if tokenizer_dir.is_dir() else None)
        normalizer = ActionNormalizer.load(path / NORM_STATS_NAME)
        return cls(model, processor, normalizer, center_crop=center_crop, precision=precision)

    @property
    def device(self) -> torch.device:
        return self.model.sos.device

    @torch.no_grad()
    def predict(
        self,
        images: dict[str, np.ndarray] | list[np.ndarray],
        instruction: str,
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> np.ndarray:
        """``images``: ``(H, W, 3)`` uint8 RGB per camera, as a dict keyed by ``config.cameras`` or a list in that order."""
        config = self.model.config
        if isinstance(images, dict):
            images = [images[camera] for camera in config.cameras]
        if len(images) != len(config.cameras):
            raise ValueError(f"expected {len(config.cameras)} images ({config.cameras}), got {len(images)}")
        pixels = prepare_images(images, tuple(config.image_size), image_aug=False, center_crop=self.center_crop)
        batch = self.processor([instruction])
        z = None
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
            z = torch.randn(1, config.num_actions, config.action_dim, generator=generator) * temperature
            z = z.to(self.device)
        use_amp = self.precision == "bf16" and self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            actions = self.model.sample(
                batch["input_ids"].to(self.device),
                batch["attention_mask"].to(self.device),
                pixels.unsqueeze(0).to(self.device),
                temperature=temperature,
                z=z,
            )
        return self.normalizer.unnormalize(actions[0].float().cpu().numpy())
