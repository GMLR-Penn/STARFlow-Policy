"""Model configuration, saved as ``config.json`` next to every checkpoint."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class StarFlowPolicyConfig:
    # ---- deep block: the VLM ------------------------------------------------
    vlm_path: str = "Qwen/Qwen3-VL-4B-Instruct"
    # Recompute activations in the backward pass instead of storing them (identical gradients):
    #   "none"   3.4 GiB of activations per sample
    #   "vision" checkpoint the vision tower only: 2.4 GiB per sample, ~30% slower steps
    #   "all"    vision tower + language model: ~0.1 GiB per sample, ~1.9x slower steps
    gradient_checkpointing: str = "none"

    # ---- LoRA on the VLM (peft) ---------------------------------------------
    # use_lora is the switch. Off: every VLM weight is trained, which is also what a checkpoint
    # without this key means, and the lora_* values below are not used. On: the pretrained weights
    # are frozen and rank-lora_rank adapters on the VLM's linear layers are trained instead. The
    # flow and the deep block's input / output layers are trained either way.
    use_lora: bool = False
    lora_rank: int = 32
    lora_alpha: int = 16  # the adapter update is scaled by lora_alpha / lora_rank
    lora_dropout: float = 0.0
    lora_vision: bool = True  # False: adapters in the language model only, the vision tower stays as pretrained

    # ---- initialisation -----------------------------------------------------
    # None: the VLM is the pretrained one at vlm_path and the flow starts from scratch. A checkpoint
    # directory: fine-tune that policy instead. Its VLM (its LoRA adapters merged in, if it has any) takes
    # the place of the pretrained one: it is what is trained, or with use_lora the frozen base of the
    # adapters. Its flow is taken too when it has this model's shape (the same action_dim and flow sizes);
    # otherwise the flow starts from scratch. A LoRA checkpoint of a fine-tuned model holds no VLM
    # weights, so loading it reads this checkpoint again.
    finetune_from: str | None = None

    # ---- action chunk -------------------------------------------------------
    action_dim: int = 14  # [left arm 6, left gripper, right arm 6, right gripper]
    num_actions: int = 50  # H: action tokens appended after the prompt

    # ---- shallow flow (unconditioned, alternating direction) ----------------
    shallow_blocks: int = 3
    shallow_layers: int = 3  # transformer layers per shallow block
    shallow_hidden: int = 1024
    shallow_heads: int = 16
    shallow_use_rope: bool = True  # False: learned absolute position table

    # ---- coupling parameterisation (shared by shallow and deep blocks) ------
    use_softplus: bool = True  # sigma = softplus(raw + c); False: sigma = exp(raw)
    soft_clip: float = 4.0  # bound raw scale and shift with c * tanh(out / c); 0 disables

    # ---- training-time input noise on normalised actions --------------------
    noise_std: float = 0.05

    # ---- observation --------------------------------------------------------
    cameras: list[str] = field(default_factory=lambda: ["head_camera", "left_camera", "right_camera"])
    image_size: list[int] = field(default_factory=lambda: [256, 320])  # (H, W), multiples of 32
    prompt_template: str = "{instruction}"

    def __post_init__(self) -> None:
        self.cameras = list(self.cameras)
        self.image_size = [int(v) for v in self.image_size]
        self.finetune_from = str(self.finetune_from) if self.finetune_from else None  # "" switches it off too
        if len(self.image_size) != 2:
            raise ValueError(f"image_size must be (H, W), got {self.image_size}")
        if self.gradient_checkpointing not in ("none", "vision", "all"):
            raise ValueError(f"gradient_checkpointing must be none, vision or all, got {self.gradient_checkpointing!r}")
        if self.use_lora and self.lora_rank < 1:
            raise ValueError(f"use_lora needs a positive lora_rank, got {self.lora_rank}")
        if self.shallow_hidden % self.shallow_heads:
            raise ValueError("shallow_hidden must be divisible by shallow_heads")
        if "{instruction}" not in self.prompt_template:
            raise ValueError("prompt_template must contain '{instruction}'")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "StarFlowPolicyConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "StarFlowPolicyConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
