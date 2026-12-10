"""Inputs of the context policy, prepared as nfvla prepared them for training.

* Instruction: SmolVLM's tokenizer on the bare text (no chat template), padded or truncated to exactly
  ``max_text_tokens`` ids. The model attends to the padding like to any other token, so the length is
  part of the input.
* Frames: resized with PIL to ``image_size`` and kept as uint8; the model scales and normalises them
  (``ContextStarFlowPolicy.normalize_images``). ``bicubic`` is the kernel of nfvla's training transform
  (``torchvision.transforms.Resize(..., BICUBIC)`` on PIL images). Its LIBERO server used PIL's default
  ``bilinear`` instead, on frames its client had already padded and resized to 224.

Frames are used as given. LIBERO renders upside down: nfvla's dataset and client rotate every frame by
180 degrees (``frame[::-1, ::-1]``) before this point, and so must the caller.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

INTERPOLATIONS = ("bicubic", "bilinear")


def prepare_images(frames: list[np.ndarray], image_size: tuple[int, int], interpolation: str = "bicubic") -> torch.Tensor:
    """``(H, W, 3)`` uint8 RGB frames -> uint8 ``[V, 3, image_h, image_w]``."""
    from PIL import Image

    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, got {interpolation!r}")
    resample = Image.BICUBIC if interpolation == "bicubic" else Image.BILINEAR
    height, width = image_size
    out = []
    for frame in frames:
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected (H, W, 3) uint8 frames, got {frame.shape} {frame.dtype}")
        resized = np.asarray(Image.fromarray(frame).resize((width, height), resample))
        out.append(torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1))
    return torch.stack(out)


class ContextProcessor:
    def __init__(self, tokenizer, max_text_tokens: int = 50):
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens

    @classmethod
    def from_pretrained(cls, path: str | Path, max_text_tokens: int = 50) -> "ContextProcessor":
        """``path``: the VLM's name or directory, or a tokenizer directory saved with a checkpoint."""
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(str(path)), max_text_tokens)

    def __call__(self, instructions: list[str]) -> dict[str, torch.Tensor]:
        if isinstance(instructions, str):
            instructions = [instructions]
        encoded = self.tokenizer(
            list(instructions),
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_text_tokens,
            truncation=True,
        )
        return {"input_ids": encoded["input_ids"]}

    def save_pretrained(self, path: str | Path) -> None:
        self.tokenizer.save_pretrained(str(path))
