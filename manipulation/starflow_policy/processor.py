"""Prompt construction, tokenisation and image patchification for Qwen3-VL.

The stock ``Qwen3VLProcessor`` resizes every image on the CPU and expands the
image placeholders per call. Here all cameras share one fixed resolution, so the
prompt layout is known up front and the pixel pipeline (normalise + patchify)
is a few tensor ops that run on the GPU inside the model.
``tests/test_processor.py`` checks both against the stock processor.

Sequence layout (left-padded so the action tokens of every sample line up)::

    [pad ...] <|im_start|>user\n
              <|vision_start|> <|image_pad|> x N <|vision_end|>     (one per camera)
              {instruction} <|im_end|>\n <|im_start|>assistant\n
"""

from __future__ import annotations

import torch

IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"


class PolicyProcessor:
    def __init__(
        self,
        tokenizer,
        image_size: tuple[int, int] | list[int],
        num_cameras: int,
        prompt_template: str = "{instruction}",
        patch_size: int = 16,
        merge_size: int = 2,
        max_instruction_tokens: int = 128,
    ):
        height, width = image_size
        factor = patch_size * merge_size
        if height % factor or width % factor:
            raise ValueError(f"image_size {tuple(image_size)} must be multiples of {factor}")
        self.tokenizer = tokenizer
        self.image_size = (int(height), int(width))
        self.num_cameras = num_cameras
        self.prompt_template = prompt_template
        self.max_instruction_tokens = max_instruction_tokens
        self.tokens_per_image = (height // factor) * (width // factor)
        self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        self.pad_token_id = tokenizer.pad_token_id
        vision = (VISION_START + IMAGE_PAD * self.tokens_per_image + VISION_END) * num_cameras
        self._head = tokenizer("<|im_start|>user\n" + vision, add_special_tokens=False)["input_ids"]
        self._tail = tokenizer("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]

    @classmethod
    def from_pretrained(cls, path: str, **kwargs) -> "PolicyProcessor":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(path), **kwargs)

    def encode(self, instruction: str) -> list[int]:
        text = self.prompt_template.format(instruction=instruction.strip())
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"][: self.max_instruction_tokens]
        return self._head + ids + self._tail

    def __call__(self, instructions: list[str]) -> dict[str, torch.Tensor]:
        """Tokenise a batch of instructions -> left-padded ``input_ids`` / ``attention_mask`` ``[B, L]``."""
        encoded = [self.encode(text) for text in instructions]
        length = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(encoded), length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), length), dtype=torch.long)
        for row, ids in enumerate(encoded):
            input_ids[row, length - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, length - len(ids) :] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def patchify_images(
    images: torch.Tensor,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    mean: float = 0.5,
    std: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 ``[N, 3, H, W]`` -> Qwen ``pixel_values [N * gh * gw, 3 * tps * p * p]`` and ``grid_thw [N, 3]``.

    Matches ``Qwen2VLImageProcessor``: rescale to [0, 1], normalise, repeat the
    still frame ``temporal_patch_size`` times, and emit patches grouped by
    ``merge_size x merge_size`` windows in raster order.
    """
    num, channels, height, width = images.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    x = (images.float() / 255.0 - mean) / std
    x = x.unsqueeze(1).expand(num, temporal_patch_size, channels, height, width)
    x = x.reshape(
        num, 1, temporal_patch_size, channels,
        grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )  # fmt: skip
    x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    pixel_values = x.reshape(num * grid_h * grid_w, channels * temporal_patch_size * patch_size * patch_size)
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long, device=images.device).expand(num, 3)
    return pixel_values, grid_thw
