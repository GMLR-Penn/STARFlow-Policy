"""RoboTwin 2.0 HDF5 episodes -> (images, instruction, normalised action chunk).

Episode layout (``<root>/<split>/<task>/<embodiment>/``)::

    data/episode_0000012.hdf5
        joint_action/vector            [T, 14]  absolute joint targets
                                                [left arm 6, left gripper, right arm 6, right gripper]
        observation/<camera>/rgb       [T]      JPEG buffers (240 x 320)
    instruction/episode_0000012.json   {"seen": [...], "unseen": [...]}

A sample is one frame ``t``: the camera images at ``t`` and the action chunk
``vector[t + 1 : t + 1 + H]`` (the joint targets that follow the observation),
padded at the end of the episode by repeating the final target. No
proprioceptive state is returned.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from ..normalize import ActionNormalizer
from .image_codec import decode_image

CROP_AREA = 0.9  # openvla-oft: random crop of 90% of the image area in training, centre crop at test time


def crop_and_resize(
    image: np.ndarray, size: tuple[int, int], crop_area: float = 1.0, random_crop: bool = False
) -> np.ndarray:
    """Crop ``crop_area`` of the image (same aspect ratio; random or centred) and resize to ``size`` (H, W)."""
    height, width = image.shape[:2]
    if crop_area < 1.0:
        side = math.sqrt(crop_area)
        crop_h, crop_w = max(1, round(height * side)), max(1, round(width * side))
        if random_crop:
            top, left = random.randint(0, height - crop_h), random.randint(0, width - crop_w)
        else:
            top, left = (height - crop_h) // 2, (width - crop_w) // 2
        image = image[top : top + crop_h, left : left + crop_w]
    if image.shape[:2] != tuple(size):
        shrink = image.shape[0] > size[0] and image.shape[1] > size[1]
        image = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    return np.ascontiguousarray(image)


def prepare_images(
    images: list[np.ndarray], size: tuple[int, int], image_aug: bool, center_crop: bool, color_jitter=None
) -> torch.Tensor:
    """RGB arrays -> uint8 ``[V, 3, H, W]``; the one preprocessing path shared by training and inference."""
    out = []
    for image in images:
        crop_area = CROP_AREA if (image_aug or center_crop) else 1.0
        tensor = torch.from_numpy(crop_and_resize(image, size, crop_area, random_crop=image_aug)).permute(2, 0, 1)
        if image_aug and color_jitter is not None:
            tensor = color_jitter(tensor)
        out.append(tensor)
    return torch.stack(out)


def load_metas(path: str | Path, splits: list[str] | None = None, tasks: list[str] | None = None) -> list[dict]:
    """Read the episode index written by ``scripts/prepare_robotwin.py`` and filter it."""
    episodes = json.loads(Path(path).read_text())["episodes"]
    if splits:
        episodes = [e for e in episodes if e["split"] in set(splits)]
    if tasks:
        episodes = [e for e in episodes if e["task"] in set(tasks)]
    if not episodes:
        raise ValueError(f"no episodes left in {path} after filtering (splits={splits}, tasks={tasks})")
    return episodes


class RoboTwinDataset(Dataset):
    def __init__(
        self,
        episodes: list[dict],
        normalizer: ActionNormalizer,
        cameras: list[str],
        image_size: tuple[int, int] | list[int],
        num_actions: int = 50,
        training: bool = True,
        image_aug: bool = True,
        center_crop: bool | None = None,
        instruction_split: str = "seen",
    ):
        self.episodes = episodes
        self.normalizer = normalizer
        self.cameras = list(cameras)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.num_actions = num_actions
        self.training = training
        self.image_aug = image_aug and training
        # at test time, look at the same field of view the augmented model was trained on
        self.center_crop = image_aug if center_crop is None else center_crop
        self.instruction_split = instruction_split
        # frame t needs a following action, so the last frame of an episode is not a sample
        self.cum_frames = np.cumsum([e["length"] - 1 for e in episodes])
        self.color_jitter = None
        if self.image_aug:
            from torchvision.transforms import v2

            self.color_jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

    def __len__(self) -> int:
        return int(self.cum_frames[-1])

    def locate(self, index: int) -> tuple[int, int]:
        episode = int(np.searchsorted(self.cum_frames, index, side="right"))
        start = 0 if episode == 0 else int(self.cum_frames[episode - 1])
        return episode, index - start

    def _instruction(self, episode: dict) -> str:
        choices = json.loads(Path(episode["instruction"]).read_text())[self.instruction_split]
        return random.choice(choices) if self.training else choices[0]

    def __getitem__(self, index: int) -> dict:
        episode_idx, t = self.locate(index)
        episode = self.episodes[episode_idx]
        horizon = self.num_actions
        with h5py.File(episode["path"], "r") as f:
            actions = f["joint_action/vector"][t + 1 : t + 1 + horizon]
            frames = [decode_image(f[f"observation/{camera}/rgb"][t]) for camera in self.cameras]
        if len(actions) < horizon:
            actions = np.concatenate([actions, np.repeat(actions[-1:], horizon - len(actions), axis=0)])
        return {
            "images": prepare_images(frames, self.image_size, self.image_aug, self.center_crop, self.color_jitter),
            "actions": torch.from_numpy(self.normalizer.normalize(actions)),
            "instruction": self._instruction(episode),
        }


class Collator:
    """Stack a list of samples and tokenise their instructions (left-padded)."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.processor([s["instruction"] for s in samples])
        batch["images"] = torch.stack([s["images"] for s in samples])
        batch["actions"] = torch.stack([s["actions"] for s in samples])
        return batch


class InfiniteSampler(Sampler[int]):
    """Endless stream of shuffled indices; each process gets its own seed so ranks see different data."""

    def __init__(self, size: int, seed: int):
        self.size = size
        self.seed = seed

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.randperm(self.size, generator=generator).tolist()


def _seed_worker(worker_id: int) -> None:
    seed = torch.utils.data.get_worker_info().seed % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def build_train_dataloader(
    dataset: RoboTwinDataset, processor, batch_size: int, num_workers: int, seed: int
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=InfiniteSampler(len(dataset), seed),
        num_workers=num_workers,
        collate_fn=Collator(processor),
        worker_init_fn=_seed_worker,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
