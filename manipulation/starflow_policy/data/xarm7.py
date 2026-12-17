"""xArm7 teleoperation episodes -> (images, instruction, normalised action chunk).

Episode layout (``<root>/<task>/episodes/<episode>/``, indexed by ``scripts/prepare_xarm7.py``)::

    actions_10hz.npz            q                [R, 7]  measured joint angles, rad
                                gripper_desired  [R]     gripper command, 1 = open ... 0 = closed
    <camera>_square_10fps.mp4   R frames of 448 x 448; frame k was taken at row k   (cameras: left, wrist)
    instruction.txt

A sample is one row ``t``, built like a RoboTwin sample: the camera frames at ``t`` and the ``H``
absolute joint targets that follow it. With the dataset's 8-D action

    action[k] = [q[k + 1], gripper_desired[k]]

the chunk is ``action[t : t + H]``: the joint angles reached one to ``H`` rows later and the gripper
commands issued from ``t`` on, padded at the end of the episode by repeating the final target (hold
the last pose). The last row has no successor, so an episode of ``length`` R gives R - 1 samples.

Every video holds a single keyframe, so frame ``t`` costs decoding frames ``0 .. t`` (about 40 ms per
camera for the average sample). That is done per sample on one decoder thread: nothing is cached, a
worker holds no video state between samples, and parallelism is left to the DataLoader workers.
Actions and instructions are a few hundred kB for the whole dataset and are read once.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..normalize import ActionNormalizer
from .robotwin import RoboTwinDataset, prepare_images

EMBODIMENT = "xarm7"  # what scripts/prepare_xarm7.py records with every episode it indexes
ACTION_DIM = 8
ACTIONS_FILE = "actions_10hz.npz"
VIDEO_FILE = "{camera}_square_10fps.mp4"


def episode_actions(q: np.ndarray, gripper_desired: np.ndarray) -> np.ndarray:
    """Rows ``[R, 7]`` / ``[R]`` -> actions ``[R - 1, 8]``: the joints reached one row later, the gripper command now."""
    return np.concatenate([q[1:], gripper_desired[:-1, None]], axis=1).astype(np.float32)


def read_frame(path: str | Path, index: int) -> np.ndarray:
    """Frame ``index`` of a video -> ``(H, W, 3)`` uint8 RGB. The frames before it are decoded but not converted."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        for _ in range(index):
            capture.grab()
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index} of {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class XArm7Dataset(RoboTwinDataset):
    """``RoboTwinDataset`` with xArm7 episodes: same indexing, image preprocessing, normalisation and sample dict."""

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
    ):
        super().__init__(episodes, normalizer, cameras, image_size, num_actions, training, image_aug, center_crop)
        if normalizer.action_dim != ACTION_DIM:
            raise ValueError(f"xArm7 actions are {ACTION_DIM}-D but the norm stats are {normalizer.action_dim}-D")
        self.actions, self.instructions = [], []
        for episode in episodes:
            with np.load(Path(episode["path"]) / ACTIONS_FILE) as data:
                actions = episode_actions(data["q"], data["gripper_desired"])
            if len(actions) != episode["length"] - 1:  # frames are addressed by row: a stale index would shift them
                raise ValueError(f"{episode['path']} has {len(actions) + 1} rows, the index lists {episode['length']}")
            self.actions.append(actions)
            self.instructions.append(Path(episode["instruction"]).read_text().strip())

    def __getitem__(self, index: int) -> dict:
        episode_idx, t = self.locate(index)
        directory = Path(self.episodes[episode_idx]["path"])
        horizon = self.num_actions
        actions = self.actions[episode_idx][t : t + horizon]
        if len(actions) < horizon:
            actions = np.concatenate([actions, np.repeat(actions[-1:], horizon - len(actions), axis=0)])
        frames = [read_frame(directory / VIDEO_FILE.format(camera=camera), t) for camera in self.cameras]
        return {
            "images": prepare_images(frames, self.image_size, self.image_aug, self.center_crop, self.color_jitter),
            "actions": torch.from_numpy(self.normalizer.normalize(actions)),
            "instruction": self.instructions[episode_idx],
        }
