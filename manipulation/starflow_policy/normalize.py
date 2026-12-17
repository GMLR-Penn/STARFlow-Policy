"""Action normalisation for bimanual joint-space actions.

Two stages, applied per action dimension:

1. *Range stage.* Arm joints are mapped to ``[-1, 1]`` with a min/max taken
   over the whole dataset: ``joint_minmax="global"`` uses one scalar pair shared
   by all joint dimensions, ``"per_dim"`` one pair per joint. Gripper dimensions
   are binarised to ``{0, 1}`` at ``gripper_threshold``.
2. *Standardisation stage.* Every dimension is z-scored with the mean / std of
   its stage-1 values.

``unnormalize`` inverts both stages; grippers come back as hard ``{0, 1}``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

STD_FLOOR = 1e-4


class ActionNormalizer:
    def __init__(self, stats: dict):
        self.stats = stats
        self.action_dim = int(stats["action_dim"])
        self.joint_dims = np.asarray(stats["joint_dims"], dtype=np.int64)
        self.gripper_dims = np.asarray(stats["gripper_dims"], dtype=np.int64)
        self.gripper_threshold = float(stats["gripper_threshold"])
        # per-dimension stage-1 affine map: v = raw * scale + offset (identity on gripper dims)
        low = np.asarray(stats["joint_min"], dtype=np.float64)
        high = np.asarray(stats["joint_max"], dtype=np.float64)
        if low.shape != self.joint_dims.shape or high.shape != self.joint_dims.shape:
            raise ValueError("joint_min / joint_max must have one entry per joint dimension")
        span = np.maximum(high - low, 1e-8)
        self.scale = np.ones(self.action_dim, dtype=np.float64)
        self.offset = np.zeros(self.action_dim, dtype=np.float64)
        self.scale[self.joint_dims] = 2.0 / span
        self.offset[self.joint_dims] = -2.0 * low / span - 1.0
        self.mean = np.asarray(stats["mean"], dtype=np.float64)
        self.std = np.maximum(np.asarray(stats["std"], dtype=np.float64), STD_FLOOR)
        self.is_gripper = np.zeros(self.action_dim, dtype=bool)
        self.is_gripper[self.gripper_dims] = True

    @classmethod
    def load(cls, path: str | Path) -> "ActionNormalizer":
        return cls(json.loads(Path(path).read_text()))

    # ---- numpy -------------------------------------------------------------
    def range_stage(self, raw: np.ndarray) -> np.ndarray:
        """Stage 1 only: joints -> [-1, 1], grippers -> {0, 1}."""
        raw = np.asarray(raw, dtype=np.float64)
        out = raw * self.scale + self.offset
        out[..., self.gripper_dims] = raw[..., self.gripper_dims] > self.gripper_threshold
        return out

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        return ((self.range_stage(raw) - self.mean) / self.std).astype(np.float32)

    def unnormalize(self, normed: np.ndarray) -> np.ndarray:
        staged = np.asarray(normed, dtype=np.float64) * self.std + self.mean
        raw = (staged - self.offset) / self.scale
        raw[..., self.gripper_dims] = staged[..., self.gripper_dims] > 0.5
        return raw

    # ---- torch -------------------------------------------------------------
    def unnormalize_torch(self, normed: torch.Tensor) -> torch.Tensor:
        def as_t(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a, dtype=torch.float32, device=normed.device)

        staged = normed.float() * as_t(self.std) + as_t(self.mean)
        raw = (staged - as_t(self.offset)) / as_t(self.scale)
        return torch.where(torch.as_tensor(self.is_gripper, device=normed.device), (staged > 0.5).float(), raw)


class ZScoreNormalizer:
    """Per-dimension z-score of actions and of the robot state, for the context policy (context_model.py).

    ``(x - mean) / (std + 1e-6)`` in float32, which is what nfvla's action space computes; no range stage
    and no gripper threshold. ``stats`` is ``{"actions": {"mean", "std"}, "state": {"mean", "std"}}``,
    optionally wrapped in ``{"norm_stats": ...}`` as nfvla's ``compute_*_norm_stats.py`` write it.
    """

    EPS = 1e-6

    def __init__(self, stats: dict):
        stats = stats.get("norm_stats", stats)
        missing = [key for key in ("actions", "state") if key not in stats]
        if missing:
            raise ValueError(f"normalisation statistics need 'actions' and 'state', missing {missing}")
        self.stats = {key: stats[key] for key in ("actions", "state")}
        self.action_mean, self.action_std = self._mean_std(stats["actions"])
        self.state_mean, self.state_std = self._mean_std(stats["state"])
        self.action_dim, self.state_dim = len(self.action_mean), len(self.state_mean)

    @classmethod
    def _mean_std(cls, entry: dict) -> tuple[np.ndarray, np.ndarray]:
        mean = np.asarray(entry["mean"], dtype=np.float32)
        std = np.asarray(entry["std"], dtype=np.float32) + np.float32(cls.EPS)
        if mean.ndim != 1 or mean.shape != std.shape:
            raise ValueError(f"mean and std must be vectors of one length, got {mean.shape} and {std.shape}")
        return mean, std

    @classmethod
    def load(cls, path: str | Path) -> "ZScoreNormalizer":
        return cls(json.loads(Path(path).read_text()))

    def normalize_actions(self, raw: np.ndarray) -> np.ndarray:
        return (np.asarray(raw, dtype=np.float32) - self.action_mean) / self.action_std

    def unnormalize_actions(self, normalized: np.ndarray) -> np.ndarray:
        return np.asarray(normalized, dtype=np.float32) * self.action_std + self.action_mean

    def normalize_state(self, raw: np.ndarray) -> np.ndarray:
        return (np.asarray(raw, dtype=np.float32) - self.state_mean) / self.state_std
