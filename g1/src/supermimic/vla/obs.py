"""The tracker's policy observation: a term-major flattened history [A_t0 .. A_t(H-1), B_t0 .., ...] (oldest first)
of the terms in OBS_TERMS, 93-d per frame: joint pos - q0 (29), joint vel (29), IMU gyro (3), gravity (3), previous
action (29). The first 64 dims of a frame are the proprio state without the previous action."""

from __future__ import annotations

import torch

from supermimic.world_model.heads import OBS_TERMS

STATE_DIM = 64


def newest_frame_index(history: int) -> torch.Tensor:
    """Columns of the newest frame in the flattened history."""
    cols, off = [], 0
    for _, d in OBS_TERMS:
        cols.append(torch.arange(off + (history - 1) * d, off + history * d))
        off += history * d
    return torch.cat(cols)


def unflatten_history(flat: torch.Tensor, history: int) -> torch.Tensor:
    """(N, H * 93) flattened history -> (N, H, 93), oldest first."""
    n, parts, off = flat.shape[0], [], 0
    for _, d in OBS_TERMS:
        parts.append(flat[:, off : off + history * d].reshape(n, history, d))
        off += history * d
    return torch.cat(parts, -1)
