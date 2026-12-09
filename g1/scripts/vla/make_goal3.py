"""3-point world table for a BC shard: per recorded step (clip, frame) of the reference motion, the virtual head point
(torso_link origin + 0.4 m along the torso z-axis, with the torso orientation), left_wrist_yaw_link and
right_wrist_yaw_link: position + quaternion in the clip's world frame -> 21 floats (see supermimic.vla.goal3).
Written in the shard's ORIGINAL row order as <shard dir>/goal3w_<shard>.pt, so the loader applies the same keep / sort
as for obs / actions.

  python scripts/vla/make_goal3.py --shard data/vla_bc/shard_0_pass0.pt --npz-dir data/npz/bones_seed
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import tyro

BODIES = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
HEAD_OFFSET = np.array([0.0, 0.0, 0.4])  # the torso_link origin sits at the waist: use a head point above it


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """wxyz (..., 4) -> (..., 3, 3)"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def clip_world_points(z) -> np.ndarray:
    """(T, 21): [head_pos, torso_quat, lwrist_pos, lwrist_quat, rwrist_pos, rwrist_quat]."""
    names = [str(n) for n in z["body_names"]]
    pos, quat = z["body_pos_w"].astype(np.float64), z["body_quat_w"].astype(np.float64)
    out = []
    for b in BODIES:
        i = names.index(b)
        p_b = pos[:, i] + (quat_to_mat(quat[:, i]) @ HEAD_OFFSET if b == "torso_link" else 0.0)
        out += [p_b, quat[:, i]]
    return np.concatenate(out, -1).astype(np.float32)


def main(shard: Path, npz_dir: Path = Path("data/npz/bones_seed")) -> None:
    d = torch.load(shard, weights_only=False)
    clip, frame = d["clip"].numpy(), d["frame"].numpy()
    feats = np.zeros((len(clip), 21), np.float32)
    for ci, name in enumerate(d["clips"]):
        m = np.flatnonzero(clip == ci)
        if len(m) == 0:
            continue
        f = clip_world_points(np.load(npz_dir / f"{name}.npz"))
        feats[m] = f[np.minimum(frame[m], len(f) - 1)]
        if ci % 2000 == 0:
            print(f"  {ci}/{len(d['clips'])}", flush=True)
    out = shard.parent / f"goal3w_{shard.stem}.pt"
    torch.save({"goal3w": torch.from_numpy(feats), "bodies": BODIES}, out)
    print(f"saved {out}: {feats.shape}")


if __name__ == "__main__":
    tyro.cli(main)
