"""3-point (virtual head, left / right wrist) tracking targets.

World table per reference frame (21-d): [head_pos (3), torso_quat (4), lwrist_pos (3), lwrist_quat (4), rwrist_pos (3),
rwrist_quat (4)] in the clip's world frame (env origin subtracted); the virtual head = torso_link origin + HEAD_OFFSET
along the torso axes (the torso origin sits at the waist). ``goal3w_features`` expresses G such future frames in the
robot's *current* pelvis heading frame (27-d per frame: position + 6D orientation [col0 | col1] per point), so the
targets carry the reference's translation / turning relative to the robot and the robot's own tracking error.
"""

from __future__ import annotations

import torch
from torch import Tensor

from supermimic.kinematics.rotations import heading_quat, quat_apply_inverse, quat_mul, rot6d_from_quat

HEAD_OFFSET = (0.0, 0.0, 0.4)
BODIES = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


def quat_conj(q: Tensor) -> Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def quat_apply(q: Tensor, v: Tensor) -> Tensor:
    return quat_apply_inverse(quat_conj(q), v)


def world_points(pos_w: Tensor, quat_w: Tensor, idx: tuple[int, int, int]) -> Tensor:
    """(..., nbodies, 3|4) body poses -> (..., 21) world table rows; idx = body indices of torso, left wrist, right wrist."""
    out = []
    for j, b in enumerate(idx):
        p, q = pos_w[..., b, :], quat_w[..., b, :]
        if j == 0:
            p = p + quat_apply(q, torch.tensor(HEAD_OFFSET, dtype=p.dtype, device=p.device).expand_as(p))
        out += [p, q]
    return torch.cat(out, -1)


def goal3w_features(root: Tensor, pts: Tensor) -> Tensor:
    """root (B, 7) robot pelvis [pos, quat wxyz] at the current step; pts (B, G, 21) world table rows of the G target
    frames -> (B, G, 27) targets in the robot's current pelvis heading frame."""
    G = pts.shape[1]
    h = heading_quat(root[:, 3:7])[:, None].expand(-1, G, -1)
    hinv = quat_conj(h)
    pel = root[:, None, :3]
    out = []
    for j in range(3):
        p, q = pts[..., 7 * j : 7 * j + 3], pts[..., 7 * j + 3 : 7 * j + 7]
        r6 = rot6d_from_quat(quat_mul(hinv, q))[..., [0, 2, 4, 1, 3, 5]]  # column-major [col0 | col1]
        out += [quat_apply_inverse(h, p - pel), r6]
    return torch.cat(out, -1)
