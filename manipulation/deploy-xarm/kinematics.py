"""xArm7 forward kinematics and the table keep-out check of the teleoperation. numpy only.

The joint frames are those of ``xarm_description`` (``xarm7_default_kinematics.yaml``); on the 264
demonstrations ``forward`` reproduces the recorded flange pose (``ee_pos`` / ``ee_quat``) to 0.004 mm.
The body points are ``FLOOR_POINTS`` of the teleop package, the ones its resolver kept above the table
while the demonstrations were recorded.
"""

from __future__ import annotations

import math

import numpy as np

# joint i + 1 in the frame of joint i: translation [m], then a rotation about x [rad], then the joint angle about z
JOINT_ORIGINS = (
    ((0.0, 0.0, 0.267), 0.0),
    ((0.0, 0.0, 0.0), -math.pi / 2),
    ((0.0, -0.293, 0.0), math.pi / 2),
    ((0.0525, 0.0, 0.0), math.pi / 2),
    ((0.0775, -0.3425, 0.0), math.pi / 2),
    ((0.0, 0.0, 0.0), math.pi / 2),
    ((0.076, 0.097, 0.0), -math.pi / 2),
)
TCP_OFFSET = 0.172  # fingertips beyond the flange, along the flange's z axis [m]

# Gap kept between the fingertips and the table [m]. The teleoperation used 5 mm, as a limit on how
# fast its commands approached the plane; the measured fingertips came closer than that in a quarter
# of the demonstrations (0.9 % of the rows, by up to 7 mm). Here the plane is a hard stop, so the default
# is no extra gap: all but 2 of the 41,424 recorded rows lie above it.
TIP_CLEARANCE = 0.0
# (name, joint frame, offset along that frame's z [m], sphere radius [m], disc radius [m]).
# The disc is the open fingers: they reach lower the more the tool is tilted. The fingertip sphere's
# radius is that gap.
BODY_POINTS = (
    ("joint 3", 2, 0.0, 0.090, 0.0),
    ("elbow", 3, 0.0, 0.090, 0.0),
    ("wrist", 5, 0.0, 0.070, 0.0),
    ("gripper body", 6, 0.06, 0.055, 0.0),
    ("fingertips", 6, TCP_OFFSET, None, 0.045),
)


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


_TRANSLATIONS = [np.array(xyz) for xyz, _ in JOINT_ORIGINS]
_ROLLS = [_rot_x(roll) for _, roll in JOINT_ORIGINS]


def forward(q) -> tuple[np.ndarray, np.ndarray]:
    """Joint angles ``[7]`` (rad) -> origins of the seven joint frames ``[7, 3]`` and their rotations ``[7, 3, 3]``.

    Base frame ``link_base`` (x forward, y left, z up, origin on the mounting plane). The last frame
    is the flange (``link_eef``).
    """
    position, rotation = np.zeros(3), np.eye(3)
    positions, rotations = np.empty((7, 3)), np.empty((7, 3, 3))
    for i in range(7):
        position = position + rotation @ _TRANSLATIONS[i]
        c, s = math.cos(q[i]), math.sin(q[i])
        rotation = rotation @ _ROLLS[i] @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        positions[i], rotations[i] = position, rotation
    return positions, rotations


def fingertip(q) -> np.ndarray:
    """Position of the point between the fingertips [m]."""
    positions, rotations = forward(q)
    return positions[6] + rotations[6][:, 2] * TCP_OFFSET


def lowest(q, tip_clearance: float = TIP_CLEARANCE) -> tuple[float, str]:
    """Height above the base plane of the lowest part of the arm [m], and which part it is.

    Radii are subtracted, so 0 means "touching a table at z = 0" for every part; for the fingertips
    it means ``tip_clearance`` above it.
    """
    positions, rotations = forward(q)
    best, name = math.inf, ""
    for point, frame, offset, radius, disc in BODY_POINTS:
        z_axis = rotations[frame][:, 2]
        tilt = math.sqrt(max(0.0, 1.0 - z_axis[2] ** 2))
        low = positions[frame][2] + z_axis[2] * offset - (tip_clearance if radius is None else radius) - disc * tilt
        if low < best:
            best, name = low, point
    return best, name


def path_clearance(waypoints, tip_clearance: float = TIP_CLEARANCE, step: float = 0.05) -> float:
    """Smallest ``lowest`` along a joint-space polyline, sampled every ``step`` rad of the largest joint travel."""
    low = math.inf
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        samples = max(1, math.ceil(float(np.abs(b - a).max()) / step))
        for s in np.linspace(0.0, 1.0, samples + 1):
            low = min(low, lowest(a + s * (b - a), tip_clearance)[0])
    return low


def plan_joint_path(q_start, q_goal, floor_z: float, tip_clearance: float = TIP_CLEARANCE, margin: float = 0.02):
    """Joint-space move from ``q_start`` to ``q_goal`` that stays clear of the table.

    A joint move interpolates every joint linearly; from a low or folded posture that can sweep the
    forearm or the fingers through the table. Returns ``(via, clearance, name)``: the configurations to
    pass through first (none for the direct move), the smallest clearance on the way [m] and a label,
    or ``None`` when no candidate keeps the arm at least as clear as ``min(margin, where it is now)``.
    (``plan_joint_path`` of the teleop package.)
    """
    q0, q1 = np.asarray(q_start, dtype=float), np.asarray(q_goal, dtype=float)
    need = min(margin, lowest(q0, tip_clearance)[0] - floor_z) - 0.003

    def first(joints):  # these joints go to their goal first
        q = q0.copy()
        q[joints] = q1[joints]
        return q

    def last(joints):  # these joints stay where they are until the others have arrived
        q = q1.copy()
        q[joints] = q0[joints]
        return q

    # joint indices: 1 = shoulder pitch, 3 = elbow, 5 = wrist pitch
    candidates = [
        ("direct", []),
        ("shoulder first", [first([1])]),
        ("shoulder and elbow first", [first([1, 3])]),
        ("shoulder, elbow and wrist first", [first([1, 3, 5])]),
        ("shoulder last", [last([1])]),
        ("elbow first", [first([3])]),
    ]
    for name, via in candidates:
        clearance = path_clearance([q0, *via, q1], tip_clearance) - floor_z
        if clearance >= need:
            return via, clearance, name
    return None
