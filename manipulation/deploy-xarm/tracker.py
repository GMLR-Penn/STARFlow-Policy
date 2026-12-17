"""From action chunks to the joint command of each control tick. numpy only, no hardware.

``Plan`` puts one chunk on the clock; ``JointTracker`` follows it with bounded speed and
acceleration, inside the joint ranges and above the table.

Timing of a chunk (``scripts/prepare_xarm7.py``): with the observation taken at ``t0`` and rows 0.1 s apart,

    actions[i, :7]   joint angles the arm has reached at   t0 + (i + 1) * dt
    actions[i, 7]    gripper command (1 = open) issued at  t0 + i * dt
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import kinematics

# Joint ranges the teleoperation allowed [deg] (teleop_params.yaml, soft_joint_limits_deg): the hardware
# ranges, with joint 2 kept from leaning back beyond 75 deg and joint 3 within +-130 deg.
SOFT_JOINT_LIMITS_DEG = ((-178, 178), (-75, 110), (-130, 130), (-6, 178), (-178, 178), (-100, 178), (-178, 178))


@dataclass
class Limits:
    max_speed: float = 1.5  # rad/s per joint; the demonstrations: 99.9 % of the 10 Hz steps below 1.47, fastest 2.13
    max_acc: float = 10.0  # rad/s^2 per joint; the teleoperation's own limit on its commands
    floor_z: float | None = 0.0  # table surface in the base frame [m]; None switches the keep-out plane off
    tip_clearance: float = kinematics.TIP_CLEARANCE  # how close to the table the fingertips may get [m]
    q_min: np.ndarray = field(default_factory=lambda: np.radians([low for low, _ in SOFT_JOINT_LIMITS_DEG]))
    q_max: np.ndarray = field(default_factory=lambda: np.radians([high for _, high in SOFT_JOINT_LIMITS_DEG]))

    def clearance(self, q) -> tuple[float, str]:
        """Height of the lowest part of the arm above the keep-out plane [m] (inf without one), and its name."""
        if self.floor_z is None:
            return np.inf, ""
        low, name = kinematics.lowest(q, self.tip_clearance)
        return low - self.floor_z, name


class Plan:
    """One action chunk as a joint trajectory in time and a gripper schedule.

    Without ``steps`` the whole chunk is followed as it is and its last target held: for a chunk that
    takes over from another one while the arm is moving.

    With ``steps`` the arm starts and ends at rest, and does both *along the chunk*: its speed along
    the path rises linearly from zero over ``ramp`` seconds, the chunk is followed at full speed up to
    step ``steps``, and the speed falls to zero over another ``ramp`` seconds, which carries the arm
    ``ramp / 2`` further into the chunk. The chunk describes an arm in motion; starting it at full
    speed from rest, or stopping dead on one of its targets, would mean catching up and overshooting.
    """

    def __init__(self, actions: np.ndarray, t0: float, dt: float, start: np.ndarray, steps: int | None = None, ramp: float = 0.0):
        """``start``: where the arm was at ``t0``."""
        actions = np.asarray(actions, dtype=np.float64)
        self.horizon = len(actions)
        self.knots = np.concatenate([np.asarray(start, dtype=np.float64)[None], actions[:, :7]])  # at chunk time i * dt
        self.gripper = actions[:, 7] > 0.5
        self.t0, self.dt = float(t0), float(dt)
        whole = self.horizon * self.dt
        self.ramp = 0.0 if steps is None else float(ramp)
        # chunk time at which the slow-down begins; one that would run past the last target begins earlier and ends on it
        self.leave = whole if steps is None else min(steps * self.dt, whole - self.ramp / 2)
        if self.leave < self.ramp / 2:  # too short for a ramp at each end
            self.ramp, self.leave = 0.0, min(steps * self.dt, whole)
        self.steps = (self.leave + self.ramp / 2) / self.dt  # where the arm comes to rest, in steps of the chunk

    @property
    def end(self) -> float:
        """When the arm is meant to be at rest at the end of the plan."""
        return self.t0 + self.leave + 1.5 * self.ramp

    def _progress(self, t: float) -> tuple[float, float]:
        """Chunk time reached at ``t`` [s past the observation] and the speed along the chunk [fraction of full speed]."""
        u, ramp = t - self.t0, self.ramp
        if u <= 0.0:
            return 0.0, 0.0
        if u < ramp:  # speeding up
            return u * u / (2.0 * ramp), u / ramp
        if u < self.leave + ramp / 2:
            return u - ramp / 2, 1.0
        w = u - self.leave - ramp / 2
        if w < ramp:  # slowing down
            return self.leave + w - w * w / (2.0 * ramp), 1.0 - w / ramp
        return self.leave + ramp / 2, 0.0

    def position(self, t: float) -> float:
        """Where ``t`` falls in the chunk, in steps: 0 at the observation, ``i + 1`` at the target of action ``i``."""
        return min(self._progress(t)[0] / self.dt, float(self.horizon))

    def reference(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Joint angles and velocities at ``t``: linear between the targets."""
        s, rate = self.position(t), self._progress(t)[1]
        i = min(int(s), self.horizon - 1)
        delta = self.knots[i + 1] - self.knots[i]
        return self.knots[i] + (s - i) * delta, delta / self.dt * rate

    def gripper_open(self, t: float) -> bool:
        return bool(self.gripper[min(int(self.position(t)), self.horizon - 1)])


class JointTracker:
    """Joint command that follows a moving reference with bounded speed and acceleration.

    Each tick the command takes the reference's velocity plus a correction that removes the remaining
    position error as fast as the limits allow while still being able to stop on the reference (never
    faster than ``sqrt(2 a |error|)``). On a reference within the limits it is exact; a jump in the
    reference, as between two chunks that disagree, becomes a smooth catch-up instead of a jump of the arm.

    Keep-out plane: a step is refused when the point where the arm would come to rest if it braked now
    lies below the plane and lower than the arm is; the command brakes instead. Moving up or away is
    always possible, so the arm stops just above the table and leaves it again when the reference does.
    """

    def __init__(self, q, limits: Limits):
        self.limits = limits
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.v = np.zeros(7)
        self.blocked = ""  # the part of the arm the keep-out plane is holding back in this tick, if any

    def update(self, reference: np.ndarray, velocity: np.ndarray, dt: float) -> np.ndarray:
        lim = self.limits
        reference = np.clip(reference, lim.q_min, lim.q_max)
        error = reference - velocity * dt - self.q  # where the command stood against the reference one tick ago
        size = np.abs(error)
        catch_up = np.sign(error) * np.minimum(size / dt, np.sqrt(lim.max_acc * size))  # sqrt(2 * (a / 2) * |e|)
        v = np.clip(velocity + catch_up, -lim.max_speed, lim.max_speed)
        v = self.v + np.clip(v - self.v, -lim.max_acc * dt, lim.max_acc * dt)
        q = np.clip(self.q + v * dt, lim.q_min, lim.q_max)
        v = (q - self.q) / dt
        if lim.floor_z is not None:
            rest = np.clip(q + v * np.abs(v) / (2.0 * lim.max_acc), lim.q_min, lim.q_max)
            low, name = lim.clearance(rest)
            if low < 0.0 and low < lim.clearance(self.q)[0]:
                self.blocked = name
                return self.brake(dt)
        self.blocked = ""
        self.q, self.v = q, v
        return q

    def brake(self, dt: float) -> np.ndarray:
        """Slow down at the acceleration limit, whatever the reference does."""
        lim = self.limits
        v = self.v - np.clip(self.v, -lim.max_acc * dt, lim.max_acc * dt)
        q = np.clip(self.q + v * dt, lim.q_min, lim.q_max)
        self.q, self.v = q, (q - self.q) / dt
        return q

    @property
    def stopped(self) -> bool:
        return bool(np.abs(self.v).max() < 1e-4)


def check_chunk(actions: np.ndarray, limits: Limits) -> list[str]:
    """What the guards will do to a chunk, in words (empty when it lies within every limit)."""
    notes = []
    joints = np.asarray(actions, dtype=np.float64)[:, :7]
    outside = np.maximum(limits.q_min - joints, joints - limits.q_max).max(axis=0)
    for j in np.flatnonzero(outside > 0):
        notes.append(f"joint {j + 1} leaves its range by {np.degrees(outside[j]):.1f} deg (clipped)")
    if limits.floor_z is not None:
        lows = [limits.clearance(q) for q in joints]
        worst = int(np.argmin([low for low, _ in lows]))
        if lows[worst][0] < 0.0:
            notes.append(f"{lows[worst][1]} {-1000 * lows[worst][0]:.0f} mm below the keep-out plane at step {worst} (held above it)")
    return notes
