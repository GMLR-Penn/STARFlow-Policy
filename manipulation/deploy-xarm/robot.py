"""The xArm7 and its gripper through the xArm Python SDK (no ROS).

Two ways of moving, as in the teleoperation:

* position mode (controller mode 0): ``move_to`` — the controller plans a slow joint move by itself;
  used to bring the arm to the start pose;
* servo mode (mode 1): ``servo`` — the controller goes to each commanded joint position at once, so
  the caller streams a smooth trajectory (``tracker.JointTracker`` at 100 Hz). This is what the
  ros2_control hardware interface did while the demonstrations were recorded (``set_servo_angle_j``).

``SimArm`` has the same interface without hardware.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable

import numpy as np

READY_POSE = (0.0, -0.592, 0.0, 0.554, 0.0, 1.146, 0.0)  # start pose of every demonstration [rad]
GRIPPER_OPEN, GRIPPER_CLOSED = 850, 0  # xArm gripper positions the teleoperation mapped 1 and 0 to
GRIPPER_SPEED = 3000
GRIPPER_MIN_INTERVAL_S = 0.10  # the gripper stalls mid-stroke on commands faster than ~10 Hz (teleop)


class ArmError(RuntimeError):
    pass


class Stopped(Exception):
    """The operator stopped a move."""


class XArm7:
    def __init__(self, ip: str, log: Callable[[str], None] = print):
        self.ip, self.log = ip, log
        self.arm = None
        self.gripper_open: bool | None = None  # the last command; None until one was given
        self._gripper_wake = threading.Event()
        self._closing = False

    # connection, state 

    def connect(self) -> None:
        from xarm.wrapper import XArmAPI

        self.arm = XArmAPI(self.ip, is_radian=True)
        if not self.arm.connected:
            raise ArmError(f"cannot connect to the arm at {self.ip}")
        if self.arm.axis != 7:
            raise ArmError(f"the arm at {self.ip} has {self.arm.axis} joints, this client is for the xArm7")
        threading.Thread(target=self._gripper_loop, name="gripper", daemon=True).start()

    def describe(self) -> str:
        arm = self.arm
        return (
            f"xArm7 at {self.ip}, firmware {'.'.join(map(str, arm.version_number))}, mode {arm.mode}, state {arm.state}, "
            f"collision sensitivity {arm.collision_sensitivity}, payload {arm.tcp_load[0]:.2f} kg"
            + (f" | {self.fault()}" if self.fault() else "")
        )

    def fault(self) -> str:
        """The controller's error, in words ('' when there is none)."""
        code, (error, _warn) = self.arm.get_err_warn_code()
        if code != 0:
            return f"no answer from the controller (code {code})"
        if not error:
            return ""
        try:
            from xarm.core.config.x_code import ControllerError

            return f"controller error C{error}: {ControllerError(error).title['en']}"
        except Exception:
            return f"controller error C{error}"

    def joints(self) -> np.ndarray:
        """Measured joint angles [rad]: one request, about 1 ms (the pushed status only refreshes at 5 Hz)."""
        code, angles = self.arm.get_servo_angle(is_radian=True)
        if code != 0:
            raise ArmError(f"cannot read the joint angles (code {code})")
        return np.asarray(angles[:7], dtype=np.float64)

    def recover(self) -> None:
        """Clear errors, enable the motors and the gripper, and wait in position mode.

        The sequence of the teleoperation's reset (and of UFactory Studio): clean_error -> clean_warn ->
        motion_enable -> set_mode(0) -> set_state(0).
        """
        arm = self.arm
        arm.clean_error()
        arm.clean_warn()
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(0.3)
        if self.fault():
            raise ArmError(f"the arm still reports an error after clearing it ({self.fault()}): look at it in UFactory Studio")
        codes = [arm.set_gripper_mode(0), arm.set_gripper_enable(True), arm.set_gripper_speed(GRIPPER_SPEED)]
        if any(codes):
            self.log(f"gripper: set-up refused (codes {codes}); is it connected and free of errors?")
        self._servoing = False

    # position mode

    def move_to(self, q, speed: float, should_stop: Callable[[], bool] = lambda: False, timeout: float = 90.0) -> None:
        """Joint move at ``speed`` rad/s, planned by the controller. Raises ``Stopped`` when ``should_stop()`` turns true."""
        target = np.asarray(q, dtype=np.float64)
        code = self.arm.set_servo_angle(angle=[float(v) for v in target], speed=float(speed), mvacc=3.0, is_radian=True, wait=False)
        if code != 0:
            raise ArmError(f"the arm refused the move (code {code}): {self.fault() or 'not ready'}")
        begin = time.monotonic()
        while True:
            time.sleep(0.05)
            if should_stop():
                self.arm.set_state(4)
                raise Stopped
            fault = self.fault()
            if fault:
                raise ArmError(f"the move was interrupted: {fault}")
            short = float(np.abs(self.joints() - target).max())
            if short < 0.003:
                return
            code, state = self.arm.get_state()
            if code == 0 and state != 1 and time.monotonic() - begin > 0.5:  # the controller is no longer moving
                if short < 0.02:
                    return
                raise ArmError(f"the move ended {np.degrees(short):.1f} deg short of its target (controller state {state})")
            if time.monotonic() - begin > timeout:
                self.arm.set_state(4)
                raise ArmError(f"the move did not finish within {timeout:.0f} s; the arm was stopped")

    # servo mode 

    def start_servo(self) -> None:
        arm = self.arm
        if arm.set_mode(1) != 0 or arm.set_state(0) != 0:
            raise ArmError(f"cannot switch to servo mode: {self.fault() or 'not ready'}")
        deadline = time.monotonic() + 3.0
        while arm.mode != 1:  # the mode comes with the pushed status, five times a second
            if time.monotonic() > deadline:
                raise ArmError("the arm did not report servo mode")
            time.sleep(0.02)
        self._servoing = True

    def servo(self, q) -> None:
        """Go to these joint angles now. The caller keeps consecutive commands close together."""
        code = self.arm.set_servo_angle_j([float(v) for v in q], is_radian=True)
        if code != 0:
            raise ArmError(f"the arm stopped accepting commands (code {code}): {self.fault() or 'not ready'}")

    def end_servo(self) -> None:
        """Back to position mode; the arm holds where it is. Harmless when the arm is in an error state."""
        self._servoing = False
        self.arm.set_mode(0)
        self.arm.set_state(0)

    # gripper

    def set_gripper(self, open_: bool) -> None:
        """Open or close; returns at once, the command is sent by the gripper thread."""
        if open_ != self.gripper_open:
            self.gripper_open = open_
            self._gripper_wake.set()

    def _gripper_loop(self) -> None:
        # Own thread: a gripper command is two serial round trips through the controller (about 20 ms)
        # that would otherwise delay a tick of the servo stream.
        sent = refused = None
        while not self._closing:
            self._gripper_wake.wait(0.5)
            self._gripper_wake.clear()
            target = self.gripper_open
            if target is None or target == sent or self._closing:
                continue
            # wait_motion=False: the SDK's default waits for the arm to stand still, which it never does here
            code = self.arm.set_gripper_position(GRIPPER_OPEN if target else GRIPPER_CLOSED, wait=False, wait_motion=False)
            if code == 0:
                sent = target
            else:
                if refused != (target, code):
                    self.log(f"gripper: {'open' if target else 'close'} refused (code {code}), trying again")
                refused = (target, code)
                self._gripper_wake.set()
            time.sleep(GRIPPER_MIN_INTERVAL_S)

    # end 

    def stop(self) -> None:
        self.arm.set_state(4)

    def disconnect(self) -> None:
        self._closing = True
        self._gripper_wake.set()
        if self.arm is not None:
            self.arm.disconnect()


class SimArm:
    """No hardware: the joints follow the servo commands with a lag, like the real arm does."""

    LAG_S = 0.06

    def __init__(self, q=READY_POSE, log: Callable[[str], None] = print):
        self.log = log
        self.gripper_open: bool | None = True
        self._q = np.asarray(q, dtype=np.float64).copy()
        self._target = self._q.copy()
        self._t = time.monotonic()
        self._servoing = False
        self.commands: list[tuple[float, np.ndarray]] = []  # every servo command and when it was given

    def connect(self) -> None:
        pass

    def describe(self) -> str:
        return "simulated arm (no hardware is moved)"

    def fault(self) -> str:
        return ""

    def _advance(self) -> None:
        now = time.monotonic()
        self._q += (1.0 - math.exp(-(now - self._t) / self.LAG_S)) * (self._target - self._q)
        self._t = now

    def joints(self) -> np.ndarray:
        self._advance()
        return self._q.copy()

    def recover(self) -> None:
        self._servoing = False

    def move_to(self, q, speed: float, should_stop: Callable[[], bool] = lambda: False, timeout: float = 90.0) -> None:
        target = np.asarray(q, dtype=np.float64)
        start = self.joints()
        duration = float(np.abs(target - start).max()) / speed
        begin = time.monotonic()
        while True:
            if should_stop():
                raise Stopped
            s = min(1.0, (time.monotonic() - begin) / duration) if duration > 0 else 1.0
            self._q = self._target = start + s * (target - start)
            self._t = time.monotonic()
            if s >= 1.0:
                return
            time.sleep(0.02)

    def start_servo(self) -> None:
        self._servoing = True

    def servo(self, q) -> None:
        if not self._servoing:
            raise ArmError("servo command outside servo mode")
        self._advance()
        self._target = np.asarray(q, dtype=np.float64).copy()
        self.commands.append((time.monotonic(), self._target))

    def end_servo(self) -> None:
        self._servoing = False

    def set_gripper(self, open_: bool) -> None:
        self.gripper_open = open_

    def stop(self) -> None:
        pass

    def disconnect(self) -> None:
        pass
