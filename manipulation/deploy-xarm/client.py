#!/usr/bin/env python3
"""Run a starflow-policy checkpoint on the xArm7: live cameras -> policy server (websocket) -> arm.

    python deploy-xarm/client.py --instruction "put the blue cube on the cabinet"
    python deploy-xarm/client.py --instruction "..." --dry-run        # real cameras and server, simulated arm
    python deploy-xarm/client.py --instruction "..." --mode async     # keep moving while the policy computes

One query = the two 448 x 448 camera images and the instruction; the answer is a chunk of 50 absolute
joint targets [q1 .. q7 rad, gripper 1 = open / 0 = closed], one per 0.1 s (see ``tracker.py`` for
the timing). The arm is driven at 100 Hz in servo mode along the chunk, with bounded joint speed and
acceleration, inside the teleoperation's joint ranges and above the table (``tracker.JointTracker``).

``--mode sync`` (default): observe, wait for the chunk with the arm at rest, follow it up to action
``--exec-steps`` (speeding up and slowing down along the chunk, ``--ramp``), observe again. Every
picture shows a resting arm, and a slow server only makes the pauses longer.

``--mode async``: the next query starts as soon as the last one is answered, and the arm keeps moving
meanwhile. A chunk is placed at the time its pictures were taken, so the part that has gone by when
the answer arrives is skipped. Continuous motion; consecutive chunks are separate samples of the policy
and may disagree where one takes over from the other, which the tracker turns into a smooth catch-up.

Ctrl+C ends an episode (the arm brakes and holds) or stops the move to the start pose. Keep the
emergency stop of the control box within reach.
"""

from __future__ import annotations

import argparse
import json
import random
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True

import kinematics  # noqa: E402
from cameras import CameraError, FakeCamera, GoProWrist, ZedLeft  # noqa: E402
from policy_client import PolicyClient, PolicyError  # noqa: E402
from robot import READY_POSE, ArmError, SimArm, Stopped, XArm7  # noqa: E402
from tracker import JointTracker, Limits, Plan, check_chunk  # noqa: E402
from viewer import Viewer  # noqa: E402

DT = 0.1  # the dataset's row spacing: consecutive actions of a chunk are this far apart [s]
CAMERAS = ("left", "wrist")  # config.cameras of the xArm7 checkpoints
ACTION_DIM = 8
READY_TOLERANCE = 0.01  # rad: closer than this to the start pose counts as being there
ZERO = np.zeros(7)


class Interrupt:
    """While active, Ctrl+C only raises a flag: the control loop sees it at its next tick and brakes."""

    def __enter__(self) -> "Interrupt":
        self.flag = False
        self._previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def _handle(self, *_) -> None:
        self.flag = True

    def __exit__(self, *_) -> None:
        signal.signal(signal.SIGINT, self._previous)


@dataclass
class Query:
    index: int
    seed: int
    command: np.ndarray  # joint command when the query was sent [7]
    t_request: float
    step: float = 0.0  # where in the episode the left picture was taken, in chunk steps
    t_left: float = 0.0  # arrival times of the two pictures (time.monotonic)
    t_wrist: float = 0.0
    t_reply: float = 0.0
    t0: float = 0.0  # where its chunk was placed in time
    images: dict = field(default_factory=dict)
    actions: np.ndarray | None = None
    server: dict = field(default_factory=dict)  # whatever else the server said (timing, likelihood, ...)
    error: Exception | None = None


class Inference:
    """Takes the pictures and asks the policy, one query at a time, on its own thread."""

    def __init__(self, policy: PolicyClient, cameras: dict, instruction: str):
        self.policy, self.cameras, self.instruction = policy, cameras, instruction
        self.busy = False
        self.latest: Query | None = None  # the newest query whose pictures have been taken
        self._job: tuple[Query, dict] | None = None
        self._done: Query | None = None
        self._wake = threading.Event()
        self._closing = False
        threading.Thread(target=self._run, name="inference", daemon=True).start()

    def request(self, query: Query, step_at, **extra) -> None:
        """Start a query. ``step_at(t)``: the episode step at time ``t``; ``extra`` goes to the server as it is."""
        self.busy = True
        self._job = (query, step_at, extra)
        self._wake.set()

    def poll(self) -> Query | None:
        """The finished query, once."""
        query, self._done = self._done, None
        if query is not None:
            self.busy = False
        return query

    def drain(self, timeout: float = 90.0) -> None:
        """Wait for a query still in flight, so its answer is not taken for the next episode's first one."""
        deadline = time.monotonic() + timeout
        while self.busy and self.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)

    def close(self) -> None:
        self._closing = True
        self._wake.set()

    def _run(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._closing:
                return
            query, step_at, extra = self._job
            try:
                query.images["left"], query.t_left = self.cameras["left"].read()
                query.images["wrist"], query.t_wrist = self.cameras["wrist"].read()
                query.step = step_at(query.t_left)
                self.latest = query
                reply = self.policy.infer(query.images, self.instruction, query.seed, step=query.step, **extra)
                query.actions = reply.pop("actions")
                query.server = {k: v for k, v in reply.items() if isinstance(v, (int, float, str, bool))}
                if query.actions.shape[1] != ACTION_DIM:
                    raise PolicyError(f"expected {ACTION_DIM}-D actions [7 joints, gripper], got {query.actions.shape[1]}-D")
            except (CameraError, PolicyError) as exc:
                query.error = exc
            query.t_reply = time.monotonic()
            self._done = query


class InProcessLoad:
    """Stand-in for a model computing in this process (``--inprocess-load``): CPU work while a query is in flight.

    Python runs one thread at a time, so a model loaded here would take turns with the control loop
    instead of computing beside it, as the server process does. This shows what that does to the
    commands. ``hold_ms`` is how long each piece of the work keeps the interpreter to itself: 0 is
    interpreted code, which gives way within 5 ms of being asked (``sys.getswitchinterval``); above 0
    it is one call into compiled code of that length, like an extension that does not release the lock.

    It works only while ``on``: ``run_episode`` sets that for the episode and clears it before braking,
    so the stop itself is not slowed down (the piece in progress still finishes).
    """

    def __init__(self, inference: Inference, hold_ms: float):
        self.inference, self.on = inference, False
        self._closing = False
        self._count = 0  # range(count) is summed in hold_ms
        if hold_ms > 0:
            self._count = max(1, int(1_000_000 * hold_ms / 1000.0 / min(self._seconds(1_000_000) for _ in range(3))))
        threading.Thread(target=self._run, name="in-process load", daemon=True).start()

    @staticmethod
    def _seconds(count: int) -> float:
        begin = time.perf_counter()
        sum(range(count))
        return time.perf_counter() - begin

    def close(self) -> None:
        self._closing = True

    def _run(self) -> None:
        while not self._closing:
            if not (self.on and self.inference.busy):
                time.sleep(0.001)
            elif self._count:
                sum(range(self._count))  # nothing else in this process runs until it returns
            else:
                x = 0
                for _ in range(20_000):  # about a millisecond
                    x += 1


class EpisodeLog:
    """What happened in an episode, written when it is over: ``episode.npz``, ``meta.json``, ``obs/*.jpg``."""

    def __init__(self):
        self.ticks: list[tuple] = []
        self.queries: list[Query] = []
        self.plan: Plan | None = None  # the chunk being followed
        self.floor_ticks = 0
        self.max_lag = 0.0

    def tick(self, t, reference, command, measured, gripper_open, blocked) -> None:
        self.ticks.append((t, reference.copy(), command.copy(), measured, gripper_open, blocked))
        self.floor_ticks += blocked
        self.max_lag = max(self.max_lag, float(np.abs(command - measured).max()))

    def save(self, directory: Path, meta: dict) -> None:
        (directory / "obs").mkdir(parents=True, exist_ok=True)
        t, reference, command, measured, gripper, blocked = zip(*self.ticks) if self.ticks else ([], [], [], [], [], [])
        answered = [q for q in self.queries if q.actions is not None]
        np.savez_compressed(
            directory / "episode.npz",
            # control ticks; t on the clock of time.monotonic()
            t=np.asarray(t), q_reference=np.asarray(reference), q_command=np.asarray(command), q_measured=np.asarray(measured),
            gripper_open=np.asarray(gripper, dtype=bool), floor_hold=np.asarray(blocked, dtype=bool),
            # answered queries
            query_seed=np.asarray([q.seed for q in answered]), query_step=np.asarray([q.step for q in answered]),
            query_t_request=np.asarray([q.t_request for q in answered]), query_t_left=np.asarray([q.t_left for q in answered]),
            query_t_wrist=np.asarray([q.t_wrist for q in answered]), query_t_reply=np.asarray([q.t_reply for q in answered]),
            query_t0=np.asarray([q.t0 for q in answered]), query_actions=np.asarray([q.actions for q in answered]),
        )  # fmt: skip
        for q in self.queries:
            for name, image in q.images.items():
                cv2.imwrite(str(directory / "obs" / f"{q.index:03d}_{name}.jpg"), image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta["queries"] = [{"index": q.index, "seed": q.seed, "seconds": round(q.t_reply - q.t_request, 3), **q.server} for q in answered]
        (directory / "meta.json").write_text(json.dumps(meta, indent=1))


def gripper_summary(plan: Plan, now: float) -> str:
    """'open', 'closed', or where in the remaining steps of the plan the command changes."""
    first = min(int(plan.position(now)), plan.horizon - 1)
    ahead = plan.gripper[first : max(first + 1, int(np.ceil(plan.steps)))]
    words = {True: "open", False: "closed"}
    changes = np.flatnonzero(ahead[1:] != ahead[:-1])
    if not len(changes):
        return words[bool(ahead[0])]
    return f"{words[bool(ahead[0])]} -> {words[bool(ahead[changes[0] + 1])]} at step {first + changes[0] + 1}"


def run_episode(
    arm, inference: Inference, limits: Limits, cfg, seed: int, interrupt: Interrupt, say=print, log: EpisodeLog | None = None,
    load: InProcessLoad | None = None,
) -> tuple[str, EpisodeLog]:  # fmt: skip
    """One episode, from the arm at rest until something ends it. Returns why it ended and its log.

    ``log``: filled while the episode runs (the live view reads it); a new one by default.
    ``load``: switched on for the episode, off before the arm brakes.
    """
    period = 1.0 / cfg.control_hz
    dt = DT / cfg.speed
    log = EpisodeLog() if log is None else log
    measured = arm.joints()
    tracker = JointTracker(measured, limits)
    plan: Plan | None = None
    offset = 0.0  # the episode step at which the current plan's observation was taken
    settled_at = lagging_since = None
    floor_said = -1e9  # when the keep-out plane was last mentioned
    reason = ""
    try:
        arm.start_servo()
        if load is not None:
            load.on = True
        start = last = next_tick = time.monotonic()
        while not reason:
            now = time.monotonic()

            # a finished query becomes the plan
            query = inference.poll()
            if query is not None:
                log.queries.append(query)
                if query.error is not None:
                    reason = f"query {query.index} failed: {query.error}"
                    break
                # The chunk starts at its observation. If the arm has been at rest since then (always in
                # sync mode), "now" is as good an observation time and nothing of the chunk is lost.
                moving = cfg.mode == "async" and plan is not None and query.t_left < plan.end
                query.t0 = query.t_left if moving else now
                origin = query.command if moving else tracker.q.copy()
                first_gap = float(np.abs(query.actions[0, :7] - origin).max())
                plan = log.plan = Plan(query.actions, query.t0, dt, origin, steps=cfg.exec_steps if cfg.mode == "sync" else None, ramp=cfg.ramp)
                offset = query.step
                notes = check_chunk(query.actions[: int(np.ceil(plan.steps))], limits)
                if plan.position(now) >= plan.steps:
                    notes.append("answer came after the whole chunk had gone by")
                server = f" (server {query.server['seconds']:.2f} s)" if isinstance(query.server.get("seconds"), float) else ""
                say(
                    f"  query {query.index:2d}: {query.t_reply - query.t_request:.2f} s{server} | steps {plan.position(now):.1f} - "
                    f"{plan.steps:.1f} of its chunk | first target {first_gap:.3f} rad from the arm | gripper {gripper_summary(plan, now)}"
                    + "".join(f"\n            ! {note}" for note in notes)
                )

            # ask for the next chunk
            if not inference.busy:
                if plan is None or cfg.mode == "async":
                    due = True
                else:  # sync: the chunk's steps are done and the arm has stood still for `settle` seconds
                    done = now >= plan.end and tracker.stopped
                    settled_at = (settled_at or now) if done else None
                    due = done and now - settled_at >= cfg.settle
                if due:
                    settled_at = None
                    index = len(log.queries)
                    query = Query(index, seed * 1000 + index, tracker.q.copy(), now)
                    state = [*map(float, measured), 1.0 if arm.gripper_open in (True, None) else 0.0]
                    step_at = (lambda t: 0.0) if plan is None else (lambda t, plan=plan, offset=offset: offset + plan.position(t))
                    inference.request(query, step_at, state=state, t=now - start)

            # this tick's command
            elapsed = min(max(now - last, 0.2 * period), 2.0 * period)  # a late tick is not made up for in one jump
            last = now
            reference, velocity = plan.reference(now) if plan is not None else (tracker.q, ZERO)
            command = tracker.update(reference, velocity, elapsed)
            arm.servo(command)
            if plan is not None:
                arm.set_gripper(plan.gripper_open(now))
            measured = arm.joints()
            log.tick(now, reference, command, measured, bool(arm.gripper_open), bool(tracker.blocked))

            # what ends the episode, what is worth a line
            if tracker.blocked and now - floor_said > 2.0:
                floor_said = now
                say(f"            ! holding the {tracker.blocked} above the keep-out plane")
            lagging = float(np.abs(command - measured).max()) > cfg.max_lag
            lagging_since = (lagging_since or now) if lagging else None
            if lagging and now - lagging_since > 0.3:
                reason = f"the arm is more than {cfg.max_lag} rad behind its commands: {arm.fault() or 'is it blocked?'}"
            elif interrupt.flag:
                reason = "stopped by the operator"
            elif now - start > cfg.max_seconds:
                reason = f"time limit of {cfg.max_seconds:.0f} s"

            next_tick += period
            pause = next_tick - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            else:
                next_tick = time.monotonic()
    except ArmError as exc:
        reason = str(exc)
    finally:
        if load is not None:
            load.on = False
        try:  # come to rest at the acceleration limit, then hold in position mode
            while not tracker.stopped:
                arm.servo(tracker.brake(period))
                time.sleep(period)
        except ArmError:
            pass
        arm.end_servo()
    return reason, log


def go_ready(arm, ready: np.ndarray, limits: Limits, speed: float, interrupt: Interrupt, say=print) -> None:
    """Clear errors, open the gripper and bring the arm to the start pose, clear of the table."""
    arm.recover()
    arm.set_gripper(True)
    q = arm.joints()
    if np.abs(q - ready).max() < READY_TOLERANCE:
        return
    via = []
    if limits.floor_z is not None:
        path = kinematics.plan_joint_path(q, ready, limits.floor_z, limits.tip_clearance)
        if path is None:
            raise ArmError(
                "from this posture no joint move to the start pose stays clear of the table: "
                "lift the arm by hand first (UFactory Studio, manual mode)"
            )
        via, clearance, name = path
        if via:
            say(f"  going {name}, {1000 * clearance:.0f} mm clear of the table")
    for target in [*via, ready]:
        arm.move_to(target, speed, lambda: interrupt.flag)


def ask(prompt: str) -> str | None:
    """The operator's answer, None for 'quit' (q, Ctrl+C, Ctrl+D)."""
    try:
        answer = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return None if answer.lower() in ("q", "quit", "exit") else answer


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instruction", required=True, help="the task, in the wording of the demonstrations")
    parser.add_argument("--server", default="ws://127.0.0.1:8330", help="policy server (default: %(default)s)")
    parser.add_argument("--wait", type=float, default=0.0, help="seconds to keep trying while the server is not up yet")
    parser.add_argument("--robot-ip", default="192.168.1.223", help="the arm's control box; 'sim' = no arm at all")
    parser.add_argument("--dry-run", action="store_true",
                        help="real cameras and server, but the commands go to a simulated arm that starts where the real one stands")
    parser.add_argument("--fake-cameras", nargs="*", choices=CAMERAS, default=None, metavar="CAMERA",
                        help="grey pictures instead of these cameras (left, wrist; both when none is named), which are then not opened. "
                             "Only for mock_server.py, which does not look at the pictures")
    parser.add_argument("--inprocess-load", type=float, default=None, metavar="MS",
                        help="for comparison only: while a query is in flight, compute in this process as a model loaded here would, "
                             "in pieces that keep Python's interpreter for MS milliseconds each (0: ordinary Python code; at most 50). "
                             "The commands then come late and, in --mode async, the arm stutters (see the README)")

    group = parser.add_argument_group("execution")
    group.add_argument("--mode", choices=["sync", "async"], default="sync", help="see above (default: %(default)s)")
    group.add_argument("--exec-steps", type=int, default=25, help="sync: actions executed per query (default: %(default)s of the chunk's 50)")
    group.add_argument("--ramp", type=float, default=0.3,
                       help="sync: seconds over which the arm speeds up at the start of a chunk and slows down at its end (default: %(default)s)")
    group.add_argument("--settle", type=float, default=0.3,
                       help="sync: seconds the arm then stands still before the next pictures are taken (default: %(default)s; "
                            "the wrist picture is about 0.16 s old when it is read, and the arm trails its commands)")
    group.add_argument("--speed", type=float, default=1.0, help="fraction of the demonstrations' speed; below 1 stretches every step")
    group.add_argument("--max-seconds", type=float, default=60.0, help="time limit of an episode (default: %(default)s)")
    group.add_argument("--seed", type=int, default=None, help="seed of the first episode (query q of an episode uses seed * 1000 + q); default: random")

    group = parser.add_argument_group("limits")
    group.add_argument("--max-joint-speed", type=float, default=1.5, help="rad/s (default: %(default)s; the demonstrations' fastest 0.1 s step: 2.1)")
    group.add_argument("--max-joint-acc", type=float, default=10.0, help="rad/s^2 (default: %(default)s, the teleoperation's limit)")
    group.add_argument("--floor-z", type=float, default=0.0, help="height of the table surface in the arm's base frame [m] (default: %(default)s)")
    group.add_argument("--tip-clearance", type=float, default=kinematics.TIP_CLEARANCE, help="gap kept between fingertips and table [m] (default: %(default)s)")
    group.add_argument("--no-floor", action="store_true", help="switch the keep-out plane off")
    group.add_argument("--max-lag", type=float, default=0.35, help="end the episode when the arm is this far behind its commands [rad]")

    group = parser.add_argument_group("hardware")
    group.add_argument("--control-hz", type=float, default=100.0, help="servo commands per second (default: %(default)s)")
    group.add_argument("--ready-pose", type=float, nargs=7, default=list(READY_POSE), metavar="RAD", help="start pose of an episode")
    group.add_argument("--ready-speed", type=float, default=0.3, help="joint speed of the move to the start pose [rad/s]")
    group.add_argument("--gopro-ip", default="auto", help="address of the wrist camera (default: found on USB)")
    group.add_argument("--zed-serial", type=int, default=None, help="serial number of the ZED, if several are connected")

    parser.add_argument("--log-dir", type=Path, default=Path(__file__).resolve().parent / "logs",
                        help="one folder per episode: commands, measured joints, queries, the pictures sent")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--view-port", type=int, default=8090,
                        help="live view in the browser: both cameras, the episode, the joints (default: %(default)s; 0 = off)")
    parser.add_argument("--view-host", default="127.0.0.1",
                        help="address the live view listens on (default: this computer only; 0.0.0.0 = the whole network)")
    cfg = parser.parse_args(argv)
    if cfg.speed <= 0 or cfg.exec_steps < 1 or cfg.ramp < 0:
        parser.error("--speed must be positive, --exec-steps at least 1 and --ramp not negative")
    if cfg.inprocess_load is not None and not 0 <= cfg.inprocess_load <= 50:
        parser.error("--inprocess-load takes 0 to 50 ms (Ctrl+C is only seen between two pieces)")
    # the cameras replaced by grey pictures: none without the flag, all with the bare flag
    cfg.fake_cameras = [] if cfg.fake_cameras is None else sorted(set(cfg.fake_cameras)) or list(CAMERAS)
    return cfg


def main(argv=None) -> None:
    cfg = parse_args(argv)
    limits = Limits(
        max_speed=cfg.max_joint_speed, max_acc=cfg.max_joint_acc,
        floor_z=None if cfg.no_floor else cfg.floor_z, tip_clearance=cfg.tip_clearance,
    )  # fmt: skip
    ready = np.asarray(cfg.ready_pose, dtype=np.float64)
    simulated = cfg.dry_run or cfg.robot_ip == "sim"
    policy = arm = inference = load = view = None
    cameras: dict = {}
    try:
        policy = PolicyClient(cfg.server, wait=cfg.wait)
        print(f"policy server {policy.url}: {policy.meta}")
        served = policy.meta.get("cameras")
        if served is not None and sorted(served) != sorted(CAMERAS):
            raise PolicyError(f"the server's checkpoint uses the cameras {served}, this client provides {list(CAMERAS)}")
        if policy.meta.get("action_dim", ACTION_DIM) != ACTION_DIM:
            raise PolicyError(f"the server's checkpoint has {policy.meta['action_dim']}-D actions, the xArm7 needs {ACTION_DIM}")

        real = {"left": lambda: ZedLeft(cfg.zed_serial), "wrist": lambda: GoProWrist(cfg.gopro_ip)}
        for name in CAMERAS:
            camera = FakeCamera(name) if name in cfg.fake_cameras else real[name]()
            try:
                camera.start()
            except CameraError as exc:
                raise CameraError(f"{exc}\n       (a run against mock_server.py does not need it: --fake-cameras {name})") from None
            cameras[name] = camera
        described = {"left": "ZED left view", "wrist": "wrist GoPro"}
        print("cameras: " + ", ".join(
            f"{described[name]} " + ("is a GREY PICTURE, the camera is not opened" if name in cfg.fake_cameras else "is streaming") for name in CAMERAS
        ))

        standing = ready  # where a simulated arm starts
        if cfg.robot_ip == "sim":
            arm = SimArm(ready)
        else:
            arm = XArm7(cfg.robot_ip)
            arm.connect()
            print(f"arm: {arm.describe()}")
            if cfg.dry_run:
                standing = arm.joints()
                arm.disconnect()
                arm = SimArm(standing)
        if simulated:
            print("arm: SIMULATED - commands go to a model of the arm, nothing moves")
        inference = Inference(policy, cameras, cfg.instruction)
        if cfg.inprocess_load is not None:
            load = InProcessLoad(inference, cfg.inprocess_load)
            pieces = f"pieces of {cfg.inprocess_load:g} ms" if cfg.inprocess_load > 0 else "ordinary Python code"
            print(f"in-process load: ON ({pieces}) - in an episode the commands come late while a query is in flight")
        if cfg.view_port:
            try:
                view = Viewer(cameras, inference, cfg, cfg.view_host, cfg.view_port)
                view.start()
                print(f"live view: {view.url}")
            except OSError as exc:  # a run does not depend on being watched
                print(f"live view: cannot listen on {cfg.view_host}:{cfg.view_port} ({exc}); pick another --view-port")

        prepared = simulated
        episode_seed = cfg.seed if cfg.seed is not None else random.randrange(10000)
        while True:
            if cfg.dry_run:
                arm = SimArm(standing)  # every dry run starts where the real arm stands
            away = float(np.abs(arm.joints() - ready).max())
            if not prepared or (away > READY_TOLERANCE and not cfg.dry_run):
                where = "it is at the start pose" if away <= READY_TOLERANCE else f"THE ARM MOVES to the start pose, {np.degrees(away):.0f} deg away"
                if ask(f"\n[Enter] prepare the arm: enable it, open the gripper ({where})   q: quit > ") is None:
                    break
                with Interrupt() as interrupt:
                    try:
                        if view is not None:
                            view.show("preparing")
                        go_ready(arm, ready, limits, cfg.ready_speed, interrupt)
                    except Stopped:
                        print("  stopped.")
                        continue
                    except ArmError as exc:
                        print(f"  {exc}")
                        continue
                    finally:
                        if view is not None:
                            view.show("idle")
                prepared = True

            answer = ask(f'[Enter] run "{inference.instruction}" ({cfg.mode}, Ctrl+C ends it)   other text: new instruction   q: quit > ')
            if answer is None:
                break
            if answer:
                inference.instruction = answer
                continue
            if not simulated and arm.fault():
                print(f"  {arm.fault()}")
                prepared = False
                continue

            started = time.strftime("%Y%m%d_%H%M%S")
            print(f"episode {started}, seed {episode_seed}")
            log = EpisodeLog()
            if view is not None:
                view.watch(log)
                view.show("running")
            with Interrupt() as interrupt:
                reason, log = run_episode(arm, inference, limits, cfg, episode_seed, interrupt, log=log, load=load)
            if view is not None:
                view.show("ended", reason, "ok" if reason.startswith(("time limit", "stopped by the operator")) else "error")
            inference.drain()
            answered = [q for q in log.queries if q.actions is not None]
            seconds = log.ticks[-1][0] - log.ticks[0][0] if log.ticks else 0.0
            print(f"ended after {seconds:.1f} s: {reason}")
            if answered:
                latency = [q.t_reply - q.t_request for q in answered]
                gaps = np.diff([tick[0] for tick in log.ticks]) * 1000.0
                print(
                    f"  {len(answered)} queries, {np.mean(latency):.2f} s each (slowest {max(latency):.2f} s) | arm at most "
                    f"{log.max_lag:.3f} rad behind its commands"
                    + (f" | commands {np.median(gaps):.1f} ms apart, at most {gaps.max():.1f} ms" if len(gaps) else "")
                    + (f" | held above the keep-out plane for {log.floor_ticks / cfg.control_hz:.1f} s" if log.floor_ticks else "")
                )
            if not cfg.no_log:
                directory = cfg.log_dir / f"episode_{started}"
                log.save(directory, {
                    "instruction": inference.instruction, "seed": episode_seed, "ended": reason, "seconds": seconds,
                    "server": policy.meta, "simulated_arm": simulated, "fake_cameras": cfg.fake_cameras,
                    "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(cfg).items()},
                })  # fmt: skip
                print(f"  log: {directory}")
            episode_seed += 1
    except (PolicyError, CameraError, ArmError) as exc:
        raise SystemExit(f"error: {exc}") from None
    except KeyboardInterrupt:
        print()
    finally:
        if view is not None:
            view.close()
        if load is not None:
            load.close()
        if inference is not None:
            inference.close()
        for camera in cameras.values():
            camera.close()
        if policy is not None:
            policy.close()
        if arm is not None:
            arm.disconnect()


if __name__ == "__main__":
    main()
