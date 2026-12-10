#!/usr/bin/env python3
"""Stand-in for the policy server: the same wire format, no model. For trying the client and the arm.

    python deploy-xarm/mock_server.py                           # hold: every target is the pose the arm reports
    python deploy-xarm/mock_server.py --episode <episode dir>   # the actions of a recorded demonstration

It answers from two request fields that the real server ignores: ``state`` (measured joint angles and
gripper command) and ``step`` (how far into the episode the observation was taken, in 0.1 s steps).
With ``--episode`` the client therefore replays that demonstration through its whole control path,
whatever the cameras show: the chunk for step ``s`` is ``action[s : s + 50]`` of ``actions_10hz.npz``,
with ``action[k] = [q[k + 1], gripper_desired[k]]`` as in training.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import msgpack
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

sys.dont_write_bytecode = True

from policy_client import decode_arrays  # noqa: E402

CAMERAS = ("left", "wrist")
IMAGE_SHAPE = (448, 448, 3)


class MockPolicy:
    def __init__(self, episode: Path | None = None, horizon: int = 50, latency: float = 0.0):
        self.horizon, self.latency = horizon, latency
        self.demo = None
        if episode is not None:
            with np.load(Path(episode) / "actions_10hz.npz", allow_pickle=True) as data:
                q, gripper = data["q"].astype(np.float64), data["gripper_desired"].astype(np.float64)
            self.demo = np.concatenate([q[1:], gripper[:-1, None]], axis=1)  # [R - 1, 8]
        self.metadata = {
            "model": f"mock: {'replay of ' + str(episode) if episode is not None else 'hold'}",
            "cameras": list(CAMERAS),
            "action_horizon": horizon,
            "action_dim": 8,
        }

    def __call__(self, request: dict) -> dict:
        tick = time.time()
        for camera in CAMERAS:
            image = request["images"][camera]
            if image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
                raise ValueError(f"{camera}: expected uint8 {IMAGE_SHAPE}, got {image.dtype} {image.shape}")
        if not isinstance(request.get("prompt"), str) or not request["prompt"].strip():
            raise ValueError("no prompt")
        if self.demo is None:
            actions = np.tile(np.asarray(request["state"], dtype=np.float64), (self.horizon, 1))
        else:
            # rows at step, step + 1, ...: joints interpolated between rows, the gripper command of the row begun
            at = np.minimum(float(request["step"]) + np.arange(self.horizon), len(self.demo) - 1.0)
            low = np.floor(at).astype(int)
            high = np.minimum(low + 1, len(self.demo) - 1)
            actions = self.demo[low] + (at - low)[:, None] * (self.demo[high] - self.demo[low])
            actions[:, 7] = self.demo[low, 7]
        time.sleep(max(0.0, self.latency - (time.time() - tick)))
        return {"actions": actions.astype(np.float32).tolist(), "seconds": time.time() - tick}


def make_server(policy: MockPolicy, host: str = "127.0.0.1", port: int = 8330):
    """A websocket server answering with ``policy``; ``serve_forever()`` runs it, ``shutdown()`` ends it."""

    def handle(websocket) -> None:
        try:
            websocket.send(msgpack.packb(policy.metadata, use_bin_type=True))
            for message in websocket:
                try:
                    reply = msgpack.packb(policy(decode_arrays(msgpack.unpackb(message, raw=False))), use_bin_type=True)
                except Exception as exc:  # the client raises on a text frame
                    reply = f"Error: {type(exc).__name__}: {exc}"
                websocket.send(reply)
        except ConnectionClosed:
            pass

    return serve(handle, host, port, max_size=None, compression=None, ping_interval=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", type=Path, default=None, help="episode directory with actions_10hz.npz to replay (default: hold)")
    parser.add_argument("--latency", type=float, default=0.9, help="seconds an answer takes, like the model's sampling (default: %(default)s)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8330)
    args = parser.parse_args()
    policy = MockPolicy(args.episode, latency=args.latency)
    if policy.demo is not None:
        print(f"{len(policy.demo)} actions ({len(policy.demo) / 10:.1f} s), first joints {np.round(policy.demo[0, :7], 3).tolist()}")
    with make_server(policy, args.host, args.port) as server:
        print(f"{policy.metadata['model']} | listening on ws://{args.host}:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
