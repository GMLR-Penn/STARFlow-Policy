"""Live view of a run in the browser: both cameras as the policy sees them, the episode, the joints.

It runs inside the client, because each camera can only be opened by one program, on threads of its
own. It only reads: nothing on the page can command the arm.

    GET /                  the page (viewer.html)
    GET /stream/<camera>   the camera's 448 x 448 picture as motion JPEG
    GET /sent/<camera>     the picture of the newest query as it went to the policy, JPEG
    GET /state             JSON: phase, cameras, the newest query, the running (or last) episode
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from cameras import SQUARE, CameraError

PAGE = Path(__file__).resolve().with_name("viewer.html")
GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)  # the browser closed the connection


def jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], GONE):  # a closed tab is not worth a traceback in the operator's terminal
            super().handle_error(request, client_address)


class Stream:
    """One camera as JPEG frames for any number of browsers. Reads and encodes only while someone watches."""

    def __init__(self, camera, fps: float):
        self.camera, self.period = camera, 1.0 / fps
        self.watchers = 0
        self._frame, self._number, self._published = b"", 0, 0.0
        self._new = threading.Condition()
        self._closing = False
        threading.Thread(target=self._run, name=f"view_{camera.name}", daemon=True).start()

    def _publish(self, frame: bytes) -> None:
        with self._new:
            self._frame, self._number, self._published = frame, self._number + 1, time.monotonic()
            self._new.notify_all()

    def _run(self) -> None:
        shown = None
        while not self._closing:
            if not self.watchers:
                time.sleep(0.1)
                continue
            begin = time.monotonic()
            try:
                image, taken = self.camera.read(max_age=1.0)
            except CameraError as exc:  # a notice instead of a frozen picture
                notice = np.full((SQUARE, SQUARE, 3), 40, np.uint8)
                cv2.putText(notice, "no picture", (150, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2, cv2.LINE_AA)
                cv2.putText(notice, str(exc)[:58], (16, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
                self._publish(jpeg(notice))
                shown = None
                time.sleep(0.5)
                continue
            if taken != shown:
                self._publish(jpeg(image))
                shown = taken
            time.sleep(max(0.0, self.period - (time.monotonic() - begin)))

    def frames(self):
        """Yields each new frame; ends when the viewer closes."""
        seen = -1 if time.monotonic() - self._published < 1.0 else self._number  # start with the frame at hand if it is fresh
        self.watchers += 1
        try:
            while not self._closing:
                with self._new:
                    self._new.wait_for(lambda: self._number != seen or self._closing, timeout=1.0)
                    if self._number == seen:
                        continue
                    seen, frame = self._number, self._frame
                yield frame
        finally:
            self.watchers -= 1

    def close(self) -> None:
        self._closing = True
        with self._new:
            self._new.notify_all()


class Viewer:
    WINDOW = 5.0  # seconds of the past, and of the plan ahead, in the joint plots
    PLOT_HZ = 20.0  # samples per second of the past in the joint plots

    def __init__(self, cameras: dict, inference, cfg, host: str = "127.0.0.1", port: int = 8090, fps: float = 15.0):
        """``inference``: the client's ``Inference`` (instruction, newest query); ``cfg``: its arguments."""
        self.cameras, self.inference, self.cfg = cameras, inference, cfg
        self.phase, self.detail, self.level = "idle", "", "ok"
        self.episode = None  # the EpisodeLog being filled, or the last one
        self._episodes = 0
        self._rates: dict = {}  # camera -> (when, count, pictures per second), for the frame rate
        self._streams = {name: Stream(camera, fps) for name, camera in cameras.items()}
        self._server = Server((host, port), self._handler())
        self.url = f"http://{host}:{self._server.server_address[1]}"

    def start(self) -> None:
        threading.Thread(target=self._server.serve_forever, name="viewer", daemon=True).start()

    def close(self) -> None:
        for stream in self._streams.values():
            stream.close()
        self._server.shutdown()
        self._server.server_close()

    # what the client tells it 

    def show(self, phase: str, detail: str = "", level: str = "ok") -> None:
        """``phase``: idle | preparing | running | ended; ``level`` of an ending: ok | error."""
        self.phase, self.detail, self.level = phase, detail, level

    def watch(self, log) -> None:
        """Follow this episode (an ``EpisodeLog`` the control loop is filling)."""
        self.episode = log
        self._episodes += 1

    # what the page asks for 

    def state(self) -> dict:
        cfg, now = self.cfg, time.monotonic()
        state = {
            "phase": self.phase, "detail": self.detail, "level": self.level,
            "instruction": self.inference.instruction, "mode": cfg.mode, "speed": cfg.speed,
            "simulated": bool(cfg.dry_run or cfg.robot_ip == "sim"), "fake_cameras": list(cfg.fake_cameras),
            "window": self.WINDOW,
            "cameras": {name: self._camera(name, now) for name in self.cameras},
            "sent": None, "episode": None,
        }  # fmt: skip
        query = self.inference.latest
        if query is not None and query.images:
            state["sent"] = {
                "id": f"{self._episodes}-{query.index}", "query": query.index, "age": now - query.t_left,
                "answered": query.t_reply > 0, "seconds": (query.t_reply or now) - query.t_request,
            }  # fmt: skip
        log = self.episode
        if log is not None and log.ticks:
            state["episode"] = self._episode(log, now)
        return state

    def _camera(self, name: str, now: float) -> dict:
        count, taken = self.cameras[name].stats()
        since, before, rate = self._rates.get(name, (now, count, None))
        if now - since >= 1.0:
            since, before, rate = now, count, round((count - before) / (now - since), 1)
        self._rates[name] = (since, before, rate)
        battery = getattr(self.cameras[name], "battery", None)  # the GoPro's: {"percent", "charging"}
        return {"fps": rate, "age": round(max(0.0, now - taken), 3) if count else None, "battery": battery}

    def _episode(self, log, now: float) -> dict:
        ticks = log.ticks  # (t, reference, command, measured, gripper open, held by the keep-out plane); only ever appended to
        last = ticks[len(ticks) - 1]
        running = self.phase == "running"
        at = now if running else last[0]  # the plots stop with the episode
        stride = max(1, round(self.cfg.control_hz / self.PLOT_HZ))
        tail = ticks[len(ticks) - 1 :: -stride][: int(self.WINDOW * self.PLOT_HZ) + 1][::-1]
        command, measured = np.array([tick[2] for tick in tail]), np.array([tick[3] for tick in tail])
        episode = {
            "seconds": round(at - ticks[0][0], 2),
            "gripper_open": bool(last[4]), "gripper_change": None,
            "lag": round(float(np.abs(last[2] - last[3]).max()), 4), "max_lag": round(log.max_lag, 4),
            "floor": bool(last[5]), "floor_seconds": round(log.floor_ticks / self.cfg.control_hz, 1),
            "past": {
                "t": np.round([tick[0] - at for tick in tail], 3).tolist(),
                "command": command.T.round(4).tolist(), "measured": measured.T.round(4).tolist(),
                "gripper": [int(tick[4]) for tick in tail],
            },
            "future": None, "chunk": None,
        }  # fmt: skip
        answered = [query for query in log.queries if query.actions is not None]
        episode["queries"] = len(answered)
        if answered:
            episode["latency"] = round(answered[-1].t_reply - answered[-1].t_request, 3)
        plan = log.plan
        if plan is not None:
            ahead = np.arange(0.0, self.WINDOW + 1e-9, 0.1)
            gripper = [int(plan.gripper_open(at + t)) for t in ahead]
            episode["future"] = {
                "t": ahead.round(2).tolist(),
                "command": np.array([plan.reference(at + t)[0] for t in ahead]).T.round(4).tolist(),
                "gripper": gripper,
            }
            episode["chunk"] = {"position": round(plan.position(at), 2), "steps": round(plan.steps, 2), "horizon": plan.horizon}
            changes = [i for i, value in enumerate(gripper) if value != gripper[0]]
            if changes:
                episode["gripper_change"] = {"open": bool(gripper[changes[0]]), "in": round(float(ahead[changes[0]]), 1)}
        return episode

    def sent(self, name: str) -> bytes | None:
        query = self.inference.latest
        image = query.images.get(name) if query is not None else None
        return None if image is None else jpeg(image, 90)

    # HTTP 

    def _handler(self):
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # the terminal belongs to the operator's prompts
                pass

            def reply(self, content_type: str, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                kind, _, name = path.strip("/").partition("/")
                try:
                    if path == "/":
                        self.reply("text/html; charset=utf-8", PAGE.read_bytes())
                    elif path == "/state":
                        self.reply("application/json", json.dumps(viewer.state()).encode())
                    elif kind == "sent" and name in viewer.cameras and viewer.sent(name) is not None:
                        self.reply("image/jpeg", viewer.sent(name))
                    elif kind == "stream" and name in viewer.cameras:
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        for frame in viewer._streams[name].frames():
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(frame))
                            self.wfile.write(frame)
                            self.wfile.write(b"\r\n")
                    else:
                        self.send_error(404)
                except GONE:
                    pass

        return Handler
