"""The two cameras of the xArm7 dataset, live, as the 448 x 448 images the policy was trained on.

    left    ZED 2i, rectified left view at 1280 x 720: columns 180 ... 900 at full height, scaled to 448 x 448
    wrist   GoPro in webcam mode (1920 x 1080, wide): the whole frame scaled to 448 x 252, black bars of
            98 px above and below

These are the steps of ``teleop/make_square_videos.py`` (dataset: ``meta/video_formats.json``); the
policy server then applies the centre crop and the resize of ``StarFlowPolicy.predict``. The crop only
fits the camera position of the recordings: ``check_cameras.py`` draws a training frame over a live one.

Each camera runs on its own threads and keeps its newest frame; ``read()`` returns it together with the
``time.monotonic()`` at which it was ready here. For the ZED that is the clock of the dataset's rows.
A wrist picture is ready about 0.16 s after it was taken (0.07 - 0.09 s from the camera to this
computer, measured on the recordings, and 0.07 s in the decoder), so with the arm in motion the wrist
image shows a slightly earlier moment than the left one; the dataset paired them within 17 ms.
"""

from __future__ import annotations

import json
import re
import shutil
import site
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

SQUARE = 448
LEFT_SIZE = (1280, 720)  # width, height of the ZED left view
LEFT_CROP = (180, 0, 720)  # x0, y0, side: the workspace window in that view
WRIST_INNER = (448, 252)  # width, height of the whole 16:9 wrist frame inside the square


class CameraError(RuntimeError):
    pass


def left_square(bgr: np.ndarray) -> np.ndarray:
    """ZED left view ``[720, 1280, 3]`` BGR -> ``[448, 448, 3]`` RGB."""
    if bgr.shape[:2] != (LEFT_SIZE[1], LEFT_SIZE[0]):
        raise CameraError(f"the workspace crop is defined on a {LEFT_SIZE[0]} x {LEFT_SIZE[1]} left view, got {bgr.shape[1]} x {bgr.shape[0]}")
    x0, y0, side = LEFT_CROP
    crop = bgr[y0 : y0 + side, x0 : x0 + side]
    return cv2.cvtColor(cv2.resize(crop, (SQUARE, SQUARE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def wrist_square(bgr: np.ndarray) -> np.ndarray:
    """Whole 16:9 wrist frame, BGR -> ``[448, 448, 3]`` RGB with black bars above and below."""
    width, height = WRIST_INNER
    if bgr.shape[:2] != (height, width):
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SQUARE, SQUARE, 3), np.uint8)
    top = (SQUARE - height) // 2
    canvas[top : top + height] = bgr[:, :, ::-1]
    return canvas


class _Latest:
    """The newest frame of a camera and when it arrived."""

    def __init__(self, name: str):
        self.name = name
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self.count = 0

    def put(self, frame: np.ndarray, t: float) -> None:
        with self._lock:
            self._frame, self._t = frame, t
            self.count += 1

    def get(self, max_age: float) -> tuple[np.ndarray, float]:
        with self._lock:
            frame, t = self._frame, self._t
        if frame is None:
            raise CameraError(f"{self.name} camera: no picture yet")
        age = time.monotonic() - t
        if age > max_age:
            raise CameraError(f"{self.name} camera: the newest picture is {age:.1f} s old")
        return frame, t

    def stats(self) -> tuple[int, float]:
        """How many pictures have arrived, and when the newest did."""
        with self._lock:
            return self.count, self._t



def _import_pyzed():
    try:
        import pyzed.sl as sl
    except ImportError:
        # The ZED SDK installs its Python API into the per-user site-packages of the system
        # interpreter; an env started with PYTHONNOUSERSITE=1 does not see it. Appended last, so it
        # shadows nothing of the env.
        user_site = site.getusersitepackages()
        if user_site in sys.path:
            raise
        sys.path.append(user_site)
        import pyzed.sl as sl
    return sl

# Zed

ZED_OPEN_ATTEMPTS = 3  # 1 of 35 opens on 2026-11-16 failed (sensor module not detected); one two minutes later worked
ZED_REOPEN_WAIT = 3.0  # s. The SDK restarts the camera after a failed open; it is back on the bus within about a second
_USB3_SPEEDS = ("5000", "10000", "20000")


def _zed_usb_speed() -> str | None:
    """Speed in Mbps of the ZED's video device as the USB bus shows it, or None when it is not there."""
    try:
        for device in Path("/sys/bus/usb/devices").iterdir():
            try:
                if (device / "idVendor").read_text().strip() != "2b03" or "HID" in (device / "product").read_text():
                    continue
                return (device / "speed").read_text().strip()
            except OSError:
                continue
    except OSError:
        pass
    return None


def _zed_usb_hint(speed: str | None) -> str:
    """What the USB bus shows for the ZED: at USB 2 speed it enumerates, but the SDK cannot open it."""
    if speed is None:
        return "No ZED found on USB: check the cable."
    if speed not in _USB3_SPEEDS:
        return f"It is connected at USB 2 speed ({speed} Mbps) and needs USB 3: re-plug it firmly."
    return "It is on a USB 3 link; is another program using it (teleop node, ZED Explorer)? If not, unplug it and plug it in again."


class ZedLeft:
    """Rectified left view of the ZED 2i at 1280 x 720, 30 fps: the stream the dataset's left videos were cut from."""

    name = "left"

    def __init__(self, serial: int | None = None, fps: int = 30):
        self.serial, self.fps = serial, fps
        self._latest = _Latest(self.name)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._zed = None

    def start(self) -> None:
        try:
            sl = _import_pyzed()
        except ImportError as exc:
            raise CameraError(f"the ZED Python API (pyzed) is not importable: {exc}") from exc
        init = sl.InitParameters(
            camera_resolution=sl.RESOLUTION.HD720, camera_fps=self.fps, depth_mode=sl.DEPTH_MODE.NONE, sdk_verbose=0
        )
        if self.serial is not None:
            init.set_from_serial_number(int(self.serial))
        for attempt in range(1, ZED_OPEN_ATTEMPTS + 1):
            zed = sl.Camera()
            status = zed.open(init)
            if status == sl.ERROR_CODE.SUCCESS:
                break
            zed.close()
            if attempt < ZED_OPEN_ATTEMPTS:
                time.sleep(ZED_REOPEN_WAIT)
            speed = _zed_usb_speed()
            if attempt == ZED_OPEN_ATTEMPTS or speed not in _USB3_SPEEDS:  # a missing or USB 2 camera needs a hand, not another try
                tries = f", {attempt} attempts" if attempt > 1 else ""
                raise CameraError(f"cannot open the ZED ({status}{tries}). {_zed_usb_hint(speed)}")
            print(f"the ZED did not open ({status}); trying again ({attempt + 1} of {ZED_OPEN_ATTEMPTS})", flush=True)
        self._sl, self._zed = sl, zed
        self._thread = threading.Thread(target=self._loop, name="zed_left", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while self._latest.count < 5:  # the first frames after opening are still settling their exposure
            if time.monotonic() > deadline:
                self.close()
                raise CameraError("the ZED opened but delivers no pictures")
            time.sleep(0.02)

    def _loop(self) -> None:
        sl, zed = self._sl, self._zed
        runtime, image = sl.RuntimeParameters(), sl.Mat()
        while not self._stop.is_set():
            if zed.grab(runtime) != sl.ERROR_CODE.SUCCESS:
                time.sleep(0.005)  # frames simply stop arriving; read() reports how old the last one is
                continue
            t = time.monotonic()
            zed.retrieve_image(image, sl.VIEW.LEFT)
            self._latest.put(np.ascontiguousarray(image.get_data()[:, :, :3]), t)  # BGRA, reused by the SDK -> own BGR copy

    def read(self, max_age: float = 0.5) -> tuple[np.ndarray, float]:
        frame, t = self._latest.get(max_age)
        return left_square(frame), t

    def stats(self) -> tuple[int, float]:
        return self._latest.stats()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._zed is not None:
            self._zed.close()
            self._zed = None


# GoPro

GOPRO_RESOLUTIONS = {1080: 12, 720: 7}  # HERO10, webcam interface version 4
GOPRO_FIELDS_OF_VIEW = {"wide": 0, "narrow": 2, "superview": 3, "linear": 4}
GOPRO_STREAM_PORT = 8554  # the camera always sends here
_WEBCAM_STREAMING = 2  # "status" of /gopro/webcam/status while it sends pictures


def find_gopro_ip() -> str | None:
    """Address of a GoPro connected by USB, or None.

    Over USB the camera is a network card: the host gets 172.2x.1yz.5n and the camera is 172.2x.1yz.51.
    """
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"inet (172\.2\d\.1\d\d)\.5\d/", out)
    return f"{match.group(1)}.51" if match else None


class GoProWrist:
    """The wrist GoPro in webcam mode, as it was recorded for tasks 3 - 5.

    The camera sends H.264 in MPEG-TS to UDP port 8554 of this computer. One thread receives the
    packets and hands them to an ``ffmpeg`` process, which decodes and scales with the settings of the
    recordings' post-processing (``scale=448:252:flags=area``); another reads the decoded frames. With
    ``control`` a supervisor switches webcam mode on over the camera's HTTP interface and restarts it
    when the stream stops arriving (cable re-plugged, camera rebooted); it also asks the camera for its
    battery level now and then (``battery``).
    """

    name = "wrist"
    RESTART_AFTER_S = 3.0  # silence after which the supervisor restarts the stream
    RETRY_EVERY_S = 5.0  # pause between attempts to (re)start it
    NEW_STREAM_GAP_S = 1.0  # silence that marks a new camera session: the decoder starts afresh
    BATTERY_EVERY_S = 30.0  # pause between two readings of the battery level

    def __init__(self, ip: str = "auto", resolution: int = 1080, fov: str = "wide", port: int = GOPRO_STREAM_PORT, control: bool = True):
        if resolution not in GOPRO_RESOLUTIONS or fov not in GOPRO_FIELDS_OF_VIEW:
            raise ValueError(f"resolution in {sorted(GOPRO_RESOLUTIONS)}, field of view in {sorted(GOPRO_FIELDS_OF_VIEW)}")
        self.ip_setting, self.resolution, self.fov, self.port, self.control = ip, resolution, fov, port, control
        self.ip: str | None = None
        self.problem = ""  # the last thing that went wrong with the camera, for error messages
        self.battery: dict | None = None  # {"percent", "charging"} as last read; None before that, or when the camera did not answer
        self._latest = _Latest(self.name)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._sock: socket.socket | None = None
        self._decoder: subprocess.Popen | None = None
        self._last_packet = 0.0
        self._fresh_stream = False  # set by the supervisor when it has (re)started the camera's stream

    # camera commands

    def _http(self, path: str, timeout: float = 5.0) -> dict:
        with urllib.request.urlopen(f"http://{self.ip}:8080/{path}", timeout=timeout) as reply:
            body = reply.read().decode("utf-8", "replace")
        try:
            return json.loads(body) if body.strip() else {}
        except json.JSONDecodeError:
            return {"raw": body}

    def _webcam_on(self) -> bool:
        self.ip = find_gopro_ip() if self.ip_setting == "auto" else self.ip_setting
        if self.ip is None:
            self.problem = (
                "no GoPro found on USB. It shows up as a network card with an address 172.2x.1xx.5x: "
                "check the cable and that the camera is on."
            )
            return False
        try:
            if int(self._http("gopro/webcam/status").get("status", -1)) == _WEBCAM_STREAMING:
                self._http("gopro/webcam/stop")  # left on by another session, possibly with other settings
                time.sleep(0.5)
            answer = self._http(f"gopro/webcam/start?res={GOPRO_RESOLUTIONS[self.resolution]}&fov={GOPRO_FIELDS_OF_VIEW[self.fov]}")
        except (OSError, urllib.error.URLError, ValueError) as exc:
            self.problem = f"the camera at {self.ip} does not answer ({exc})."
            return False
        if answer.get("status") != _WEBCAM_STREAMING or answer.get("error", 0) != 0:
            self.problem = f"the camera at {self.ip} did not start webcam mode: {json.dumps(answer)}."
            return False
        return True

    def _read_battery(self) -> None:
        """Status 70 of the camera's state is the battery level in percent, 2 its bars (4: charging), 1 whether there is one."""
        try:
            status = self._http("gopro/camera/state", timeout=2.0)["status"]
            self.battery = {"percent": int(status["70"]), "charging": status.get("2") == 4} if status.get("1", 1) else None
        except (OSError, urllib.error.URLError, KeyError, TypeError, ValueError):
            self.battery = None

    # life cycle 

    def start(self, timeout: float = 20.0) -> None:
        if shutil.which("ffmpeg") is None:
            raise CameraError("wrist camera: ffmpeg is not on the PATH (it decodes the camera's stream)")
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
            sock.bind(("0.0.0.0", self.port))
            sock.settimeout(0.2)
        except OSError as exc:
            raise CameraError(f"wrist camera: cannot listen on UDP port {self.port} ({exc}). Is another program receiving the GoPro (the teleop node)?") from exc
        if self.control and not self._webcam_on():  # listening first, as the stream starts with this; fail now rather than after the timeout
            sock.close()
            raise CameraError(f"wrist camera: {self.problem}")
        self._sock = sock
        self._started = time.monotonic()
        self._spawn(self._receive_loop, "wrist_rx")
        if self.control:
            self._spawn(self._supervise_loop, "wrist_supervisor")
        deadline = time.monotonic() + timeout
        while self._latest.count == 0:
            if time.monotonic() > deadline:
                problem = self.problem or f"no video on UDP port {self.port}."
                self.close()
                raise CameraError(f"wrist camera: {problem}")
            time.sleep(0.05)

    def _spawn(self, target, name: str) -> None:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=3.0)
        self._threads = []
        self._stop_decoder()
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self.control and self.ip is not None:  # back to the camera's normal screen
            for path in ("gopro/webcam/stop", "gopro/webcam/exit"):
                try:
                    self._http(path, timeout=2.0)
                except (OSError, urllib.error.URLError):
                    break
                time.sleep(0.3)

    def read(self, max_age: float = 0.5) -> tuple[np.ndarray, float]:
        try:
            frame, t = self._latest.get(max_age)
        except CameraError as exc:
            raise CameraError(f"{exc} ({self.problem})" if self.problem else str(exc)) from None
        return wrist_square(frame), t

    def stats(self) -> tuple[int, float]:
        return self._latest.stats()

    # decoding

    def _start_decoder(self) -> None:
        width, height = WRIST_INNER
        self._decoder = subprocess.Popen(
            ["ffmpeg", "-v", "error",
             # show every picture as soon as it is complete: no input buffering, no reordering or frame threads
             "-fflags", "+nobuffer+genpts+discardcorrupt", "-flags", "low_delay", "-threads", "1",
             "-probesize", "200000", "-analyzeduration", "0",
             "-f", "mpegts", "-i", "pipe:0", "-map", "0:v:0", "-fps_mode", "passthrough",
             "-vf", f"scale={width}:{height}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=True,  # Ctrl+C in the terminal is the client's stop signal, not the decoder's
        )  # fmt: skip
        self._spawn(lambda decoder=self._decoder: self._frame_loop(decoder), "wrist_decode")

    def _stop_decoder(self) -> None:
        decoder, self._decoder = self._decoder, None
        if decoder is not None:
            decoder.kill()
            decoder.wait()
            try:
                decoder.stdin.close()
            except OSError:
                pass

    def _frame_loop(self, decoder: subprocess.Popen) -> None:
        width, height = WRIST_INNER
        size = width * height * 3
        with decoder.stdout:
            while True:
                buffer = decoder.stdout.read(size)
                if len(buffer) < size:  # the decoder was stopped
                    return
                self._latest.put(np.frombuffer(buffer, np.uint8).reshape(height, width, 3), time.monotonic())

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data = self._sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            now = time.monotonic()
            new_stream = self._fresh_stream or now - self._last_packet > self.NEW_STREAM_GAP_S
            if self._decoder is None or new_stream or self._decoder.poll() is not None:
                self._fresh_stream = False
                self._stop_decoder()
                self._start_decoder()
            self._last_packet = now
            try:
                self._decoder.stdin.write(data)
                self._decoder.stdin.flush()
            except (BrokenPipeError, OSError):
                self._stop_decoder()

    def _supervise_loop(self) -> None:
        """start() switched webcam mode on; switch it on again whenever the stream stops arriving.

        The battery is read here as well, so that one thread only talks to the camera.
        """
        last_attempt = self._started
        next_battery = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            silent = now - max(self._last_packet, last_attempt)
            if silent > self.RESTART_AFTER_S and now - last_attempt > self.RETRY_EVERY_S:
                last_attempt = now
                if self._last_packet:
                    self.problem = "the stream stopped arriving."
                if self._webcam_on():
                    self.problem, self._fresh_stream = "", True
            elif self._last_packet and now >= next_battery:  # not while the stream is still starting
                next_battery = now + self.BATTERY_EVERY_S
                self._read_battery()
            self._stop.wait(0.5)


class FakeCamera:
    """A grey picture that says it is not a camera: to exercise the client against ``mock_server.py`` without one."""

    def __init__(self, name: str):
        self.name = name
        self._picture = np.full((SQUARE, SQUARE, 3), 128, np.uint8)
        for line, (text, scale) in enumerate(((f"no {name} camera", 0.9), ("grey stand-in picture: --fake-cameras", 0.55))):
            (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(self._picture, text, ((SQUARE - width) // 2, 215 + 38 * line), cv2.FONT_HERSHEY_SIMPLEX, scale, (60, 60, 60), 1, cv2.LINE_AA)

    def start(self) -> None:
        pass

    def read(self, max_age: float = 0.5) -> tuple[np.ndarray, float]:
        return self._picture, time.monotonic()

    def stats(self) -> tuple[int, float]:
        now = time.monotonic()
        return int(now * 30), now  # as if 30 pictures arrived per second

    def close(self) -> None:
        pass
