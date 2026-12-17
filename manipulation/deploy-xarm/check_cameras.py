#!/usr/bin/env python3
"""Save what the policy would see right now, next to a frame of the recordings.

    python deploy-xarm/check_cameras.py --reference <episode dir>
    python deploy-xarm/check_cameras.py --only left

Writes one picture with a row per camera: the live 448 x 448 image, the reference episode's frame, and
the live image with the reference's edges drawn in red. Things that do not move (table edge, arm base,
background; for the wrist camera the fingers and the mount) must lie under their red outlines: the
workspace crop is fixed in the image, so a camera that was moved shows the policy a shifted scene.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True

from cameras import CameraError, GoProWrist, ZedLeft  # noqa: E402


def reference_frame(episode: Path, camera: str, index: int) -> np.ndarray:
    """Frame ``index`` of the episode's square video, RGB."""
    path = episode / f"{camera}_square_10fps.mp4"
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"cannot read frame {index} of {path}")
    return frame[:, :, ::-1]


def label(image: np.ndarray, text: str) -> np.ndarray:
    image = np.ascontiguousarray(image)
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(image, (0, 0), (width + 12, height + 12), (0, 0, 0), -1)
    cv2.putText(image, text, (6, height + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=None, help="episode directory with left_square_10fps.mp4 / wrist_square_10fps.mp4")
    parser.add_argument("--frame", type=int, default=0, help="frame of the reference videos (default: the first, arm at the start pose)")
    parser.add_argument("--only", choices=["left", "wrist"], default=None, help="check one camera only")
    parser.add_argument("--out", type=Path, default=Path("camera_check.png"))
    parser.add_argument("--gopro-ip", default="auto")
    parser.add_argument("--zed-serial", type=int, default=None)
    args = parser.parse_args()

    rows = []
    for camera in (ZedLeft(args.zed_serial), GoProWrist(args.gopro_ip)):
        if args.only not in (None, camera.name):
            continue
        try:
            camera.start()
            time.sleep(1.0)  # exposure settles; count what arrives meanwhile
            before = camera.stats()[0]
            time.sleep(2.0)
            live, taken = camera.read()
            print(f"{camera.name}: {(camera.stats()[0] - before) / 2.0:.1f} pictures per second, newest {1000 * (time.monotonic() - taken):.0f} ms old")
        except CameraError as exc:
            raise SystemExit(f"error: {exc}") from None
        finally:
            camera.close()
        tiles = [label(live, f"{camera.name}: live")]
        if args.reference is not None:
            reference = reference_frame(args.reference, camera.name, args.frame)
            edges = cv2.Canny(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), 60, 150) > 0
            overlay = live.copy()
            overlay[edges] = (255, 0, 0)
            tiles += [label(reference, f"{args.reference.name} frame {args.frame}"), label(overlay, "live + reference edges")]
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(args.out), np.vstack(rows)[:, :, ::-1])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
