"""Side-by-side MuJoCo videos of G1 trajectories (reference clip and policy rollouts), one panel per trajectory."""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

# SuperMimic's scene builder is a script of the checkout under thirdparty/ (a git submodule of this repository)
_SUPERMIMIC_SCRIPTS = Path(__file__).resolve().parents[3] / "thirdparty" / "SuperMimic-Repro-Sim2Real" / "scripts"
if not (_SUPERMIMIC_SCRIPTS / "render_video.py").is_file():
    raise ModuleNotFoundError(f"{_SUPERMIMIC_SCRIPTS / 'render_video.py'} not found: run `git submodule update --init --recursive`")
sys.path.insert(0, str(_SUPERMIMIC_SCRIPTS))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_video import build_scene  # noqa: E402, F401  (SuperMimic's scene builder, re-exported)

BLUE = (0.35, 0.60, 1.00, 1.0)


def ref_qpos(npz_dir: Path, name: str) -> np.ndarray:
    """Reference clip as MuJoCo qpos (T, 7 + 29): root position, root quaternion, joint positions."""
    z = np.load(npz_dir / f"{name}.npz")
    if "root_pos_w" in z:
        root_p, root_q = z["root_pos_w"], z["root_quat_w"]
    else:
        root_p, root_q = z["body_pos_w"][:, 0], z["body_quat_w"][:, 0]
    return np.concatenate([root_p, root_q, z["joint_pos"]], -1).astype(np.float64)


def _tint(scn, model, rgba):
    for g in range(scn.ngeom):
        geom = scn.geoms[g]
        if geom.objtype == int(mujoco.mjtObj.mjOBJ_GEOM) and model.geom_bodyid[geom.objid] != 0:
            geom.rgba[:] = rgba
            geom.matid = -1


def render(panels: list[dict], model, path: Path, w: int, h: int, stride: int = 2, first_step: int = 0) -> None:
    """panels: dicts with "q" (T, 36) qpos at 50 Hz, "label", optional "rgba" (tint), "fall" (step, -1 = none), "text"."""
    renderer = mujoco.Renderer(model, height=h, width=w)
    datas = [mujoco.MjData(model) for _ in panels]
    cams = [mujoco.MjvCamera() for _ in panels]
    for cam in cams:
        cam.type, cam.azimuth, cam.elevation, cam.distance = mujoco.mjtCamera.mjCAMERA_FREE, 150.0, -12.0, 3.0
    look = [None] * len(panels)
    font = ImageFont.load_default(size=max(12, h // 28))
    small = ImageFont.load_default(size=max(10, h // 36))
    T = max(len(p["q"]) for p in panels)
    with imageio.get_writer(path, fps=50 / stride, codec="libx264", quality=7, macro_block_size=8,
                            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]) as wr:
        for t in range(0, T, stride):
            tiles = []
            for k, (p, d, cam) in enumerate(zip(panels, datas, cams)):
                q = p["q"]
                d.qpos[:] = q[min(t, len(q) - 1)]
                mujoco.mj_kinematics(model, d)
                target = d.qpos[:3].copy()
                target[2] = 0.8
                look[k] = target if look[k] is None else 0.8 * look[k] + 0.2 * target
                cam.lookat[:] = look[k]
                renderer.update_scene(d, camera=cam)
                if p.get("rgba") is not None:
                    _tint(renderer.scene, model, p["rgba"])
                img = Image.fromarray(renderer.render())
                dr = ImageDraw.Draw(img)
                dr.text((10, 8), p["label"], fill=(20, 20, 20), font=font)
                fell = p.get("fall", -1)
                step = first_step + t
                dr.text((10, 8 + font.size + 4), f"t = {step / 50:.2f} s" + ("   FELL" if 0 <= fell <= step else ""), fill=(60, 60, 60), font=small)
                lines = textwrap.wrap(p.get("text", ""), width=max(20, w // (small.size // 2 + 1)))[:3]
                for j, line in enumerate(lines):
                    dr.text((10, h - 8 - (len(lines) - j) * (small.size + 2)), line, fill=(60, 60, 60), font=small)
                tiles.append(np.asarray(img))
            wr.append_data(np.concatenate(tiles, axis=1))
    renderer.close()
