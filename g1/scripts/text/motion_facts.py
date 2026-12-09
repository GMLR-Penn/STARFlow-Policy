"""Kinematic facts of a motion clip (and of each annotated text segment) for grounded detailed captions.

Everything is computed from the retargeted G1 reference (50 Hz npz): pelvis trajectory in the heading frame at the
segment start (forward / leftward displacement, path length, speed), heading change (+ = turn left / counter-clockwise
seen from above), pelvis height (crouch / jump), torso lean, foot contacts (steps, leading foot, airborne phases, raised
foot), hands (height vs. the head, reach, which hand moves more). Left / right are the person's own left / right.

Output: a JSON list with, per clip, the human descriptions, the facts and the rounded natural-language observations of
the whole clip and of every segment (clips with more than 12 segments also get windows of 8 segments).

  python scripts/text/motion_facts.py --out data/text/facts_0.json --part 0 --parts 16
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro

FPS = 50.0
MAX_SEGMENTS = 12  # clips with more segments are captioned in windows
WINDOW = 8


def yaw_of(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def contacts(foot_z: np.ndarray, foot_v: np.ndarray, ground: float) -> np.ndarray:
    return (foot_z < ground + 0.05) & (foot_v < 0.35)


def segment_facts(d: dict, a: int, b: int, ground: float, stand_h: float) -> dict:
    """Facts of frames a..b (inclusive start, exclusive end)."""
    P, Q = d["pos"], d["quat"]
    pel, tq = P[a:b, d["i_pel"]], Q[a:b, d["i_torso"]]
    yaw0 = yaw_of(Q[a, d["i_pel"]])
    c, s = np.cos(-yaw0), np.sin(-yaw0)
    rel = pel[:, :2] - pel[0, :2]
    fwd, left = c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]
    step_xy = np.linalg.norm(np.diff(pel[:, :2], axis=0), axis=1)
    path = float(step_xy.sum())
    dur = (b - a) / FPS
    speed = step_xy * FPS
    dyaw = np.unwrap(yaw_of(Q[a:b, d["i_pel"]]))
    turn = float(np.degrees(dyaw[-1] - dyaw[0]))
    R = rotmat(tq)
    up = R[..., :, 2]  # torso z axis in the world
    hR = np.stack([np.cos(dyaw), np.sin(dyaw)], -1)  # heading direction per frame
    lean_fwd = np.degrees(np.arcsin(np.clip((up[:, :2] * hR).sum(-1), -1, 1)))  # + = leaning forward
    side = np.stack([-np.sin(dyaw), np.cos(dyaw)], -1)
    lean_left = np.degrees(np.arcsin(np.clip((up[:, :2] * side).sum(-1), -1, 1)))
    feet = {}
    for nm, i in (("left", d["i_lf"]), ("right", d["i_rf"])):
        z = P[a:b, i, 2]
        v = np.r_[0.0, np.linalg.norm(np.diff(P[a:b, i], axis=0), axis=1) * FPS]
        cflag = contacts(z, v, ground)
        touch = np.flatnonzero(cflag[1:] & ~cflag[:-1]) + 1
        feet[nm] = {"z": z, "contact": cflag, "touchdowns": touch}
    both_off = ~feet["left"]["contact"] & ~feet["right"]["contact"]
    phases, k = [], 0  # airborne phases (both feet off the ground) longer than 0.08 s
    for f in np.r_[both_off, False]:
        if f:
            k += 1
        elif k:
            phases.append(k / FPS)
            k = 0
    phases = [p for p in phases if p >= 0.08]
    # stepping-off foot = the foot that lifts off first once the body starts travelling (smoothed pelvis speed > 0.25 m/s),
    # so small in-place weight shifts before the walk do not count
    first_step = None
    if len(speed) > 5 and path > 0.15:
        sm = np.convolve(speed, np.ones(10) / 10, mode="same")
        moving = np.flatnonzero(sm > 0.25)
        if len(moving):
            t0 = max(int(moving[0]) - int(0.4 * FPS), 0)
            lo = [(int(np.flatnonzero(~feet[nm]["contact"][t0 + 1:] & feet[nm]["contact"][t0:-1])[0]) if (~feet[nm]["contact"][t0 + 1:] & feet[nm]["contact"][t0:-1]).any() else 1 << 30, nm)
                  for nm in ("left", "right")]
            if min(lo)[0] < (1 << 30):
                first_step = min(lo)[1]
    head_z = P[a:b, d["i_torso"], 2] + 0.4 * up[:, 2]
    hands = {}
    for nm, i in (("left", d["i_lh"]), ("right", d["i_rh"])):
        hp = P[a:b, i]
        relh = hp[:, :2] - pel[:, :2]
        reach_fwd = (relh * hR).sum(-1)
        reach_side = (relh * side).sum(-1) * (1 if nm == "left" else -1)  # + = outward
        lp = np.linalg.norm(np.diff(hp - P[a:b, d["i_pel"]], axis=0), axis=1).sum()
        hands[nm] = {"max_height_m": round(float(hp[:, 2].max() - ground), 2), "start_height_m": round(float(hp[0, 2] - ground), 2),
                     "end_height_m": round(float(hp[-1, 2] - ground), 2),
                     "above_head_s": round(float((hp[:, 2] > head_z + 0.05).sum() / FPS), 2),
                     "max_forward_reach_m": round(float(reach_fwd.max()), 2), "max_side_reach_m": round(float(reach_side.max()), 2),
                     "movement_m": round(float(lp), 2)}
    raised = {nm: round(float(feet[nm]["z"].max() - ground), 2) for nm in feet}
    h = pel[:, 2]
    hz = h - ground
    lying = (up[:, 2] < 0.5) & (hz < 0.5)
    low = ~lying & (hz < 0.5)
    crouch = ~lying & ~low & (hz < 0.62)
    posture = {"upright": round(float((~lying & ~low & ~crouch).mean()), 2), "crouching": round(float(crouch.mean()), 2),
               "low_sitting_kneeling_or_deep_squat": round(float(low.mean()), 2), "lying": round(float(lying.mean()), 2)}
    out = {"posture_fraction": posture,
        "start_s": round(a / FPS, 2), "end_s": round(b / FPS, 2), "duration_s": round(dur, 2),
        "displacement_forward_m": round(float(fwd[-1]), 2), "displacement_left_m": round(float(left[-1]), 2),
        "path_length_m": round(path, 2), "mean_speed_mps": round(path / max(dur, 1e-6), 2),
        "max_speed_mps": round(float(np.percentile(speed, 95)) if len(speed) else 0.0, 2),
        "heading_change_deg": round(turn), "turn_direction": "left" if turn > 20 else "right" if turn < -20 else "none",
        "pelvis_height_min_m": round(float(h.min() - ground), 2), "pelvis_height_max_m": round(float(h.max() - ground), 2),
        "typical_pelvis_height_m": round(stand_h, 2), "lowest_below_typical_m": round(float(stand_h - (h.min() - ground)), 2),
        "torso_lean_forward_deg_max": max(0, round(float(lean_fwd.max()))), "torso_lean_back_deg_max": max(0, round(float(-lean_fwd.min()))),
        "torso_lean_side_deg_max": round(float(np.abs(lean_left).max())),
        "touchdowns_left_foot": int(len(feet["left"]["touchdowns"])), "touchdowns_right_foot": int(len(feet["right"]["touchdowns"])),
        "first_stepping_foot": first_step,
        "airborne_phases": len(phases), "max_airtime_s": round(max(phases), 2) if phases else 0.0,
        "foot_max_height_m": raised, "hands": hands,
        "more_active_hand": max(hands, key=lambda k: hands[k]["movement_m"]) if max(v["movement_m"] for v in hands.values()) > 0.3 else "neither",
    }
    return out


def clip_facts(npz_dir: Path, name: str, segments: list) -> dict:
    z = np.load(npz_dir / f"{name}.npz")
    bn = [str(x) for x in z["body_names"]]
    d = {"pos": z["body_pos_w"].astype(np.float64), "quat": z["body_quat_w"].astype(np.float64),
         "i_pel": bn.index("pelvis"), "i_torso": bn.index("torso_link"), "i_lf": bn.index("left_ankle_roll_link"),
         "i_rf": bn.index("right_ankle_roll_link"), "i_lh": bn.index("left_wrist_yaw_link"), "i_rh": bn.index("right_wrist_yaw_link")}
    T = len(d["pos"])
    foot_z = np.minimum(d["pos"][:, d["i_lf"], 2], d["pos"][:, d["i_rf"], 2])
    ground = float(np.percentile(foot_z, 2))
    stand_h = float(np.median(d["pos"][:, d["i_pel"], 2]) - ground)  # typical (median) pelvis height of the clip
    segs = []
    for a_s, b_s, txt in segments:
        a, b = int(round(a_s * FPS)), min(int(round(b_s * FPS)), T)
        if b - a >= 5:
            sf = segment_facts(d, a, b, ground, stand_h)
            segs.append({"text": txt, **sf, "observations": observations(sf)})
    whole = segment_facts(d, 0, T, ground, stand_h)
    res = {"name": name, "duration_s": round(T / FPS, 2), "whole": {**whole, "observations": observations(whole)}, "segments": segs}
    if len(segs) > MAX_SEGMENTS:  # long clips: caption windows of WINDOW consecutive segments (each with its own observations)
        res["windows"] = []
        for i in range(0, len(segs), WINDOW):
            g = segs[i : i + WINDOW]
            a, b = int(round(g[0]["start_s"] * FPS)), min(int(round(g[-1]["end_s"] * FPS)), T)
            wf = segment_facts(d, a, b, ground, stand_h)
            res["windows"].append({"first_segment": i, "n_segments": len(g), "start_s": g[0]["start_s"], "end_s": g[-1]["end_s"],
                                   "observations": observations(wf)})
    return res


def main(out: Path, npz_dir: Path = Path("data/npz/bones_seed"), texts: Path = Path("data/text/texts.pt"), part: int = 0, parts: int = 1) -> None:
    """Every clip with text and an npz (sorted), split into `parts`; this process does `part`."""
    t = torch.load(texts, weights_only=False)
    T, desc, segs = t["texts"], t["clip_desc"], t["segments"]
    names = sorted(k for k in desc if (npz_dir / f"{k}.npz").exists())[part::parts]
    res = []
    for j, k in enumerate(names):
        if j % 2000 == 0:
            print(f"  {j}/{len(names)}", flush=True)
        try:
            f = clip_facts(npz_dir, k, [(a, b, T[i]) for a, b, i in segs[k]])
        except Exception as ex:  # noqa: BLE001  (a broken clip must not stop the whole part)
            print("FAILED", k, repr(ex), flush=True)
            continue
        f["descriptions"] = [T[i] for i in desc[k]]
        res.append(f)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(f"wrote {len(res)} clips -> {out}")


STAND_PELVIS = 0.76  # G1 pelvis height when standing [m]


def _r(x: float, q: float) -> float:
    return round(round(x / q) * q, 2)


def observations(f: dict) -> list[str]:
    """Salient, rounded, natural-language observations from the facts of one segment (what the LLM may say)."""
    obs, P = [], f["posture_fraction"]
    upright = P["upright"] + P["crouching"] >= 0.6
    if P["lying"] >= 0.3:
        obs.append("the body is lying on the ground (torso near horizontal) for " + ("most" if P["lying"] > 0.7 else "part") + " of the time")
    if P["low_sitting_kneeling_or_deep_squat"] >= 0.3:
        obs.append("the hips are very low (sitting, kneeling or a deep squat) for " + ("most" if P["low_sitting_kneeling_or_deep_squat"] > 0.7 else "part") + " of the time")
    run = upright and f["mean_speed_mps"] > 1.6
    if upright:
        fwd, left, path = f["displacement_forward_m"], f["displacement_left_m"], f["path_length_m"]
        big_turn = abs(f["heading_change_deg"]) > 90  # displacement in the start heading frame is misleading after a big turn
        if path > 0.4 and (big_turn or f["mean_speed_mps"] > 0.25 or abs(fwd) > 0.3 or abs(left) > 0.3):
            parts = []
            if big_turn:
                parts = []
            elif abs(fwd) > 0.3:
                parts.append(f"about {_r(abs(fwd), 0.5) or 0.5:g} m {'forward' if fwd > 0 else 'backward'}")
            if abs(left) > 0.3:
                parts.append(f"about {_r(abs(left), 0.5) or 0.5:g} m to the {'left' if left > 0 else 'right'}")
            v = f["mean_speed_mps"]
            pace = "very slowly" if v < 0.4 else "slowly" if v < 0.8 else "at a normal walking pace" if v < 1.3 else "briskly" if v < 1.6 else "running"
            if parts:
                obs.append("travels " + " and ".join(parts) + f" ({pace}, about {_r(v, 0.1):g} m/s)")
            elif big_turn:
                obs.append(f"covers about {_r(path, 0.5) or 0.5:g} m while turning ({pace})")
            else:
                obs.append(f"moves around about {_r(path, 0.5) or 0.5:g} m in total but ends near the start ({pace})")
            if f["first_stepping_foot"] and not run and (parts or big_turn):
                obs.append(f"steps off with the {f['first_stepping_foot']} foot")
        jump = f["airborne_phases"] > 0 and f["max_airtime_s"] >= 0.15 and f["pelvis_height_max_m"] > STAND_PELVIS + 0.12
        if jump and not run:
            obs.append(f"jumps ({f['airborne_phases']} time{'s' if f['airborne_phases'] > 1 else ''}, about {_r(f['max_airtime_s'], 0.1):g} s in the air)")
        dip = STAND_PELVIS - f["pelvis_height_min_m"]
        if dip > 0.12 and P["low_sitting_kneeling_or_deep_squat"] < 0.3:
            obs.append(f"lowers the hips about {int(_r(dip * 100, 5))} cm (bending the knees / crouching)")
        feet = f["foot_max_height_m"]
        hi = max(feet, key=feet.get)
        if feet[hi] > 0.35 and not run and not jump:
            obs.append(f"lifts the {hi} foot up to about {int(_r(feet[hi] * 100, 5))} cm above the ground (kick or high knee)")
    t = f["heading_change_deg"]
    if abs(t) >= 30 and P["lying"] < 0.3:  # heading is ill-defined when lying
        a = abs(t)
        name = "a quarter turn" if 60 <= a < 120 else "a half turn" if 150 <= a < 220 else "a full turn" if 320 <= a < 400 else f"about {int(_r(a, 15))} degrees"
        obs.append(f"turns to the {'left' if t > 0 else 'right'} ({name})")
    if upright:
        if f["torso_lean_forward_deg_max"] >= 30:
            obs.append(f"bends the upper body forward up to about {int(_r(f['torso_lean_forward_deg_max'], 5))} degrees")
        if f["torso_lean_back_deg_max"] >= 20:
            obs.append(f"leans back up to about {int(_r(f['torso_lean_back_deg_max'], 5))} degrees")
        if f["torso_lean_side_deg_max"] >= 20:
            obs.append(f"leans sideways up to about {int(_r(f['torso_lean_side_deg_max'], 5))} degrees")
    H = f["hands"]
    above = [k for k in H if H[k]["above_head_s"] >= 0.1]
    if above:
        obs.append(("both hands go" if len(above) == 2 else f"the {above[0]} hand goes") + " above the head")
    else:
        high = [k for k in H if H[k]["max_height_m"] > 1.05 and H[k]["max_height_m"] - H[k]["start_height_m"] > 0.25]
        if high:
            obs.append(("both hands rise" if len(high) == 2 else f"the {high[0]} hand rises") + " to about chest / face height")
    down = [k for k in H if H[k]["start_height_m"] - H[k]["end_height_m"] > 0.25]
    if down:
        obs.append(("both hands come" if len(down) == 2 else f"the {down[0]} hand comes") + " down")
    fw = [k for k in H if H[k]["max_forward_reach_m"] > 0.45]
    if fw:
        obs.append(("both hands reach" if len(fw) == 2 else f"the {fw[0]} hand reaches") + " forward, away from the body")
    sd = [k for k in H if H[k]["max_side_reach_m"] > 0.5]
    if sd:
        obs.append(("both arms extend" if len(sd) == 2 else f"the {sd[0]} arm extends") + " out to the side")
    ml, mr = H["left"]["movement_m"], H["right"]["movement_m"]
    if max(ml, mr) > 0.5 and max(ml, mr) > 1.6 * max(min(ml, mr), 0.05):
        obs.append(f"the {'left' if ml > mr else 'right'} hand is clearly more active than the other")
    if not obs:
        obs.append("stays roughly in place without large movements")
    return obs


if __name__ == "__main__":
    tyro.cli(main)
