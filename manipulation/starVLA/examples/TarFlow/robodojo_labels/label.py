"""Stage 3 of the RoboDojo reasoning labels (CPU): one thought per frame, from ground truth only. Every spatial or
event fact comes from the demonstration itself (joint states -> forward kinematics, gripper events). The naming model's
only contribution is an object's bare name (name.py's names with every position word removed); one tracked object
keeps one name.

  "State: left gripper open; right gripper closed, holding the bowl. Done: the bowl moved left, now in the middle.
   Plan: left arm idle; right arm place it in the middle, target near, left and below."

  State  each gripper: open / closed / closed, holding NAME   (holding = the closed gripper settles above zero opening,
         i.e. the fingers are blocked by something: an empty close reads exactly 0. A thin thing such as cloth or a coin
         also reads 0: then nothing is claimed, the state is just "closed")
  Done   the memory, from events up to now:
           "NAME moved left, now in the middle"            per release of a carried object: the direction of the move from
                 grasp to release and the zone it ends in (left / middle / right of the table, |y| <= 12 cm = middle);
                 "NAME lifted and put back on the left" when it moved less than 4 cm
           "NAME passed to the left gripper"               per handover
           "left gripper closed N times"   every other completed closing: nothing measurable was carried (a press, a push,
                                           a fold, a turn, a hold). Counted, never interpreted.
           "seen left block green, ..."    the cover_blocks task only (seen_blocks)
         Nothing is said about what an object rests on (table or another object): the tool's release height does not
         decide it reliably, and the current image shows it.
  Plan   what each arm does up to its next gripper event, with the target (the tool point at that event) as a
         distance word and direction words: far (> 20 cm) / near (5-20) / close (1.5-5), then "grasp" / "release" /
         "close here" / "open here" when within 1.5 cm:
           open,   next = a carrying close  -> "reach NAME on the SIDE, target near, ahead and below" -> "grasp NAME"
           open,   next = a close in place  -> "reach the target, target ..."                        -> "close here"
           holding, next = release          -> "place it in the middle, target near, left and below" -> "release it"
           holding, next = handover         -> "pass it to the left gripper, target ..."             -> "release it"
           closed in place                  -> "hold" until within 16 frames of its opening, then "open here"
           nothing left / not its turn      -> "idle"
An object is tracked by where it is: created at a carrying grasp that matches no known object, moved to where it is
released. A grasp within 6 cm (horizontal) and 5 cm (height) of a tracked object's position is that object again.
A handover (an arm opens within 12 cm of the other arm's closed gripper) keeps the object with the other arm.

usage: python label.py DATA_ROOT LABEL_DIR URDF OUT.pkl [WORKERS=16]
  DATA_ROOT = .../RoboDojo_lerobot_v21_video, URDF = the benchmark's Assets/Robots/x5/X5A.urdf; reads LABEL_DIR/prep.json
  (events) and LABEL_DIR/names.json (object names); writes OUT.pkl {episode: {"think_u", "think_i", "done_u", "done_i"}}:
  per frame an index into the episode's unique thoughts / Done lines (datasets.vla_data.reasoning_labels)."""
import json
import os
import pickle
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fk import X5  # noqa: E402

STRIDE = 16
GRIP = {"left": 6, "right": 13}
JOINTS = {"left": slice(0, 6), "right": slice(7, 13)}
BASE_Y = {"left": 0.30, "right": -0.30}
AXES = (("ahead", "behind"), ("left", "right"), ("above", "below"))
DONE_MAX = 6
GRIP_MIN = 0.003  # gripper reading (1 = open) above which the closed fingers are blocked by an object
POS_WORDS = (r"\b(?:(?:on|in|at|to|from|near) the (?:far |very )?(?:left|right|middle|center|centre|top|bottom|front|back|rear|side|edge|corner)(?: side| edge| corner)?(?: of the [a-z ]+)?)\b",
             r"\b(?:leftmost|rightmost|bottommost|topmost|uppermost|lowermost|frontmost|backmost|left|right|middle|central|center|centre|upper|lower|top|bottom|front|back|rear|nearest|farthest|closest|far|near)\b")
_ARM = {}


def bare(name):
    """An object's name without any position word: "the yellow number 2 on the left" -> "the yellow number 2"."""
    if not name or name.lower() == "nothing":
        return None
    s = name.lower()
    s = re.sub(r"\b(lying|standing|sitting|resting|placed|located|positioned|facing|leaning)\b.*$", " ", s)  # "... lying on the table"
    s = re.sub(r"\bon (its|their) \w+\b", " ", s)  # "... on its side"
    s = re.sub(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|last|next|other|another|remaining|same)\b", " ", s)
    for pat in POS_WORDS:
        s = re.sub(pat, " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.")
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return ("the " + s) if s else None


def side(y):
    return "left" if y > 0.12 else "right" if y < -0.12 else "middle"


def target_words(d_cm):
    """(distance word, direction words) of a displacement in cm; (None, None) when within 1.5 cm."""
    dist = float(np.linalg.norm(d_cm))
    if dist < 1.5:
        return None, None
    word = "far" if dist > 20 else "near" if dist > 5 else "close"
    thr = 3.0 if dist > 5 else 1.0
    w = [pos if v > 0 else neg for v, (pos, neg) in zip(d_cm, AXES) if abs(v) >= thr and abs(v) >= 0.5 * np.abs(d_cm).max()]
    if not w:
        w = [(pos if v > 0 else neg) for v, (pos, neg) in [max(zip(d_cm, AXES), key=lambda z: abs(z[0]))]]
    return word, ", ".join(w[:-1]) + (" and " if len(w) > 1 else "") + w[-1]


def episode_events(s, info, names, arm):
    """Geometry of every closing of both arms, in time order, with object tracks resolved."""
    T = len(s)
    P = {a: arm.track(s[:, JOINTS[a]]) + np.array([0.0, BASE_Y[a], 0.0]) for a in ("left", "right")}  # robot frame
    closed = {a: s[:, GRIP[a]] < 0.8 for a in ("left", "right")}
    cl = []
    for a in ("left", "right"):
        ev = info["events"][a]
        nm = names.get(a, [])
        for i, e in enumerate(ev):
            if e["kind"] != "close":
                continue
            c = min(e["frame"], T - 1)
            has_open = i + 1 < len(ev) and ev[i + 1]["kind"] == "open"
            o = min(ev[i + 1]["frame"], T - 1) if has_open else T - 1
            seg = P[a][c:o + 1]
            dxy = float(np.linalg.norm(P[a][o, :2] - P[a][c, :2]))
            lift = float(seg[:, 2].max() - P[a][c, 2])
            g = s[c:o + 1, GRIP[a]]
            # something is between the fingers when the closed gripper settles above zero (an empty close reads exactly 0);
            # a closing shorter than 8 frames never settles: no claim
            grip = bool(len(g) >= 8 and np.median(g[len(g) // 3:]) > GRIP_MIN)
            carried = bool(grip and (dxy > 0.04 or lift > 0.025))
            cl.append(dict(arm=a, c=c, o=o, has_open=has_open, grip=grip, carried=carried, swept=bool((not grip) and dxy > 0.04),
                           pc=P[a][c].copy(), po=P[a][o].copy(), qname=bare(nm[i] if i < len(nm) else None) if grip else None,
                           track=None, handover_to=None))
    cl.sort(key=lambda e: (e["c"], e["arm"]))
    # handovers: arm a opens while arm b is closed and the two tool points are within 12 cm
    for e in cl:
        if not (e["has_open"] and e["carried"]):
            continue
        b = "right" if e["arm"] == "left" else "left"
        if closed[b][e["o"]] and np.linalg.norm(P[e["arm"]][e["o"]] - P[b][e["o"]]) <= 0.12:
            e["handover_to"] = b
    tracks = []  # dict(pos, names, held_by, both)
    order = sorted([(e["c"], 0, k) for k, e in enumerate(cl)] + [(e["o"], 1, k) for k, e in enumerate(cl) if e["has_open"]])
    for _, kind, k in order:
        e = cl[k]
        if not e["carried"]:
            continue
        if kind == 0:  # the grasp
            other = "right" if e["arm"] == "left" else "left"
            hit = None
            for j, tr in enumerate(tracks):  # taken from the other arm's hand (a handover in progress)
                if tr["held_by"] == other and np.linalg.norm(P[other][e["c"]] - e["pc"]) <= 0.12:
                    hit = j
            if hit is None:
                best = None
                for j, tr in enumerate(tracks):
                    if tr["held_by"] is None and np.linalg.norm(tr["pos"][:2] - e["pc"][:2]) < 0.06 and abs(tr["pos"][2] - e["pc"][2]) < 0.05:
                        dd = np.linalg.norm(tr["pos"] - e["pc"])
                        if best is None or dd < best[0]:
                            best = (dd, j)
                hit = best[1] if best else None
            if hit is None:
                tracks.append(dict(pos=e["pc"].copy(), names=[], held_by=None, both=False))
                hit = len(tracks) - 1
            tr = tracks[hit]
            tr["both"] = tr["held_by"] is not None
            if e["qname"]:
                tr["names"].append(e["qname"])
            tr["held_by"] = e["arm"]
            e["track"] = hit
        else:  # the release
            tr = tracks[e["track"]]
            if e["handover_to"] is not None and tr["both"]:
                tr["held_by"] = e["handover_to"]
            elif e["handover_to"] is not None:  # the other arm is closed nearby but never took this object: a plain release
                e["handover_to"] = None
            if e["handover_to"] is None:
                tr["pos"] = e["po"].copy()
                tr["held_by"] = None
            tr["both"] = False
    tnames = []
    for tr in tracks:
        c = Counter(tr["names"])
        tnames.append(c.most_common(1)[0][0] if c else "the object")
    for e in cl:
        e["name"] = tnames[e["track"]] if e["track"] is not None else (e["qname"] or "the object") if e["grip"] else None
    return P, closed, cl, tnames


def seen_blocks(instruction, cl):
    """cover_blocks ("Cover the blocks from left to right, remember their colors, then uncover them in the order: red,
    green, and blue"): what must be remembered is each block's colour, visible only before it is covered. The
    demonstration gives it without reading any image: it covers three places, then uncovers them in the order red, green,
    blue, so the place uncovered first holds the red block, and so on. Places are named by their lateral rank.
    Returns "seen left block green, middle block blue, right block red" or None when the episode does not have exactly
    three covers followed by three uncovers of the same three places."""
    if not instruction.startswith("Cover the blocks from left to right"):
        return None
    mv = [e for e in cl if e["carried"] and e["has_open"] and not e["handover_to"]]
    if len(mv) != 6:
        return None
    cover, uncover = mv[:3], mv[3:]
    pos = [e["po"][:2] for e in cover]
    rank = np.argsort([-p[1] for p in pos])  # +y is the robot's left
    word = {int(k): w for k, w in zip(rank, ("left", "middle", "right"))}
    colour = {}
    for e, col in zip(uncover, ("red", "green", "blue")):
        k = int(np.argmin([np.linalg.norm(p - e["pc"][:2]) for p in pos]))
        if k in colour or np.linalg.norm(pos[k] - e["pc"][:2]) > 0.06:
            return None
        colour[k] = col
    return "seen " + ", ".join(f"{word[k]} block {colour[k]}" for k in rank)


def build(s, info, names, arm):
    """s (T, 14) states of one episode -> (thought per frame, Done line per frame)."""
    T = len(s)
    P, closed, cl, tnames = episode_events(s, info, names, arm)
    by_arm = {a: [e for e in cl if e["arm"] == a] for a in ("left", "right")}
    # the memory line
    rel = sorted([(e["o"], k) for k, e in enumerate(cl) if e["has_open"]])
    done, placed, inplace, r = [], [], {"left": 0, "right": 0}, 0
    seen = seen_blocks(info["instruction"], cl)
    text = f"Done: {seen}." if seen else "Done: nothing."
    for t in range(T):
        changed = False
        while r < len(rel) and rel[r][0] <= t:
            e = cl[rel[r][1]]
            r += 1
            changed = True
            if not e["carried"]:  # nothing measurable was carried: counted, not interpreted
                inplace[e["arm"]] += 1
                continue
            nm = tnames[e["track"]]
            if e["handover_to"]:
                placed.append(f"{nm} passed to the {e['handover_to']} gripper")
                continue
            d = 100 * (e["po"] - e["pc"])[:2]
            w = [pos if v > 0 else neg for v, (pos, neg) in zip(d, AXES[:2]) if abs(v) >= 4 and abs(v) >= 0.5 * np.abs(d).max()]
            zone = side(e["po"][1])
            zone = "in the middle" if zone == "middle" else f"on the {zone}"
            placed.append((f"{nm} moved {' and '.join(w)}, now {zone}") if w else f"{nm} lifted and put back {zone}")
        if changed:
            items = ([seen] if seen else []) + ([f"{len(placed) - DONE_MAX} earlier steps"] if len(placed) > DONE_MAX else []) + placed[-DONE_MAX:]
            items += [f"{a} gripper closed {n} time{'s' if n > 1 else ''}" for a, n in inplace.items() if n]
            text = "Done: " + "; ".join(items) + "."
        done.append(text)

    def arm_text(a, t):
        """(gripper state, plan, target words or None) of arm a at frame t."""
        cur = next((e for e in by_arm[a] if e["c"] <= t < e["o"] or (e["c"] <= t and not e["has_open"])), None)
        nxt = next((e for e in by_arm[a] if e["c"] > t), None)
        if cur is not None and closed[a][t]:
            last = cur["has_open"] and cur["o"] - t <= STRIDE
            if cur["carried"]:
                state = f"closed, holding {cur['name']}"
                if not cur["has_open"]:  # never released: the target is where the arm ends the episode
                    word, d = target_words(100 * (P[a][T - 1] - P[a][t]))
                    return (state, "hold it", None) if word is None else (state, "carry it", f"{word}, {d}")
                word, d = target_words(100 * (cur["po"] - P[a][t]))
                if cur["handover_to"]:
                    dest = f"pass it to the {cur['handover_to']} gripper"
                else:
                    b = side(cur["po"][1])
                    dest = "place it " + ("in the middle" if b == "middle" else f"on the {b}")
                return (state, "release it", None) if word is None else (state, dest, f"{word}, {d}")
            if cur["grip"]:  # an object gripped and kept where it is
                return f"closed, holding {cur['name']}", ("release it" if last else "hold it"), None
            if cur["swept"] and cur["has_open"]:
                word, d = target_words(100 * (cur["po"] - P[a][t]))
                return ("closed", "open here", None) if word is None else ("closed", "move to the target", f"{word}, {d}")
            return "closed", ("open here" if last else "hold"), None
        state = "closed" if closed[a][t] else "open"
        if nxt is None:
            return state, "idle", None
        prev_o = max([e["o"] for e in by_arm[a] if e["has_open"] and e["o"] <= t], default=0)
        # not its turn yet: the arm has not started towards the next event (still within 1 cm of where it was 16 frames
        # ago and the event is far off)
        moving = np.linalg.norm(P[a][min(t + STRIDE, T - 1)] - P[a][t]) > 0.01
        if not moving and nxt["c"] - t > STRIDE and t >= prev_o:
            return state, "idle", None
        word, d = target_words(100 * (nxt["pc"] - P[a][t]))
        if nxt["grip"]:
            nm = nxt["name"]
            sd = side(nxt["pc"][1])
            ref = f"{nm} {'in the middle' if sd == 'middle' else 'on the ' + sd}"
            return (state, f"grasp {nm}", None) if word is None else (state, f"reach {ref}", f"{word}, {d}")
        return (state, "close here", None) if word is None else (state, "reach the target", f"{word}, {d}")

    think = []
    for t in range(T):
        st, pl = [], []
        for a in ("left", "right"):
            state, plan, target = arm_text(a, t)
            st.append(f"{a} gripper {state}")
            pl.append(f"{a} arm {plan}" + (f", target {target}" if target else ""))
        think.append("State: " + "; ".join(st) + ". " + done[t] + " Plan: " + "; ".join(pl) + ".")
    return think, done


def one(job):
    root, urdf, ep, info, names = job
    if urdf not in _ARM:
        _ARM[urdf] = X5(urdf)
    s = np.stack(pq.read_table(f"{root}/data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet", columns=["observation.state"]).column("observation.state").to_numpy(zero_copy_only=False))
    think, done = build(s, info, names, _ARM[urdf])

    def pack(x):
        u = list(dict.fromkeys(x))
        idx = {v: i for i, v in enumerate(u)}
        return u, np.array([idx[v] for v in x], dtype=np.uint16)

    tu, ti = pack(think)
    du, di = pack(done)
    return ep, {"think_u": tu, "think_i": ti, "done_u": du, "done_i": di}


def main():
    root, lab, urdf, out = sys.argv[1:5]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    prep = {int(k): v for k, v in json.load(open(f"{lab}/prep.json")).items()}
    names = {int(k): v for k, v in json.load(open(f"{lab}/names.json")).items()}
    with Pool(workers) as pool:
        res = dict(pool.map(one, [(root, urdf, e, prep[e], names.get(e, {})) for e in sorted(prep)], chunksize=4))
    pickle.dump(res, open(out, "wb"), protocol=4)
    words = [len(x.split()) for lab_ in res.values() for x in lab_["think_u"]]
    print(f"{len(res)} episodes, {len(words)} distinct thoughts, words per thought: mean {np.mean(words):.1f}, max {max(words)} -> {out}")


if __name__ == "__main__":
    main()
