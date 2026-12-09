"""Stage 1 of the RoboDojo reasoning labels (CPU): what the demonstration itself gives, for the naming stage.
For every episode: each arm's gripper events (state dim 6 = left, 13 = right gripper; < 0.8 = closed; an event = a
crossing) and the camera frames name.py looks at: the head camera at frame 0 and before / after each gripper event, and
the event arm's wrist camera before / after it.
Output LABEL_DIR/prep.json {episode: {instruction, length, events: {left: [{frame, kind}], right: [...]}}} and
LABEL_DIR/frames/<episode>_<frame>_{head,left,right}.jpg.

usage: python prep.py DATA_ROOT LABEL_DIR [WORKERS=8]      (DATA_ROOT = .../RoboDojo_lerobot_v21_video)"""
import json
import os
import sys
from multiprocessing import Pool

import av
import numpy as np
import pyarrow.parquet as pq

CLOSED = 0.8
HEAD_OFFSETS, WRIST_OFFSETS = (-15, -6, 6, 12), (-8, 6)
CAMS = {"head": "observation.images.cam_high", "left": "observation.images.cam_left_wrist", "right": "observation.images.cam_right_wrist"}
GRIP = {"left": 6, "right": 13}


def gripper_events(s):
    """s (T, 14) states -> {arm: [{frame, kind: close | open}]}."""
    events = {}
    for name in ("left", "right"):
        c = s[:, GRIP[name]] < CLOSED
        events[name] = [{"frame": int(i), "kind": "close" if c[i] else "open"} for i in np.flatnonzero(c[1:] != c[:-1]) + 1]
    return events


def one(job):
    root, out, ep, tasks = job
    tab = pq.read_table(f"{root}/data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet", columns=["observation.state", "task_index"]).to_pandas()
    s = np.stack(tab["observation.state"].values)
    T = len(s)
    events = gripper_events(s)
    want = {0: {"head"}}  # frame -> cameras; frame 0 = the scene before anything moved: the objects' inventory
    for name in ("left", "right"):
        for ev in events[name]:
            for off in HEAD_OFFSETS:
                want.setdefault(int(np.clip(ev["frame"] + off, 0, T - 1)), set()).add("head")
            for off in WRIST_OFFSETS:
                want.setdefault(int(np.clip(ev["frame"] + off, 0, T - 1)), set()).add(name)
    for cam, key in CAMS.items():
        frames = {f for f, cams in want.items() if cam in cams}
        if not frames:
            continue
        with av.open(f"{root}/videos/chunk-{ep // 1000:03d}/{key}/episode_{ep:06d}.mp4") as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in frames:
                    fr.to_image().save(f"{out}/frames/{ep}_{i}_{cam}.jpg", quality=92)
                if i >= max(frames):
                    break
    return ep, {"instruction": tasks[int(tab["task_index"].iloc[0])], "length": T, "events": events}


def main():
    root, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    episodes = [json.loads(l)["episode_index"] for l in open(f"{root}/meta/episodes.jsonl")]
    tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(f"{root}/meta/tasks.jsonl")}
    os.makedirs(f"{out}/frames", exist_ok=True)
    with Pool(workers) as pool:
        res = dict(pool.imap_unordered(one, [(root, out, ep, tasks) for ep in episodes], chunksize=2))
    json.dump({ep: res[ep] for ep in episodes}, open(f"{out}/prep.json", "w"), indent=1)
    print(f"{len(res)} episodes, {sum(len(v['events']['left']) + len(v['events']['right']) for v in res.values())} gripper events -> {out}/prep.json")


if __name__ == "__main__":
    main()
