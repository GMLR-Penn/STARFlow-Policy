"""Standardisation statistics of the TarFlow head (framework.action_model.norm_stats_path): per-dim mean / std of the
min-max-normalised actions the loader feeds to the model.

  episodes    exact statistics under starVLA's sampling for dual-arm LeRobot datasets with a 14-d "action" column in
              the order [left arm 6, left gripper, right arm 6, right gripper] (RoboTwin, RoboDojo): dataset uniform,
              trajectory uniform within a dataset, base step uniform within a trajectory, chunk of K future actions
              a[min(t + k, T - 1)] (the loader pads with the last action). Joints are min-max normalised with the
              global min / max; grippers are binarised (--gripper binary, RoboTwin) or min-max normalised (--gripper
              minmax, RoboDojo). Output order: left_joints(6), right_joints(6), left_gripper, right_gripper.

      python action_norm.py episodes OUT.json --chunk 16 --gripper binary playground/Datasets/RoboTwin_clean/*
      python action_norm.py episodes OUT.json --chunk 16 --gripper binary --expect-datasets 100 playground/Datasets/RoboTwin/{Clean,Randomized}/*
      python action_norm.py episodes OUT.json --chunk 50 --gripper minmax playground/Datasets/RoboDojo/RoboDojo_lerobot_v21_video

  statistics  from a starVLA dataset_statistics.json whose action keys are all min-max normalised (RoboCasa GR1): the
              dataset's mean / std mapped into the min-max space 2 (a - min) / (max - min) - 1; constant dims get
              mean 0, std 1.

      python action_norm.py statistics OUT.json results/Checkpoints/RUN/dataset_statistics.json gr1
"""
import argparse
import glob
import json

import numpy as np

KEY_ORDER = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]  # env / dataset order -> the data config's key order


def from_episodes(datasets: list[str], chunk: int, gripper: str) -> dict:
    import pyarrow.parquet as pq

    data = {d: [np.stack(pq.read_table(f, columns=["action"]).column("action").to_numpy(zero_copy_only=False))[:, KEY_ORDER]
                for f in sorted(glob.glob(f"{d}/data/chunk-*/*.parquet"))] for d in sorted(datasets)}
    empty = [d for d, episodes in data.items() if not episodes]
    if empty:
        raise ValueError(f"No episode parquet files found in {empty}")
    every = np.concatenate([a for eps in data.values() for a in eps])
    lo, hi = every.min(0), every.max(0)
    s1, s2 = np.zeros(14), np.zeros(14)
    for eps in data.values():
        for a in eps:
            z = 2 * (a - lo) / np.where(hi > lo, hi - lo, 1) - 1
            if gripper == "binary":
                z[:, 12:] = (a[:, 12:] > 0.49).astype(np.float64)
            T = len(a)
            uses = np.bincount(np.minimum(np.arange(T)[:, None] + np.arange(chunk)[None], T - 1).ravel(), minlength=T)
            w = uses / (len(data) * len(eps) * T * chunk)
            s1 += w @ z
            s2 += w @ z**2
    return dict(mean=s1.tolist(), std=np.sqrt(s2 - s1**2).tolist(), chunk=chunk, n_datasets=len(data), n_frames=int(len(every)),
                min=lo.tolist(), max=hi.tolist(), order="left_joints(6), right_joints(6), left_gripper, right_gripper")


def from_statistics(path: str, key: str | None) -> dict:
    stats = json.load(open(path))
    st = stats[key or next(iter(stats))]["action"]
    mean, std, lo, hi = (np.asarray(st[k], np.float64) for k in ("mean", "std", "min", "max"))
    const = hi <= lo
    span = np.where(const, 1.0, hi - lo)
    return dict(mean=np.where(const, 0.0, 2 * (mean - lo) / span - 1).tolist(), std=np.where(const, 1.0, 2 * std / span).tolist(),
                constant_dims=int(const.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("episodes")
    e.add_argument("out"); e.add_argument("datasets", nargs="+"); e.add_argument("--chunk", type=int, required=True)
    e.add_argument("--gripper", choices=["binary", "minmax"], required=True)
    e.add_argument("--expect-datasets", type=int, help="require exactly this many dataset directories")
    s = sub.add_parser("statistics")
    s.add_argument("out"); s.add_argument("path"); s.add_argument("key", nargs="?")
    a = ap.parse_args()
    if a.mode == "episodes" and a.expect_datasets is not None and len(set(a.datasets)) != a.expect_datasets:
        ap.error(f"expected {a.expect_datasets} dataset directories, found {len(set(a.datasets))}")
    res = from_episodes(a.datasets, a.chunk, a.gripper) if a.mode == "episodes" else from_statistics(a.path, a.key)
    json.dump(res, open(a.out, "w"), indent=1)
    print("mean", np.round(res["mean"], 3))
    print("std ", np.round(res["std"], 3))
