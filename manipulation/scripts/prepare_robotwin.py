"""Index RoboTwin 2.0 episodes and compute action-normalisation statistics in one pass.

    python scripts/prepare_robotwin.py --data_root ../RoboTwin/data

writes

    data/metas/robotwin.json          every episode: hdf5 path, instruction path, task, split, length
    norm_stats/robotwin.json          statistics read by starflow_policy.normalize.ActionNormalizer

Normalisation (per action dimension, see ``starflow_policy/normalize.py``):
arm joints are mapped to [-1, 1] with the dataset-wide min / max
(``--joint_minmax global``: one scalar pair shared by all joints; ``per_dim``:
one pair per joint), grippers are binarised at ``--gripper_threshold``; then
every dimension is z-scored with the mean / std of those values.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

# joint_action/vector layout of the bimanual RoboTwin embodiments
JOINT_DIMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_DIMS = [6, 13]
ACTION_DIM = 14


def scan_episode(args: tuple[str, float]) -> dict | None:
    path, threshold = args
    try:
        with h5py.File(path, "r") as f:
            vector = f["joint_action/vector"][:].astype(np.float64)
    except (OSError, KeyError) as exc:
        print(f"skipping {path}: {exc}")
        return None
    if vector.ndim != 2 or vector.shape[1] != ACTION_DIM or len(vector) < 2 or not np.isfinite(vector).all():
        print(f"skipping {path}: unexpected joint_action/vector {vector.shape}")
        return None
    joints = vector[:, JOINT_DIMS]
    return {
        "path": path,
        "length": len(vector),
        "min": joints.min(0),
        "max": joints.max(0),
        "sum": joints.sum(0),
        "sumsq": (joints**2).sum(0),
        "gripper_open": (vector[:, GRIPPER_DIMS] > threshold).sum(0),
    }


def find_episodes(data_root: Path, splits: list[str], embodiment: str, tasks: list[str] | None) -> list[dict]:
    episodes = []
    for split in splits:
        split_dir = data_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"{split_dir} does not exist")
        for task_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            if tasks and task_dir.name not in tasks:
                continue
            episode_dir = task_dir / embodiment
            for hdf5 in sorted((episode_dir / "data").glob("episode_*.hdf5")):
                instruction = episode_dir / "instruction" / f"{hdf5.stem}.json"
                if not instruction.is_file():
                    print(f"skipping {hdf5}: no instruction file")
                    continue
                episodes.append(
                    {
                        "path": str(hdf5.resolve()),
                        "instruction": str(instruction.resolve()),
                        "task": task_dir.name,
                        "split": split,
                        "embodiment": embodiment,
                    }
                )
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", type=Path, default=Path("../RoboTwin/data"))
    parser.add_argument("--splits", nargs="+", default=["demo_clean", "demo_randomized"])
    parser.add_argument("--embodiment", default="aloha_agilex")
    parser.add_argument("--tasks", nargs="*", default=None, help="restrict to these task names (default: all)")
    parser.add_argument("--joint_minmax", choices=["global", "per_dim"], default="global")
    parser.add_argument("--gripper_threshold", type=float, default=0.5)
    parser.add_argument("--meta_out", type=Path, default=Path("data/metas/robotwin.json"))
    parser.add_argument("--stats_out", type=Path, default=Path("norm_stats/robotwin.json"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    episodes = find_episodes(args.data_root, args.splits, args.embodiment, args.tasks)
    if not episodes:
        raise SystemExit(f"no episodes found under {args.data_root}")
    print(f"scanning {len(episodes)} episodes with {args.workers} workers")
    jobs = [(e["path"], args.gripper_threshold) for e in episodes]
    with Pool(args.workers) as pool:
        scans = list(tqdm(pool.imap(scan_episode, jobs, chunksize=16), total=len(jobs)))

    kept = [(e, s) for e, s in zip(episodes, scans) if s is not None]
    for episode, scan in kept:
        episode["length"] = scan["length"]
    frames = sum(s["length"] for _, s in kept)
    raw_min = np.min([s["min"] for _, s in kept], axis=0)
    raw_max = np.max([s["max"] for _, s in kept], axis=0)
    raw_mean = np.sum([s["sum"] for _, s in kept], axis=0) / frames
    raw_std = np.sqrt(np.maximum(np.sum([s["sumsq"] for _, s in kept], axis=0) / frames - raw_mean**2, 0.0))
    open_frac = np.sum([s["gripper_open"] for _, s in kept], axis=0) / frames

    # stage 1: joints -> [-1, 1]
    if args.joint_minmax == "global":
        low = np.full(len(JOINT_DIMS), raw_min.min())
        high = np.full(len(JOINT_DIMS), raw_max.max())
    else:
        low, high = raw_min, raw_max
    scale = 2.0 / (high - low)
    # stage 2: mean / std of the stage-1 values (an affine map of the raw joint statistics;
    # a {0, 1} variable with P(1) = p has mean p and std sqrt(p (1 - p)))
    mean, std = np.zeros(ACTION_DIM), np.zeros(ACTION_DIM)
    mean[JOINT_DIMS] = (raw_mean - low) * scale - 1.0
    std[JOINT_DIMS] = raw_std * scale
    mean[GRIPPER_DIMS] = open_frac
    std[GRIPPER_DIMS] = np.sqrt(open_frac * (1.0 - open_frac))

    stats = {
        "action_dim": ACTION_DIM,
        "joint_dims": JOINT_DIMS,
        "gripper_dims": GRIPPER_DIMS,
        "joint_minmax": args.joint_minmax,
        "joint_min": low.tolist(),
        "joint_max": high.tolist(),
        "gripper_threshold": args.gripper_threshold,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "info": {
            "data_root": str(args.data_root.resolve()),
            "splits": args.splits,
            "embodiment": args.embodiment,
            "tasks": args.tasks or "all",
            "num_episodes": len(kept),
            "num_frames": frames,
            "raw_joint_min": raw_min.tolist(),
            "raw_joint_max": raw_max.tolist(),
            "raw_joint_mean": raw_mean.tolist(),
            "raw_joint_std": raw_std.tolist(),
            "gripper_open_fraction": open_frac.tolist(),
        },
    }
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.meta_out.write_text(json.dumps({"episodes": [e for e, _ in kept]}))
    args.stats_out.write_text(json.dumps(stats, indent=2))

    np.set_printoptions(precision=3, suppress=True, linewidth=160)
    print(f"{len(kept)} episodes ({len(episodes) - len(kept)} skipped), {frames} frames")
    print(f"joint range ({args.joint_minmax}): [{low.min():.4f}, {high.max():.4f}]")
    print("mean:", mean)
    print("std: ", std)
    print(f"wrote {args.meta_out} and {args.stats_out}")


if __name__ == "__main__":
    main()
