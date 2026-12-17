"""Index the xArm7 teleoperation episodes and compute action-normalisation statistics in one pass.

    python scripts/prepare_xarm7.py --data_root ../rw_data/xarm7-teleop-cube-tasks

writes

    data/metas/xarm7_cube.json        every indexed episode: episode directory, instruction file, task, split, length
    norm_stats/xarm7_cube.json        statistics read by starflow_policy.normalize.ActionNormalizer

Episode layout (``<root>/<task>/episodes/<episode>/``, splits in ``<root>/meta/splits.json``)::

    actions_10hz.npz            q [R, 7] measured joint angles (rad), gripper_desired [R] (1 = open ... 0 = closed)
    <camera>_square_10fps.mp4   R frames; frame k was taken at row k
    instruction.txt

Action (8-D, the dataset's recommended absolute joint target), one per row ``k < R - 1``::

    action[k] = [q[k + 1], gripper_desired[k]]

so the images of row ``k`` go with the chunk ``action[k : k + H]``, i.e. ``q[k + 1 : k + 1 + H]`` and
``gripper_desired[k : k + H]``. The last row has no successor: an episode of ``length`` R holds R - 1
samples, the same convention as the RoboTwin index.

Every demonstration is training data: by default the dataset's ``train`` and ``val`` lists are both
indexed (``--splits train val``), each record is written with ``split: train``, and the statistics
are taken over the actions of exactly the indexed episodes. ``--splits train`` leaves the dataset's
validation episodes out of both files.

Normalisation is the one of ``scripts/prepare_robotwin.py`` (see ``starflow_policy/normalize.py``):
arm joints are mapped to [-1, 1] with the dataset-wide min / max (``--joint_minmax global``: one
scalar pair shared by all joints; ``per_dim``: one pair per joint), the gripper command is binarised
at ``--gripper_threshold``; then every dimension is z-scored with the mean / std of those values.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

JOINT_DIMS = [0, 1, 2, 3, 4, 5, 6]
GRIPPER_DIMS = [7]
ACTION_DIM = 8
EMBODIMENT = "xarm7"
ACTIONS_FILE = "actions_10hz.npz"
VIDEO_FILE = "{camera}_square_10fps.mp4"
INSTRUCTION_FILE = "instruction.txt"


def episode_actions(q: np.ndarray, gripper_desired: np.ndarray) -> np.ndarray:
    """Rows ``[R, 7]`` / ``[R]`` -> actions ``[R - 1, 8]``: the joints reached one row later, the gripper command now."""
    return np.concatenate([q[1:], gripper_desired[:-1, None]], axis=1)


def find_episodes(data_root: Path, splits: list[str], tasks: list[str] | None) -> list[dict]:
    """Episodes of the requested dataset splits, in the order of ``meta/splits.json``, all indexed as training data."""
    split_file = data_root / "meta" / "splits.json"
    if not split_file.is_file():
        raise FileNotFoundError(f"{split_file} does not exist")
    listed = {}  # (task, episode) -> row of meta/episodes.jsonl, for cross-checking
    episode_file = data_root / "meta" / "episodes.jsonl"
    if episode_file.is_file():
        for line in episode_file.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                listed[(row["task"], row["episode"])] = row

    episodes = []
    for task, by_split in json.loads(split_file.read_text()).items():
        if tasks and task not in tasks:
            continue
        for split in splits:
            if split not in by_split:
                raise KeyError(f"task {task} has no split {split!r} in {split_file}")
            for name in by_split[split]:
                episode_dir = data_root / task / "episodes" / name
                episodes.append(
                    {
                        "path": str(episode_dir.resolve()),
                        "instruction": str((episode_dir / INSTRUCTION_FILE).resolve()),
                        "task": task,
                        "split": "train",  # whatever its list in the dataset, an indexed episode is trained on
                        "embodiment": EMBODIMENT,
                        "source_split": split,
                        "listed": listed.get((task, name)),
                    }
                )
    repeated = [path for path, number in Counter(e["path"] for e in episodes).items() if number > 1]
    if repeated:
        raise ValueError(f"episodes selected more than once: {repeated}")
    return episodes


def scan_episode(episode: dict, cameras: list[str], threshold: float) -> dict | None:
    """Check one episode against its metadata and videos; return the sums its actions add to the statistics."""
    path = Path(episode["path"])

    def skip(reason: str) -> None:
        print(f"skipping {path}: {reason}")

    try:
        with np.load(path / ACTIONS_FILE) as data:
            q = data["q"].astype(np.float64)
            gripper = data["gripper_desired"].astype(np.float64)
    except (OSError, KeyError, ValueError) as exc:
        return skip(str(exc))
    if q.ndim != 2 or q.shape[1] != len(JOINT_DIMS) or gripper.shape != (len(q),) or len(q) < 2:
        return skip(f"unexpected q {q.shape} / gripper_desired {gripper.shape}")
    if not (np.isfinite(q).all() and np.isfinite(gripper).all()):
        return skip("non-finite joint angles or gripper commands")

    instruction = Path(episode["instruction"])
    text = instruction.read_text().strip() if instruction.is_file() else ""
    if not text:
        return skip("no instruction")
    listed = episode["listed"]
    if listed is not None:
        if listed["split"] != episode["source_split"]:
            return skip(f"split {episode['source_split']!r} in splits.json but {listed['split']!r} in episodes.jsonl")
        if listed["rows"] != len(q):
            return skip(f"{len(q)} rows but episodes.jsonl lists {listed['rows']}")
        if listed["instruction"] != text:
            return skip("instruction.txt differs from episodes.jsonl")

    # frame k of each video must be row k: a different frame count would shift images against actions
    for camera in cameras:
        video = path / VIDEO_FILE.format(camera=camera)
        capture = cv2.VideoCapture(str(video))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else -1
        capture.release()
        if frames != len(q):
            return skip(f"{video.name} has {frames} frames for {len(q)} rows")

    actions = episode_actions(q, gripper)
    joints = actions[:, JOINT_DIMS]
    return {
        "length": len(q),
        "text": text,
        "count": len(actions),
        "min": joints.min(0),
        "max": joints.max(0),
        "sum": joints.sum(0),
        "sumsq": (joints**2).sum(0),
        "gripper_open": (actions[:, GRIPPER_DIMS] > threshold).sum(0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", type=Path, default=Path("../rw_data/xarm7-teleop-cube-tasks"))
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val"], help="lists of meta/splits.json to index as training data"
    )
    parser.add_argument("--tasks", nargs="*", default=None, help="restrict to these task names (default: all)")
    parser.add_argument("--cameras", nargs="+", default=["left", "wrist"], help="videos whose frame count is checked")
    parser.add_argument("--joint_minmax", choices=["global", "per_dim"], default="global")
    parser.add_argument("--gripper_threshold", type=float, default=0.5)
    parser.add_argument("--meta_out", type=Path, default=Path("data/metas/xarm7_cube.json"))
    parser.add_argument("--stats_out", type=Path, default=Path("norm_stats/xarm7_cube.json"))
    args = parser.parse_args()

    episodes = find_episodes(args.data_root, args.splits, args.tasks)
    if not episodes:
        raise SystemExit(f"no episodes found under {args.data_root}")
    print(f"scanning {len(episodes)} episodes")
    scans = [scan_episode(e, args.cameras, args.gripper_threshold) for e in episodes]

    kept = [(e, s) for e, s in zip(episodes, scans) if s is not None]
    if not kept:
        raise SystemExit("every episode was skipped")
    sources = Counter((e["task"], e["source_split"]) for e, _ in kept)
    for episode, scan in kept:
        del episode["listed"], episode["source_split"]
        episode["length"] = scan["length"]
    frames = sum(s["length"] for _, s in kept)
    count = sum(s["count"] for _, s in kept)  # actions: one per row except the last of each episode
    raw_min = np.min([s["min"] for _, s in kept], axis=0)
    raw_max = np.max([s["max"] for _, s in kept], axis=0)
    raw_mean = np.sum([s["sum"] for _, s in kept], axis=0) / count
    raw_std = np.sqrt(np.maximum(np.sum([s["sumsq"] for _, s in kept], axis=0) / count - raw_mean**2, 0.0))
    open_frac = np.sum([s["gripper_open"] for _, s in kept], axis=0) / count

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
            "embodiment": EMBODIMENT,
            "tasks": args.tasks or "all",
            "action": "action[k] = [q[k + 1] (7 joint angles, rad), gripper_desired[k] (1 = open, 0 = closed)]",
            "num_episodes": len(kept),
            "num_frames": frames,
            "num_actions": count,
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
    print(f"{len(kept)} episodes ({len(episodes) - len(kept)} skipped), {frames} frames, {count} actions")
    for (task, split), number in sorted(sources.items()):
        print(f"  {task}: {number} episodes from the dataset's {split} list")
    for text, number in sorted(Counter(s["text"] for _, s in kept).items()):
        print(f"  {number:4d} x {text!r}")
    print(f"joint range ({args.joint_minmax}): [{low.min():.4f}, {high.max():.4f}]")
    print("mean:", mean)
    print("std: ", std)
    print(f"wrote {args.meta_out} and {args.stats_out}")


if __name__ == "__main__":
    main()
