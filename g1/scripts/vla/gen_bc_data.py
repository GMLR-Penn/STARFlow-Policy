"""BC data from the SuperMimic tracker: the tracker plays every clip of a clip list once per pass in the simulator with
the training-time noise (action noise 0.1, sensor noise, domain randomization), and every step records what the student
will see (the newest noisy 93-d proprio frame) and the tracker's clean action as the label.

Per pass a shard file <out>/<tag>_pass<k>.pt holds flat per-step arrays (rows in time order within each episode):
  obs      (N, 93)  fp16   newest policy-observation frame (joint pos - q0, joint vel, IMU gyro, gravity, prev action)
  action   (N, 29)  fp16   tracker's clean action a_t
  root     (N, 7)   fp32   robot pelvis pose at t: position (world, env origin subtracted) + quaternion wxyz
  clip     (N,)     int32  index into `clips` (names), frame (N,) int32 clip frame at 50 Hz, episode (N,) int32
  failed   per-episode bool (tracker termination before the clip end)

  MUJOCO_GL=egl python scripts/vla/gen_bc_data.py --ckpt runs/TRACKER/ckpt.pt --npz-dir data/npz/bones_seed \
      --clip-list data/npz/bones_seed/shards8/shard_0.txt --out data/vla_bc --tag shard_0
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import tyro

from supermimic.envs import SuperMimicEnvCfgArgs, make_env
from supermimic.envs.mdp.motion_library import discover_npz
from supermimic.eval.benchmark import load_policy_from_checkpoint
from supermimic.vla.obs import newest_frame_index


@torch.no_grad()
def one_pass(policy, cfg, files: list[str], num_envs: int, seed: int, device: str, reset_noise: bool = False,
             push_prob: float = 0.0, push_frames: tuple[int, int] = (25, 400)) -> dict:
    args = SuperMimicEnvCfgArgs(npz_files=files, num_envs=min(num_envs, len(files)), future_frames=cfg["env"]["future_frames"],
                                episode_length_s=1.0e5, action_noise_std=0.1, obs_noise=True, reset_noise=reset_noise,
                                domain_randomization=True, sampling_mode="start", record_transitions=False, seed=seed,
                                anchor_obs=cfg["env"].get("anchor_obs", False), dr_push_prob=push_prob, dr_push_frames=push_frames)
    env = make_env(args, device=device)
    try:
        cmd = env.command_manager.get_term("motion")
        lib = cmd.library
        n_clips, n = lib.num_clips, args.num_envs
        cols = newest_frame_index(policy.cfg.history).to(device)
        current = torch.arange(n, device=device)
        nxt = current + n
        cmd.forced_frame[:] = lib.clip_start[current]
        obs, _ = env.reset()
        cmd.forced_frame[:] = lib.clip_start[torch.clamp(nxt, max=n_clips - 1)]
        active = torch.ones(n, dtype=torch.bool, device=device)
        step_in_clip = torch.zeros(n, dtype=torch.long, device=device)
        episode = current.clone()  # episode id = clip index (one episode per clip per pass)
        buf = {k: [] for k in ("obs", "action", "root", "clip", "frame", "episode")}
        origins = env.scene.env_origins
        failed = torch.zeros(n_clips, dtype=torch.bool)
        done_clips, t0 = 0, time.time()
        while done_clips < n_clips:
            act = policy(obs["policy"], obs["goal"])
            a_ids = active.nonzero().squeeze(-1)
            buf["obs"].append(obs["policy"][a_ids][:, cols].half().cpu())
            buf["action"].append(act[a_ids].half().cpu())
            buf["root"].append(torch.cat([cmd.robot_root_pos_w - origins, cmd.robot_root_quat_w], -1)[a_ids].float().cpu())
            buf["clip"].append(current[a_ids].int().cpu())
            buf["frame"].append(step_in_clip[a_ids].int().cpu())
            buf["episode"].append(episode[a_ids].int().cpu())
            obs, _, term, tout, _ = env.step(act)
            step_in_clip += 1
            done = (term | tout) & active
            if done.any():
                ids = done.nonzero().squeeze(-1)
                for e in ids.tolist():
                    ci = int(current[e])
                    if ci < n_clips:
                        failed[ci] = bool(term[e])
                        done_clips += 1
                current[ids] = nxt[ids]
                episode[ids] = nxt[ids]
                nxt[ids] = nxt[ids] + n
                step_in_clip[ids] = 0
                active[ids[current[ids] >= n_clips]] = False
                cmd.forced_frame[ids] = lib.clip_start[torch.clamp(nxt[ids], max=n_clips - 1)]
                if done_clips % 2000 < len(ids):
                    print(f"  {done_clips}/{n_clips} clips, {time.time() - t0:.0f} s", flush=True)
        out = {k: torch.cat(v) for k, v in buf.items()}
        out["failed"] = failed
        out["clips"] = [c.name for c in lib.clips]
        return out
    finally:
        env.close()


def main(ckpt: Path, clip_list: Path, out: Path, tag: str, npz_dir: Path = Path("data/npz/bones_seed"),
         passes: int = 1, num_envs: int = 2048, seed: int = 0, device: str = "cuda:0", limit: int | None = None,
         reset_noise: bool = False, push_prob: float = 0.0, push_frames: tuple[int, int] = (25, 400)) -> None:
    """Augmented passes: reset_noise perturbs the start (root +-5 cm / +-0.2 rad yaw, joints +-0.1 rad, velocities);
    push_prob = fraction of clips that get one pelvis push (<= 60 N / 8 Nm, 2-10 steps) starting at a random clip frame
    in push_frames; the teacher recovers, so the data covers off-reference states."""
    names = [l.strip() for l in open(clip_list) if l.strip()][:limit]
    files = [str(f) for f in discover_npz(npz_dir, names=names)]
    assert len(files) == len(names), f"found {len(files)} of {len(names)} clips"
    policy, cfg = load_policy_from_checkpoint(ckpt, device)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(passes):
        path = out / f"{tag}_pass{k}.pt"
        if path.exists():
            print("exists, skip", path)
            continue
        d = one_pass(policy, cfg, files, num_envs, seed + 1000 * k, device, reset_noise, push_prob, push_frames)
        torch.save(d, path)
        print(f"saved {path}: {d['obs'].shape[0]} steps, {len(d['clips'])} clips, tracker failures {int(d['failed'].sum())}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
