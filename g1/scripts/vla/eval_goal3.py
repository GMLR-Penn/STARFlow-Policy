"""Closed-loop 3-point tracking evaluation: the policy sees only its proprio history and the reference's 3-point
targets (virtual head, left / right wrist: position + 6D orientation of the next G frames in the robot's current pelvis
heading frame), samples a K-step chunk every ``replan`` steps and executes it in the simulator. Reports the fall rate
(pelvis height / tilt while the reference is upright), the 3-point position error in each body's own heading frame
(pose error) and in the world frame (includes global drift), and the heading error.

  MUJOCO_GL=egl python scripts/vla/eval_goal3.py --ckpt runs/g3_flow/ckpt_0100000.pt \
      --clip-list data/npz/bones_seed/shards8/shard_7.txt --limit 512 --seconds 8
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import tyro

from supermimic.envs import SuperMimicEnvCfgArgs, make_env
from supermimic.envs.mdp.motion_library import discover_npz
from supermimic.envs.tracking_env_cfg import TRACKED_BODIES
from supermimic.kinematics.rotations import heading_yaw, projected_gravity, wrap_to_pi
from supermimic.vla.goal3 import BODIES, goal3w_features, world_points
from supermimic.vla.model import TarFlowVLA, VLAConfig, checkpoint_order
from supermimic.vla.obs import unflatten_history

B_PELVIS = TRACKED_BODIES.index("pelvis")
B3 = tuple(TRACKED_BODIES.index(n) for n in BODIES)


def local_points(pos_w: torch.Tensor, quat_w: torch.Tensor) -> torch.Tensor:
    """(n, bodies, 3|4) tracked bodies -> (n, 3, 3) positions of the 3 points in the body's own pelvis heading frame."""
    root = torch.cat([pos_w[:, B_PELVIS], quat_w[:, B_PELVIS]], -1)
    return goal3w_features(root, world_points(pos_w, quat_w, B3)[:, None])[:, 0].reshape(-1, 3, 9)[..., :3]


@torch.no_grad()
def main(ckpt: Path, clip_list: Path, npz_dir: Path = Path("data/npz/bones_seed"), limit: int = 512, seconds: float = 8.0,
         replan: int = 1, cfg_scale: float = 1.0, score: str = "full", out: Path | None = None, device: str = "cuda:0",
         seed: int = 0) -> None:
    """replan: executed actions per sampled chunk. score: "full" | "layerwise" (how the denoising score is computed)."""
    names = [l.strip() for l in open(clip_list) if l.strip()][:limit]
    files = [str(f) for f in discover_npz(npz_dir, names=names)]
    assert len(files) == len(names)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    pcfg = VLAConfig(**{**ck["config"], "shallow_order": checkpoint_order(ck["config"])})
    if not 1 <= replan <= pcfg.chunk:
        raise ValueError(f"replan must be between 1 and the chunk length ({pcfg.chunk})")
    policy = TarFlowVLA(pcfg).to(device).eval()
    policy.load_state_dict(ck["model"])
    H, G = pcfg.history, pcfg.text_tokens
    torch.manual_seed(seed)
    args = SuperMimicEnvCfgArgs(npz_files=files, num_envs=len(files), future_frames=10, episode_length_s=1.0e5,
                                action_noise_std=0.0, obs_noise=False, reset_noise=False, domain_randomization=False,
                                sampling_mode="start", record_transitions=False, seed=seed,
                                root_height_threshold=1e9, root_tilt_threshold=1e9)
    env = make_env(args, device=device)
    try:
        cmd = env.command_manager.get_term("motion")
        lib = cmd.library
        n = lib.num_clips
        ids = torch.arange(n, device=device)
        start = lib.clip_start[ids]
        last = start + lib.clip_len[ids] - 1
        cmd.forced_frame[:] = start
        obs, _ = env.reset()
        origins = env.scene.env_origins
        horizon = torch.minimum(lib.clip_len[ids] - 1, torch.full_like(ids, int(seconds * 50)))
        alive = torch.ones(n, dtype=torch.bool, device=device)
        fall_step = torch.full((n,), -1, dtype=torch.long, device=device)
        err_sum, errw_sum = torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
        yaw_sum, steps = torch.zeros(n, device=device), torch.zeros(n, device=device)
        gmask = torch.ones(n, G, dtype=torch.bool, device=device)
        goal_offsets = torch.arange(G, device=device)
        T = int(horizon.max())
        t0 = time.time()
        for t in range(T):
            # Reset places the robot at clip frame 0. The state after action t corresponds to frame t+1.
            # SuperMimic advances cmd.frame during reset and again after each step.
            next_frame = torch.minimum(start + t + 1, last)
            if t % replan == 0:
                fut = torch.minimum(next_frame[:, None] + goal_offsets, last[:, None])
                rb = lib.bodies(fut.reshape(-1))
                pts = world_points(rb.pos_w, rb.quat_w, B3).reshape(n, G, 21)
                goal = goal3w_features(torch.cat([cmd.robot_root_pos_w - origins, cmd.robot_root_quat_w], -1), pts)
                plan = policy.sample(goal, unflatten_history(obs["policy"], H), gmask, cfg_scale=cfg_scale, score=score)
            obs, _, terminated, timed_out, _ = env.step(plan[:, t % replan])
            live = alive & (t < horizon)
            if ((terminated | timed_out) & live).any():
                raise RuntimeError("Simulator reset an active clip before its last scheduled observation")
            ref = lib.bodies(next_frame)
            ref_pos_w = ref.pos_w + origins[:, None, :]
            ref_pelvis_quat = ref.quat_w[:, B_PELVIS]
            z = cmd.robot_root_pos_w[:, 2] - origins[:, 2]
            uz = projected_gravity(cmd.robot_root_quat_w)[:, 2]
            ref_up = (ref.pos_w[:, B_PELVIS, 2] > 0.5) & (projected_gravity(ref_pelvis_quat)[:, 2] < -0.5)
            fell = ((z < 0.35) | (1.0 + uz > 0.7)) & ref_up & live
            fall_step[fell] = t + 1
            alive &= ~fell
            measured = live & ~fell
            e = (local_points(cmd.robot_body_pos_w, cmd.robot_body_quat_w) - local_points(ref_pos_w, ref.quat_w)).norm(dim=-1)
            pw = world_points(cmd.robot_body_pos_w, cmd.robot_body_quat_w, B3).reshape(n, 3, 7)[..., :3]
            pr = world_points(ref_pos_w, ref.quat_w, B3).reshape(n, 3, 7)[..., :3]
            dyaw = torch.rad2deg(wrap_to_pi(heading_yaw(cmd.robot_root_quat_w) - heading_yaw(ref_pelvis_quat))).abs()
            err_sum += torch.where(measured[:, None], e, torch.zeros_like(e))
            errw_sum += torch.where(measured[:, None], (pw - pr).norm(dim=-1), torch.zeros_like(e))
            yaw_sum += torch.where(measured, dyaw, torch.zeros_like(dyaw))
            steps += measured.float()
            if t % 100 == 0:
                print(f"  t {t}/{T}: alive {int(alive.sum())}/{n}, {time.time() - t0:.0f} s", flush=True)
        cnt = steps.clamp_min(1)
        err, errw, yaw_err = err_sum / cnt[:, None], errw_sum / cnt[:, None], yaw_sum / cnt
        fell = fall_step >= 0
        valid = steps > 0
        n_measured = int(valid.sum())

        def clip_mean(values):
            return float(values[valid].mean()) if n_measured else None

        s = {"ckpt": str(ckpt), "clips": n, "seconds": seconds, "replan": replan, "cfg_scale": cfg_scale, "score": score,
             "seed": seed, "reference_alignment": "clip_start + executed_steps", "error_frames": "strictly_before_fall",
             "fell": int(fell.sum()), "fall_rate": float(fell.float().mean()),
             "clips_with_error": n_measured, "err_head_m": clip_mean(err[:, 0]), "err_lwrist_m": clip_mean(err[:, 1]),
             "err_rwrist_m": clip_mean(err[:, 2]), "err_mean_m": clip_mean(err), "errw_mean_m": clip_mean(errw),
             "yaw_err_deg": clip_mean(yaw_err),
             "per_clip": [{"name": c.name, "fall_step": int(fall_step[i]), "measured_steps": int(steps[i]),
                           "err": err[i].tolist() if valid[i] else None} for i, c in enumerate(lib.clips)]}
        print(f"\n{n} clips | {seconds} s | replan {replan} | fell {s['fell']} ({100 * s['fall_rate']:.1f}%)")
        if n_measured:
            print(f"3-point position error ({n_measured} clips): own heading frame {s['err_mean_m']:.3f} m "
                  f"(head {s['err_head_m']:.3f}, left wrist {s['err_lwrist_m']:.3f}, right wrist {s['err_rwrist_m']:.3f}), "
                  f"world {s['errw_mean_m']:.3f} m | heading error {s['yaw_err_deg']:.1f} deg")
        out = out or ckpt.parent / f"goal3_eval_matched_{ckpt.stem}_r{replan}_cfg{cfg_scale:g}_{score}_seed{seed}.json"
        Path(out).write_text(json.dumps(s))
        print("saved", out)
    finally:
        env.close()


if __name__ == "__main__":
    tyro.cli(main)
