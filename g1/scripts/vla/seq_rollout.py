"""Closed-loop text -> action rollouts of the sequence policy in the simulator, rendered next to the reference clip.

Every clip starts from its reference first frame (like the BC data); the policy only gets the text and its own state
stream: each step the newest 64-d state is appended to the KV cache, every ``replan`` steps a 16-step chunk is sampled
(T = 1 + score denoising, optional classifier-free guidance with a second null-text cache) and its first ``replan``
actions are executed.

  MUJOCO_GL=egl python scripts/vla/seq_rollout.py --ckpt runs/seq_vla/ckpt_0060000.pt \
      --clips turn_walk_270_001__A053 Jump_002__A017 --texts "turn left and walk" "jump once" --out runs/seq_vla/rollouts
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import BLUE, build_scene, ref_qpos, render  # noqa: E402

from supermimic.envs import SuperMimicEnvCfgArgs, make_env  # noqa: E402
from supermimic.envs.mdp.motion_library import discover_npz  # noqa: E402
from supermimic.kinematics.rotations import projected_gravity  # noqa: E402
from supermimic.vla.obs import STATE_DIM, newest_frame_index  # noqa: E402
from supermimic.vla.seq_data import QwenText  # noqa: E402
from supermimic.vla.model import checkpoint_order  # noqa: E402
from supermimic.vla.seq_model import SeqTarFlowVLA, SeqVLAConfig  # noqa: E402


@torch.no_grad()
def main(ckpt: Path, clips: list[str], out: Path, texts: list[str] | None = None, text_source: str = "short",
         captions: Path = Path("data/text/captions.json"), npz_dir: Path = Path("data/npz/bones_seed"), seconds: float = 8.0,
         replan: int = 1, cfg_scales: tuple[float, ...] = (2.0, 3.0), score: str = "full", device: str = "cuda:0", seed: int = 0,
         render_video: bool = True) -> None:
    """clips: reference clips that give the start pose and the comparison panel. texts: one instruction per clip;
    otherwise the clip's generated caption ``text_source`` (short / medium / detailed). score: "full" | "layerwise"
    (how the denoising score is computed; layerwise only without guidance)."""
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = SeqVLAConfig(**{**ck["config"], "shallow_order": checkpoint_order(ck["config"])})
    model = SeqTarFlowVLA(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    if texts is None:
        cap = json.loads(captions.read_text())
        texts = [cap[c][text_source][0] for c in clips]
    ts, tv = QwenText(device)([[x] for x in texts], cfg.text_len - 1)
    files = [str(f) for f in discover_npz(npz_dir, names=clips)]
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for scale in cfg_scales:
        torch.manual_seed(seed)
        args = SuperMimicEnvCfgArgs(npz_files=files, num_envs=len(files), future_frames=10, episode_length_s=1.0e5, action_noise_std=0.0,
                                    obs_noise=False, reset_noise=False, domain_randomization=False, sampling_mode="start",
                                    record_transitions=False, seed=seed, root_height_threshold=1e9, root_tilt_threshold=1e9)
        env = make_env(args, device=device)
        try:
            cmd = env.command_manager.get_term("motion")
            lib = cmd.library
            n = lib.num_clips
            order = [c.name for c in lib.clips]
            idx = [clips.index(o) for o in order]
            ids = torch.arange(n, device=device)
            cmd.forced_frame[:] = lib.clip_start[ids]
            obs, _ = env.reset()
            origins = env.scene.env_origins
            cols = newest_frame_index(10).to(device)
            c = model.prefill(ts[idx, 0], tv[idx, 0])
            cu = model.prefill(torch.zeros_like(ts[idx, 0]), torch.zeros_like(tv[idx, 0])) if scale > 1.0 else None
            horizon = torch.minimum(lib.clip_len[ids] - 1, torch.full_like(ids, int(seconds * 50)))  # the env resets at the clip end
            T = int(horizon.max())
            traj, fall = [], torch.full((n,), -1, dtype=torch.long, device=device)
            for t in range(T):
                s = obs["policy"][:, cols][:, :STATE_DIM].float()[:, None]
                model.append_states(c, s, t)
                if cu is not None:
                    model.append_states(cu, s, t)
                if t % replan == 0:
                    plan = model.sample_chunk(c, t, caches_u=cu, cfg_scale=scale, score=score)
                obs, _, _, _, _ = env.step(plan[:, t % replan])
                traj.append(torch.cat([cmd.robot_root_pos_w - origins, cmd.robot_root_quat_w, cmd.robot_joint_pos], -1).cpu())
                z = cmd.robot_root_pos_w[:, 2] - origins[:, 2]
                uz = projected_gravity(cmd.robot_root_quat_w)[:, 2]
                fell = ((z < 0.35) | (1.0 + uz > 0.7)) & (fall < 0) & (t < horizon)
                fall[fell] = t + 1
            traj = torch.stack(traj, 1).numpy()
            for i, name in enumerate(order):
                results.setdefault(name, {})[f"cfg{scale:g}"] = {"traj": traj[i, : int(horizon[i])], "fall": int(fall[i])}
            print(f"cfg {scale:g}: fell {int((fall >= 0).sum())}/{n}", flush=True)
        finally:
            env.close()
    np.savez_compressed(out / "rollouts.npz", **{f"{k}__{s}": v[s]["traj"] for k, v in results.items() for s in v})
    (out / "rollouts.json").write_text(json.dumps({k: {"text": texts[clips.index(k)], **{s: v[s]["fall"] for s in v}} for k, v in results.items()}, indent=1))
    if render_video:
        scene = build_scene(400, 400)
        for name, v in results.items():
            txt = texts[clips.index(name)]
            # Both panels start after the first control step; frame 0 is the reset pose.
            reference = ref_qpos(npz_dir, name)[1 : 1 + int(seconds * 50)]
            panels = [{"label": "Reference clip", "q": reference, "rgba": BLUE, "text": txt}]
            for s, r in v.items():
                panels.append({"label": f"Policy from text ({s.replace('cfg', 'CFG ')})", "q": r["traj"].astype(np.float64), "fall": r["fall"], "text": txt})
            render(panels, scene, out / f"{name}.mp4", 400, 400, first_step=1)
            print("rendered", name, flush=True)


if __name__ == "__main__":
    tyro.cli(main)
