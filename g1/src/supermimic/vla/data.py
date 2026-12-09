"""GPU-resident BC windows for the 3-point tracking policy, from the shards of scripts/vla/gen_bc_data.py and the
3-point world tables of scripts/vla/make_goal3.py.

A sample is (goal (G, 27), obs_{t-H+1..t} (H, 93), action chunk a_{t..t+K-1} (K, 29)) from one tracker episode. The
goal = the reference's 3-point targets of frames t+1 .. t+G (clamped at the episode end) in the robot's pelvis heading
frame at t. Windows are drawn only where the whole chunk lies inside the episode; episodes the tracker failed are dropped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from supermimic.vla.goal3 import goal3w_features


class Goal3Windows:
    def __init__(self, shards: list[Path], history: int = 10, chunk: int = 16, goal_frames: int = 16,
                 device: str = "cuda:0", seed: int = 0):
        self.H, self.K, self.G, self.device = history, chunk, goal_frames, device
        self.g = torch.Generator(device=device).manual_seed(seed)
        obs, act, ep, goal, root = [], [], [], [], []
        ep_off = 0
        for s in shards:
            d = torch.load(s, weights_only=False)
            keep = ~d["failed"][d["episode"].long()]  # drop failed tracker episodes
            e, f = d["episode"][keep].long(), d["frame"][keep].long()
            order = torch.argsort(e * (1 << 22) + f)
            obs.append(d["obs"][keep][order])
            act.append(d["action"][keep][order])
            root.append(d["root"][keep][order])
            goal.append(torch.load(Path(s).parent / f"goal3w_{Path(s).stem}.pt", weights_only=False)["goal3w"][keep][order])
            ep.append(e[order] + ep_off)
            ep_off += len(d["clips"])
        act_cpu = torch.cat(act)
        a32 = act_cpu.float()  # statistics on the CPU in fp32
        self.act_mean, self.act_std = a32.mean(0).to(device), a32.std(0).clamp_min(1e-3).to(device)
        del a32
        self.obs = torch.cat(obs).to(device)  # (N, 93) fp16
        self.act = act_cpu.to(device)  # (N, 29) fp16
        self.goal = torch.cat(goal).to(device)  # (N, 21) fp32 world table of the reference's 3 points
        self.root = torch.cat(root).to(device)  # (N, 7) robot pelvis position + quaternion
        e_np = torch.cat(ep).numpy()
        bounds = np.flatnonzero(np.diff(e_np)) + 1
        starts = np.concatenate([[0], bounds])
        lens = np.diff(np.concatenate([starts, [len(e_np)]]))
        row_end = np.repeat(starts + lens, lens)
        self.row_start = torch.as_tensor(np.repeat(starts, lens), device=device)
        self.row_end = torch.as_tensor(row_end, device=device)
        idx = np.arange(len(e_np))
        self.valid_rows = torch.as_tensor(idx[idx + chunk <= row_end], device=device)  # whole chunk inside the episode
        print(f"Goal3Windows: {len(e_np)} steps, {len(starts)} episodes, {len(self.valid_rows)} windows", flush=True)

    def batch(self, b: int) -> dict:
        r = self.valid_rows[torch.randint(len(self.valid_rows), (b,), device=self.device, generator=self.g)]
        hist = r[:, None] + torch.arange(-self.H + 1, 1, device=self.device)
        hist = torch.maximum(hist, self.row_start[r][:, None])  # back-fill with the episode's first frame
        fut = r[:, None] + torch.arange(self.K, device=self.device)
        fut_g = torch.minimum(r[:, None] + torch.arange(1, self.G + 1, device=self.device), self.row_end[r][:, None] - 1)
        return {"obs": self.obs[hist].float(), "actions": self.act[fut].float(),
                "goal": goal3w_features(self.root[r].float(), self.goal[fut_g].float())}
