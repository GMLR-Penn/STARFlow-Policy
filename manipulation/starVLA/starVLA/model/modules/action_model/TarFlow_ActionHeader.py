"""TarFlow / STARFlow action head: everything of the flow that lives outside the VLM.

The action chunk (K steps x A dims) is modelled by an autoregressive normalizing flow with exact likelihood.
Encode direction (training):  x --shallow blocks--> u --deep block--> z ~ N(0, I).  The deep block IS the VLM
(see QwenTarFlow): chunk token j enters the VLM sequence as deep_in(u_{j-1}) (a learned SOS at j = 0) and the VLM
hidden state at that position gives the affine parameters (mu_j, sigma_j) of u_j. This module holds

  * the shallow AF blocks: unconditional, chunk-local, alternating scan direction; sandwich RMSNorm, 1-D RoPE,
    SwiGLU (8/3 h), head_dim 128, fp32 residual stream;
  * the affine heads: sigma = softplus(s + softplus^-1(1)) + sigma_floor with a zero-initialised projection
    (identity flow at init); mu / sigma / z / log-det are computed in fp32, no clipping;
  * the deep block's input projection, SOS vector and output affine head (VLM hidden size);
  * the per-dim standardisation: the data pipeline delivers min-max normalised actions, the flow works on
    (a - mean) / std, so the data noise sigma is in std units.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

LOG_2PI = math.log(2.0 * math.pi)
INV_SOFTPLUS_ONE = math.log(math.e - 1.0)
HEAD_DIM = 128


def rope_cos_sin(n: int, dim: int, theta: float, device, dtype) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    ang = torch.arange(n, device=device, dtype=torch.float32)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    d = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., d:], x[..., :d]], -1) * sin


class Layer(nn.Module):
    """Sandwich-norm transformer layer with an fp32 residual stream."""

    def __init__(self, hidden: int, ffn: int, eps: float):
        super().__init__()
        self.n1, self.n1b, self.n2, self.n2b = (nn.RMSNorm(hidden, eps=eps) for _ in range(4))
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.w1 = nn.Linear(hidden, 2 * ffn, bias=False)
        self.w2 = nn.Linear(ffn, hidden, bias=False)
        self.heads = hidden // HEAD_DIM

    def forward(self, x: Tensor, mask: Tensor | None, cos: Tensor, sin: Tensor, cache: dict | None = None) -> Tensor:
        b, n, h = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, h)
        x = x + self.n1b(self.o(a)).float()
        g, u = self.w1(self.n2(x)).chunk(2, -1)
        return x + self.n2b(self.w2(F.silu(g) * u)).float()


class AffineHead(nn.Module):
    """hidden -> (mu, sigma) per action scalar; identity at init."""

    def __init__(self, hidden: int, dim: int, sigma_floor: float):
        super().__init__()
        self.proj = nn.Linear(hidden, 2 * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.floor = sigma_floor

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        mu, s = self.proj(h).float().chunk(2, -1)
        return mu, F.softplus(s + INV_SOFTPLUS_ONE) + self.floor


def guided(mu_c, sig_c, mu_u, sig_u, omega: float):
    """Classifier-free guidance of two Gaussians, STARFlow Prop. 2 (omega = cfg_scale - 1)."""
    if omega == 0.0:
        return mu_c, sig_c
    s = (sig_c.square() / sig_u.square()).clamp(0.0, 1.0)
    denom = 1.0 + omega - omega * s
    return mu_c + (omega * s / denom) * (mu_c - mu_u), sig_c / denom.sqrt()


class ShallowBlock(nn.Module):
    """Unconditional affine AR block over the K chunk tokens (one token = one A-dim action step; no AR inside a token)."""

    def __init__(self, dim: int, chunk: int, hidden: int, ffn: int, layers: int, reverse: bool, sigma_floor: float,
                 eps: float, rope_theta: float, sos_init_std: float):
        super().__init__()
        self.reverse, self.rope_theta = reverse, rope_theta
        self.inp = nn.Linear(dim, hidden)
        self.sos = nn.Parameter(torch.randn(hidden) * sos_init_std)
        self.layers = nn.ModuleList(Layer(hidden, ffn, eps) for _ in range(layers))
        self.norm = nn.RMSNorm(hidden, eps=eps)
        self.head = AffineHead(hidden, dim, sigma_floor)
        self.register_buffer("causal", torch.tril(torch.ones(chunk, chunk, dtype=torch.bool)), persistent=False)

    def _order(self, x: Tensor) -> Tensor:
        return x.flip(1) if self.reverse else x

    def _start_token(self, batch_size: int) -> Tensor:
        return self.sos.expand(batch_size, 1, -1).float()

    def params(self, xs: Tensor) -> tuple[Tensor, Tensor]:
        """xs (B, K, A) in scan order -> mu, sigma (B, K, A); slot j sees x_{<j}."""
        b, k, _ = xs.shape
        h = torch.cat([self._start_token(b), self.inp(xs[:, :-1]).float()], 1)
        cos, sin = rope_cos_sin(k, HEAD_DIM, self.rope_theta, xs.device, h.dtype)
        for layer in self.layers:
            h = layer(h, self.causal[:k, :k], cos, sin)
        return self.head(self.norm(h))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Encode: x -> y = (x - mu(x_<)) / sigma(x_<), log|det dy/dx| (B,)."""
        xs = self._order(x.float())
        mu, sigma = self.params(xs)
        return self._order((xs - mu) / sigma), -torch.log(sigma).sum((1, 2))

    @torch.no_grad()
    def inverse(self, y: Tensor) -> Tensor:
        """Decode in scan order, caching each layer's keys and values for this chunk."""
        ys = self._order(y.float())
        batch_size, length, _ = ys.shape
        cos, sin = rope_cos_sin(length, HEAD_DIM, self.rope_theta, ys.device, ys.dtype)
        caches = [{} for _ in self.layers]
        xs = torch.empty_like(ys)
        for j in range(length):
            h = self._start_token(batch_size) if j == 0 else self.inp(xs[:, j - 1 : j]).float()
            for layer, cache in zip(self.layers, caches):
                h = layer(h, None, cos[j : j + 1], sin[j : j + 1], cache)
            mu, sigma = self.head(self.norm(h))
            xs[:, j] = ys[:, j] * sigma[:, 0] + mu[:, 0]
        return self._order(xs)

    def score(self, x: Tensor, s_y: Tensor) -> Tensor:
        """Layer-wise score hand-off through this block. x = inverse(y) is the block's decoded output and s_y the score
        with respect to its input y; returns s_x = J(x)^T s_y + grad_x log|det J(x)| with J = dy/dx: one forward
        (re-encode x) and one backward (a vector-Jacobian product) of this block alone."""
        with torch.enable_grad():
            x = x.detach().float().requires_grad_(True)
            y, logdet = self.forward(x)
            (s_x,) = torch.autograd.grad((s_y.detach().float() * y).sum() + logdet.sum(), x)
        return s_x


def resolve_shallow_order(count: int, order: str | None = None) -> str:
    """One scan per shallow block, in decode order. Alternate from reverse by default."""
    if order is None:
        order = ("RF" * count)[:count]
    if not isinstance(order, str):
        raise ValueError("shallow_order must be a string of F/R directions")
    order = "".join(order.split()).upper()
    if len(order) != count or set(order) - {"F", "R"}:
        raise ValueError(f"shallow_order must contain {count} F/R directions, got {order!r}")
    return order


def checkpoint_order(action_model) -> str:
    """Before shallow_order, blocks alternated F,R,... in encoding order."""
    count = int(action_model.get("shallow_blocks", 3))
    return resolve_shallow_order(count, action_model.get("shallow_order", ("FR" * count)[:count][::-1]))


def restore_training_order(cfg, output_dir: Path) -> None:
    """Resolve checkpoint scans before starVLA overwrites the run's config files."""
    from omegaconf import OmegaConf

    steps = any((output_dir / "checkpoints").glob("steps_*"))
    final = any((output_dir / "final_model" / f).is_file() for f in ("pytorch_model.pt", "model.safetensors"))
    runs = [output_dir] if steps or final else []
    source = cfg.trainer.get("pretrained_checkpoint")
    modules = cfg.trainer.get("reload_modules")
    # The trainer prefers auto-resume, then falls back to an explicit warm start.
    if source and not (steps and cfg.trainer.get("is_resume", False)):
        if not modules or any(m.strip() == "action_model" or m.strip().startswith("action_model.shallow") for m in modules.split(",")):
            runs.append(Path(source).resolve().parent.parent)

    for run in runs:
        action = cfg.framework.action_model
        path = next((run / name for name in ("config.yaml", "config.full.yaml") if (run / name).is_file()), None)
        if path is None:
            if run == output_dir and action.get("shallow_order") is None:
                raise ValueError(f"Missing config for {run}. Specify shallow_order to restore the run.")
            continue
        framework = OmegaConf.load(path).framework
        if framework.get("name") != "QwenTarFlow":
            continue
        saved = checkpoint_order(framework.action_model)
        if action.get("shallow_order") is not None and resolve_shallow_order(len(saved), action.shallow_order) != saved:
            raise ValueError(f"Existing run uses shallow_order={saved}. Choose a new run_id to change it.")
        action.shallow_order = saved


class TarFlowActionHead(nn.Module):
    """Everything of the flow except the VLM deep block; lives under ``framework.action_model`` (action-head LR group)."""

    def __init__(self, cfg, vlm_hidden: int):
        super().__init__()
        a = cfg.framework.action_model
        self.dim, self.chunk = int(a.action_dim), int(a.action_horizon)
        self.sigma = float(a.get("sigma", 0.1))
        floor, eps = float(a.get("sigma_floor", 1e-4)), float(a.get("norm_eps", 1e-6))
        hidden = int(a.get("shallow_hidden", 1024))
        ffn = int(a.get("shallow_ffn", 2736))
        order = resolve_shallow_order(int(a.get("shallow_blocks", 3)), a.get("shallow_order"))
        a.shallow_order = order  # Save the resolved order in the run's config.yaml.
        # ModuleList indices follow encoding, the reverse of sampling.
        self.shallow = nn.ModuleList(
            ShallowBlock(self.dim, self.chunk, hidden, ffn, int(a.get("shallow_layers", 3)), reverse=scan == "R",
                         sigma_floor=floor, eps=eps, rope_theta=float(a.get("rope_theta", 512.0)),
                         sos_init_std=float(a.get("sos_init_std", 0.02)))
            for scan in reversed(order)
        )
        self.deep_in = nn.Linear(self.dim, vlm_hidden)
        self.deep_sos = nn.Parameter(torch.randn(vlm_hidden) * float(a.get("sos_init_std", 0.02)))
        self.deep_head = AffineHead(vlm_hidden, self.dim, floor)
        self.register_buffer("act_mean", torch.zeros(self.dim))
        self.register_buffer("act_std", torch.ones(self.dim))
        path = a.get("norm_stats_path", None)
        if path:
            with open(path) as f:
                st = json.load(f)
            if "chunk" in st and int(st["chunk"]) != self.chunk:
                raise ValueError(f"{path}: statistics use horizon {st['chunk']}, model uses {self.chunk}")
            mean = torch.as_tensor(st["mean"], dtype=torch.float32)
            std = torch.as_tensor(st["std"], dtype=torch.float32)
            if mean.shape != (self.dim,) or std.shape != (self.dim,):
                raise ValueError(f"{path}: expected {self.dim} means and standard deviations")
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
                raise ValueError(f"{path}: expected finite means and strictly positive finite standard deviations")
            self.act_mean.copy_(mean)
            self.act_std.copy_(std)

    def standardize(self, a_mm: Tensor) -> Tensor:
        return (a_mm.float() - self.act_mean) / self.act_std

    def destandardize(self, x: Tensor) -> Tensor:
        return x * self.act_std + self.act_mean

    def shallow_forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logdet = torch.zeros(x.shape[0], device=x.device)
        for blk in self.shallow:
            x, ld = blk(x)
            logdet = logdet + ld
        return x, logdet

    @torch.no_grad()
    def shallow_inverse(self, u: Tensor) -> Tensor:
        for blk in reversed(self.shallow):
            u = blk.inverse(u)
        return u

    def deep_inputs(self, u: Tensor) -> Tensor:
        """u (B, K, A) deep-block inputs -> (B, K, H) placeholder embeddings [sos, in(u_0) .. in(u_{K-2})]."""
        b = u.shape[0]
        return torch.cat([self.deep_sos.expand(b, 1, -1).float(), self.deep_in(u[:, :-1]).float()], 1)

    def nll(self, z: Tensor, logdet: Tensor) -> Tensor:
        """Exact NLL per scalar of the standardised noisy chunk + log std (= min-max-normalised units). (B,)"""
        n = z.shape[1] * z.shape[2]
        return (0.5 * z.square().sum((1, 2)) - logdet + 0.5 * n * LOG_2PI) / n + torch.log(self.act_std).mean()
