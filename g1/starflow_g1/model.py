"""TarFlow / STARFlow policy for the Unitree G1: an exact-likelihood autoregressive normalizing flow over an action
chunk a_{t:t+K} (K x 29 joint targets), conditioned on a short sequence of condition tokens and the proprio history.

  * blocks: S shallow AF blocks (chunk-local, unconditional, alternating scan direction) then ONE deep AF block
    (forward in time) that reads the context prefix [null slot | condition tokens | obs history]; every block is a
    transformer whose input at slot j is the previous token x_{j-1} (SOS at the chunk start) and whose output is a
    per-token affine (mu, sigma) over the 29 action scalars of x_j -- no autoregression inside a token;
  * transformer layer: sandwich RMSNorm, RoPE (1-D over slots), head_dim 128, SwiGLU FFN (8/3 h);
  * affine head: sigma = softplus(s + softplus^-1(1)) + sigma_floor, zero-initialised (identity flow at init), no upper
    bound; mu / sigma / z / log-det in fp32;
  * data noise sigma on the per-dim-standardised actions; sampling at T = 1 with classifier-free guidance in the deep
    block (STARFlow Prop. 2) and one score-denoising (Tweedie) step x + sigma^2 grad log p(x) under the model's own
    density. The score comes from differentiating the whole flow at x ("full") or block by block along the decode,
    one forward and one backward per block ("layerwise").

The condition tokens are called "text" throughout (config fields, parameter names): any per-token condition of width
text_dim works. For 3-point tracking they are the goal frames (goal3.py: 16 frames x 27-d); the whole condition is
dropped with probability text_dropout in training (all tokens masked), which gives the unconditional branch.
The sequence model for text -> action (seq_model.py) reuses the layer, the affine head and the AF block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn

LOG_2PI = math.log(2.0 * math.pi)
INV_SOFTPLUS_ONE = math.log(math.e - 1.0)
HEAD_DIM = 128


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


def checkpoint_order(config: dict, requested: str | None = None) -> str:
    """Old checkpoints stored blocks in alternating F,R,... encoding order."""
    count = config.get("shallow_blocks", 3)
    saved = config.get("shallow_order", ("FR" * count)[:count][::-1])
    order = resolve_shallow_order(count, saved)
    if requested is not None and resolve_shallow_order(count, requested) != order:
        raise ValueError(f"Requested shallow_order {requested!r} differs from checkpoint {order!r}")
    return order


@dataclass
class VLAConfig:
    act_dim: int = 29
    chunk: int = 16
    obs_dim: int = 93
    history: int = 10
    text_dim: int = 1024  # width of a condition token
    text_tokens: int = 32  # max condition tokens in the prefix (padded; key-masked)
    hidden: int = 1024
    ffn_dim: int = 2736  # 8/3 h rounded to 16
    shallow_blocks: int = 3
    shallow_layers: int = 2
    deep_layers: int = 8  # = hidden / 128
    sigma: float = 0.05  # data noise on the standardised actions
    sigma_floor: float = 1.0e-4
    sos_init_std: float = 0.02
    rope_theta: float = 512.0
    norm_eps: float = 1.0e-6
    text_dropout: float = 0.1  # probability of dropping the whole condition (classifier-free guidance)
    grad_checkpoint: bool = False  # recompute each transformer layer in backward (big models)
    # previous-action dims (the last 29 of each 93-d obs frame) kept only in the newest `obs_action_frames` history
    # frames and zeroed in older ones; -1 = keep all, 0 = the policy sees no past action at all
    obs_action_frames: int = -1
    shallow_order: str | None = None  # sampling order after the forward deep block

    def __post_init__(self):
        self.shallow_order = resolve_shallow_order(self.shallow_blocks, self.shallow_order)

    @property
    def heads(self) -> int:
        assert self.hidden % HEAD_DIM == 0
        return self.hidden // HEAD_DIM


# geometry per width: deep layers = hidden / 128, ffn = 8/3 h rounded up to 16
LADDER = {
    1024: dict(hidden=1024, ffn_dim=2736, deep_layers=8),
    1536: dict(hidden=1536, ffn_dim=4096, deep_layers=12),
    2048: dict(hidden=2048, ffn_dim=5472, deep_layers=16),
}


# ---------------------------------------------------------------- transformer pieces (sandwich norm, RoPE, SwiGLU)
def rope_cos_sin(n: int, dim: int, theta: float, device, dtype) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    ang = torch.arange(n, device=device, dtype=torch.float32)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x (B, H, N, D)."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = torch.cat([-x2, x1], -1)
    return x * cos + rot * sin


class Layer(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        h = cfg.hidden
        self.n1, self.n1b, self.n2, self.n2b = (nn.RMSNorm(h, eps=cfg.norm_eps) for _ in range(4))
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.o = nn.Linear(h, h, bias=False)
        self.w1 = nn.Linear(h, 2 * cfg.ffn_dim, bias=False)
        self.w2 = nn.Linear(cfg.ffn_dim, h, bias=False)
        self.heads = cfg.heads

    def forward(self, x: Tensor, mask: Tensor, cos: Tensor, sin: Tensor, cache: dict | None = None) -> Tensor:
        """Full pass; with ``cache`` the post-RoPE keys / values of these positions are appended (prefill / decode step).
        When the cache already holds earlier positions, x are the NEW positions and attend to cached + new keys
        (mask covers all keys)."""
        b, n, h = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, h)  # mask True = attend
        x = x + self.n1b(self.o(a))
        g, u = self.w1(self.n2(x)).chunk(2, -1)
        return x + self.n2b(self.w2(F.silu(g) * u))


class Transformer(nn.Module):
    def __init__(self, cfg: VLAConfig, layers: int):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(layers))
        self.norm = nn.RMSNorm(cfg.hidden, eps=cfg.norm_eps)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        cos, sin = rope_cos_sin(x.shape[1], HEAD_DIM, self.cfg.rope_theta, x.device, x.dtype)
        for layer in self.layers:
            if self.cfg.grad_checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(layer, x, mask, cos, sin, use_reentrant=False)
            else:
                x = layer(x, mask, cos, sin)
        return self.norm(x)


class AffineHead(nn.Module):
    """hidden -> (mu, sigma); identity at init; sigma = softplus(s + softplus^-1(1)) + floor, fp32."""

    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.hidden, 2 * cfg.act_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.floor = cfg.sigma_floor

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        out = self.proj(h)
        if out.dtype in (torch.bfloat16, torch.float16):
            out = out.float()
        mu, s = out.chunk(2, -1)
        sigma = F.softplus(s + INV_SOFTPLUS_ONE) + self.floor
        return mu, sigma


def guided(mu_c, sig_c, mu_u, sig_u, omega: float):
    """Classifier-free guidance of two Gaussians, STARFlow Prop. 2 (omega = cfg_scale - 1)."""
    if omega == 0.0:
        return mu_c, sig_c
    s = (sig_c.square() / sig_u.square()).clamp(0.0, 1.0)
    denom = 1.0 + omega - omega * s
    return mu_c + (omega * s / denom) * (mu_c - mu_u), sig_c / denom.sqrt()


# ---------------------------------------------------------------- AF blocks
class AFBlock(nn.Module):
    """Affine autoregressive block over the K chunk tokens. ``prefix`` context tokens (deep block only) precede the
    shifted chunk tokens in the transformer sequence; context rows attend among themselves, chunk slot j attends to
    the whole prefix and chunk slots <= j (slot j holds x_{j-1}, so (mu_j, sigma_j) depend on x_{<j} only)."""

    def __init__(self, cfg: VLAConfig, layers: int, reverse: bool, prefix: int):
        super().__init__()
        self.cfg, self.reverse, self.prefix = cfg, reverse, prefix
        self.inp = nn.Linear(cfg.act_dim, cfg.hidden)
        self.sos = nn.Parameter(torch.randn(cfg.hidden) * cfg.sos_init_std)
        self.net = Transformer(cfg, layers)
        self.head = AffineHead(cfg)
        k, c = cfg.chunk, prefix
        n = c + k
        allow = torch.zeros(n, n, dtype=torch.bool)
        allow[:c, :c] = True
        allow[c:, :c] = True
        allow[c:, c:] = torch.tril(torch.ones(k, k, dtype=torch.bool))
        self.register_buffer("allow", allow, persistent=False)

    def _order(self, x: Tensor) -> Tensor:
        return x.flip(1) if self.reverse else x

    def params(self, xs: Tensor, ctx: Tensor | None, ctx_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """xs (B, K, A) in scan order -> mu, sigma (B, K, A) fp32. ctx (B, P, hidden) prefix with key mask ctx_mask
        (B, P) bool (False = padding, never attended)."""
        b = xs.shape[0]
        w = self.inp.weight.dtype
        shifted = torch.cat([self.sos.expand(b, 1, -1).to(w), self.inp(xs[:, :-1].to(w))], 1)
        if ctx is None:
            h = self.net(shifted, self.allow[None, None])
        else:
            seq = torch.cat([ctx, shifted], 1)
            key_ok = torch.cat([ctx_mask, torch.ones(b, xs.shape[1], dtype=torch.bool, device=xs.device)], 1)  # (B, N)
            h = self.net(seq, self.allow[None, None] & key_ok[:, None, None, :])
        return self.head(h[:, self.prefix:])

    def forward(self, x: Tensor, ctx: Tensor | None, ctx_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Encode: x -> y = (x - mu(x_<)) / sigma(x_<), log|det dy/dx| (B,)."""
        xs = self._order(x)
        if xs.dtype in (torch.bfloat16, torch.float16):
            xs = xs.float()
        mu, sigma = self.params(xs, ctx, ctx_mask)
        z = (xs - mu) / sigma
        return self._order(z), -torch.log(sigma).sum((1, 2))

    @torch.no_grad()
    def inverse(self, z: Tensor, ctx: Tensor | None, ctx_mask: Tensor | None = None, ctx_u: Tensor | None = None,
                mask_u: Tensor | None = None, omega: float = 0.0) -> Tensor:
        """Decode y -> x, one token at a time. With ctx_u and omega > 0 the unconditional branch guides the conditional
        one (Prop. 2); otherwise the decode runs on per-layer key / value caches."""
        if ctx_u is None or omega <= 0.0:
            return self._inverse_cached(z, ctx, ctx_mask)
        zs = self._order(z)
        if zs.dtype in (torch.bfloat16, torch.float16):
            zs = zs.float()
        xs = torch.zeros_like(zs)
        for j in range(zs.shape[1]):
            mu, sigma = self.params(xs, ctx, ctx_mask)
            mu_u, sig_u = self.params(xs, ctx_u, mask_u)
            mu, sigma = guided(mu, sigma, mu_u, sig_u, omega)
            xs[:, j] = zs[:, j] * sigma[:, j] + mu[:, j]
        return self._order(xs)

    def _inverse_cached(self, z: Tensor, ctx: Tensor | None, ctx_mask: Tensor | None = None) -> Tensor:
        """The prefix (context rows attend only among themselves) is run once, then every chunk slot is one cached step."""
        zs = self._order(z).float()
        b, k, _ = zs.shape
        w = self.inp.weight.dtype
        net = self.net
        p = self.prefix if ctx is not None else 0
        dt = ctx.dtype if ctx is not None else w
        cos, sin = rope_cos_sin(p + k, HEAD_DIM, self.cfg.rope_theta, zs.device, dt)
        caches = [dict() for _ in net.layers]
        key_ok = ctx_mask if p else torch.ones(b, 0, dtype=torch.bool, device=zs.device)
        if p:
            h = ctx
            m = (self.allow[:p, :p][None] & key_ok[:, None, :])[:, None]  # (B, 1, P, P)
            for layer, c in zip(net.layers, caches):
                h = layer(h, m, cos[:p], sin[:p], cache=c)
        xs = torch.zeros_like(zs)
        tok = self.sos.expand(b, 1, -1).to(w if ctx is None else dt)
        for j in range(k):
            m = torch.cat([key_ok, torch.ones(b, j + 1, dtype=torch.bool, device=zs.device)], 1)[:, None, None, :]
            h = tok
            for layer, c in zip(net.layers, caches):
                h = layer(h, m, cos[p + j : p + j + 1], sin[p + j : p + j + 1], cache=c)
            mu, sigma = self.head(net.norm(h))
            xs[:, j] = zs[:, j] * sigma[:, 0] + mu[:, 0]
            tok = self.inp(xs[:, j : j + 1].to(w)).to(tok.dtype)
        return self._order(xs)

    def score(self, x: Tensor, s_y: Tensor, ctx: Tensor | None = None, ctx_mask: Tensor | None = None) -> Tensor:
        """Layer-wise score hand-off through this block. x = inverse(y) is the block's decoded output and s_y the score
        with respect to its input y; returns s_x = J(x)^T s_y + grad_x log|det J(x)| with J = dy/dx: one forward
        (re-encode x) and one backward (a vector-Jacobian product) of this block alone."""
        with torch.enable_grad():
            x = x.detach().float().requires_grad_(True)
            y, logdet = self.forward(x, ctx, ctx_mask)
            (s_x,) = torch.autograd.grad((s_y.detach().float() * y).sum() + logdet.sum(), x)
        return s_x


# ---------------------------------------------------------------- the policy
def make_shallow_blocks(cfg: VLAConfig) -> nn.ModuleList:
    # ModuleList indices follow encoding, the reverse of sampling.
    return nn.ModuleList(AFBlock(cfg, cfg.shallow_layers, reverse=scan == "R", prefix=0)
                         for scan in reversed(cfg.shallow_order))


class TarFlowVLA(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.cfg = cfg
        self.text = nn.Linear(cfg.text_dim, cfg.hidden)
        self.null_text = nn.Parameter(torch.randn(cfg.hidden) * cfg.sos_init_std)  # always-present slot; the only condition token when dropped
        self.obs = nn.Linear(cfg.obs_dim, cfg.hidden)
        self.shallow = make_shallow_blocks(cfg)
        self.deep = AFBlock(cfg, cfg.deep_layers, reverse=False, prefix=1 + cfg.text_tokens + cfg.history)
        self.register_buffer("act_mean", torch.zeros(cfg.act_dim))
        self.register_buffer("act_std", torch.ones(cfg.act_dim))

    def context(self, text: Tensor, obs: Tensor, text_mask: Tensor) -> tuple[Tensor, Tensor]:
        """text (B, L, text_dim) condition tokens, text_mask (B, L) bool (valid tokens; all False = no condition),
        obs (B, H, obs_dim) -> prefix (B, 1+L+H, hidden) = [null slot | condition tokens | obs] and its key mask."""
        b = obs.shape[0]
        k, h = self.cfg.obs_action_frames, obs.shape[1]
        if 0 <= k < h:  # obs is oldest first: keep the action term of the newest k frames only
            keep = (torch.arange(h, device=obs.device) >= h - k).to(obs.dtype)[:, None]
            obs = torch.cat([obs[..., : -self.cfg.act_dim], obs[..., -self.cfg.act_dim :] * keep], -1)
        null = self.null_text.expand(b, 1, -1).to(obs.dtype)
        ctx = torch.cat([null, self.text(text), self.obs(obs)], 1)
        ok = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=obs.device), text_mask,
                        torch.ones(b, obs.shape[1], dtype=torch.bool, device=obs.device)], 1)
        return ctx, ok

    def normalize(self, a: Tensor) -> Tensor:
        return (a - self.act_mean) / self.act_std

    def denormalize(self, x: Tensor) -> Tensor:
        return x * self.act_std + self.act_mean

    def forward(self, x: Tensor, ctx: Tensor, ctx_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Encode the standardised chunk: x -> z, log-det (B,)."""
        logdet = torch.zeros(x.shape[0], device=x.device)
        for blk in self.shallow:
            x, ld = blk(x, None)
            logdet = logdet + ld
        x, ld = self.deep(x, ctx, ctx_mask)
        return x, logdet + ld

    def nll(self, actions: Tensor, text: Tensor, obs: Tensor, text_mask: Tensor) -> tuple[Tensor, dict]:
        """Exact NLL per scalar of the standardised chunk noised with std cfg.sigma (+ the constant standardisation
        log-Jacobian, so the value is in raw action units)."""
        x = self.normalize(actions)
        x = x + self.cfg.sigma * torch.randn_like(x)
        ctx, ok = self.context(text, obs, text_mask)
        z, logdet = self(x, ctx, ok)
        n = x.shape[1] * x.shape[2]
        z2 = 0.5 * z.square().sum((1, 2))
        nll = (z2 - logdet + 0.5 * n * LOG_2PI) / n + torch.log(self.act_std).mean()
        return nll.mean(), {"z2": (z2 / n).mean().detach(), "neg_logdet": (-logdet / n).mean().detach()}

    @torch.no_grad()
    def sample(self, text: Tensor, obs: Tensor, text_mask: Tensor, cfg_scale: float = 1.0, denoise: bool = True,
               score: str = "full") -> Tensor:
        """One chunk per context at T = 1, raw action units (B, K, A). cfg_scale > 1 guides the deep block with the
        no-condition branch (Prop. 2). denoise: one Tweedie step x + sigma^2 * score with the score of the conditional
        density, computed at the final x through the whole flow (score "full") or handed from block to block along the
        decode ("layerwise", no guidance)."""
        assert score in ("full", "layerwise")
        b = obs.shape[0]
        ctx, ok = self.context(text, obs, text_mask)
        if cfg_scale > 1.0:
            ctx_u, ok_u = self.context(text, obs, torch.zeros_like(text_mask))
        else:
            ctx_u, ok_u = None, None
        layerwise = denoise and score == "layerwise"
        if layerwise and cfg_scale > 1.0:
            raise NotImplementedError("layerwise score with guidance: the guided deep block reads both branches")
        z = torch.randn(b, self.cfg.chunk, self.cfg.act_dim, device=obs.device)
        x = self.deep.inverse(z, ctx, ok, ctx_u, ok_u, cfg_scale - 1.0)
        s = self.deep.score(x, -z, ctx, ok) if layerwise else None  # the base score s_z = -z enters the deep block
        for blk in reversed(self.shallow):
            x = blk.inverse(x, None)
            s = blk.score(x, s) if layerwise else None
        if denoise:
            s = s if layerwise else self.score_full(x, ctx, ok)
            if not torch.isfinite(s).all():
                raise RuntimeError("non-finite score in the denoising step")
            x = x + self.cfg.sigma**2 * s
        return self.denormalize(x)

    def score_full(self, x: Tensor, ctx: Tensor, ctx_mask: Tensor) -> Tensor:
        """grad_x log p(x | context): one pass of the whole flow at x and one backward through all of it."""
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            z, logdet = self(x, ctx, ctx_mask)
            logp = (-0.5 * z.square().sum((1, 2)) + logdet).sum()
            (score,) = torch.autograd.grad(logp, x)
        return score
