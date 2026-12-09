"""Sequence TarFlow policy (text -> action): whole-clip context (text + state stream) with many action-chunk queries
per clip, sequence-packed.

Packed sequence layout (fixed sizes, so flex attention compiles once):

    [ text: S slots x Lt ] [ states: Ls ] [ chunks: C x K ]

* text slot s = [null | Qwen3 token states of clip s's description, padded]; the null token is always valid (empty text =
  the classifier-free-guidance branch).
* states of all packed clips back to back, one 64-d proprio token per control step (no previous action).
* chunk c = the K action tokens of a plan starting at step t_c of its clip; input = [sos, x_0 .. x_{K-2}] (autoregressive
  flow), target = the teacher's K actions from t_c on.

Attention (token metadata: clip id, kind, time, chunk id, slot index): only inside the same clip; text tokens attend to
their slot; state s_i attends to its text and states s_0..s_i; a chunk at t attends to its text, states s_0..s_t and its
own earlier tokens; padding attends only to itself. RoPE positions: text 0, state t, chunk token j at t + j.

Flow: shallow AF blocks act on each chunk independently (unconditional, as in TarFlowVLA); the deep AF block is the
packed transformer above. Exact NLL per chunk on the standardised actions noised with std sigma; sampling at T = 1 with
one score-denoising (Tweedie) step, the score taken through the whole flow ("full") or block by block ("layerwise").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from supermimic.vla.model import HEAD_DIM, AffineHead, Layer, VLAConfig, apply_rope, guided, make_shallow_blocks, resolve_shallow_order

LOG_2PI = math.log(2 * math.pi)
TEXT, STATE, ACTION, PAD = 0, 1, 2, 3

_flex = torch.compile(flex_attention, dynamic=False)


@dataclass
class SeqVLAConfig:
    act_dim: int = 29
    state_dim: int = 64
    chunk: int = 16
    text_dim: int = 1024
    hidden: int = 1024
    ffn_dim: int = 2736
    shallow_blocks: int = 3
    shallow_layers: int = 2
    deep_layers: int = 8
    sigma: float = 0.1
    sigma_floor: float = 1.0e-4
    sos_init_std: float = 0.02
    rope_theta: float = 10000.0  # positions are control steps (up to ~2000)
    norm_eps: float = 1.0e-6
    grad_checkpoint: bool = True
    # packing geometry
    slots: int = 8  # clips per packed sequence (= text slots)
    text_len: int = 208  # tokens per text slot incl. the null token; longer texts are skipped, never truncated
    state_len: int = 2048
    chunks: int = 240
    shallow_order: str | None = None  # sampling order after the forward deep block

    def __post_init__(self):
        self.shallow_order = resolve_shallow_order(self.shallow_blocks, self.shallow_order)

    @property
    def heads(self) -> int:
        return self.hidden // HEAD_DIM

    @property
    def seq_len(self) -> int:
        return self.slots * self.text_len + self.state_len + self.chunks * self.chunk

    def vla(self) -> VLAConfig:  # for the reused TarFlowVLA pieces (Layer, AFBlock, AffineHead)
        return VLAConfig(act_dim=self.act_dim, chunk=self.chunk, hidden=self.hidden, ffn_dim=self.ffn_dim,
                         shallow_blocks=self.shallow_blocks, shallow_layers=self.shallow_layers, shallow_order=self.shallow_order,
                         deep_layers=self.deep_layers, sigma=self.sigma, sigma_floor=self.sigma_floor, sos_init_std=self.sos_init_std,
                         rope_theta=self.rope_theta, norm_eps=self.norm_eps, grad_checkpoint=False)


def seq_mask_mod(meta: dict[str, Tensor]):
    """meta: (B, N) int tensors clip, kind, time, cid (chunk id, -1 if none), slot (index inside the chunk / text slot) and
    bool tvalid (valid text token). Returns a flex-attention mask_mod."""
    clip, kind, time, cid, slot, tvalid = meta["clip"], meta["kind"], meta["time"], meta["cid"], meta["slot"], meta["tvalid"]

    def mod(b, h, q, k):
        same = (clip[b, q] == clip[b, k]) & (clip[b, q] >= 0)
        kq, kk = kind[b, q], kind[b, k]
        to_text = (kk == TEXT) & tvalid[b, k]
        to_state = (kk == STATE) & (time[b, k] <= time[b, q])
        own_chunk = (kk == ACTION) & (cid[b, k] == cid[b, q]) & (slot[b, k] <= slot[b, q])
        allow = ((kq == TEXT) & to_text) | ((kq == STATE) & (to_text | to_state)) | ((kq == ACTION) & (to_text | to_state | own_chunk))
        return (same & allow) | (q == k)

    return mod


def dense_mask(meta: dict[str, Tensor]) -> Tensor:
    """(B, 1, N, N) bool mask equal to seq_mask_mod (small batches without flex attention)."""
    b, n = meta["clip"].shape
    q = torch.arange(n, device=meta["clip"].device)
    mod = seq_mask_mod(meta)
    out = torch.stack([mod(i, 0, q[:, None], q[None, :]) for i in range(b)])
    return out[:, None]


def block_mask(meta: dict[str, Tensor]) -> BlockMask:
    b, n = meta["clip"].shape
    return create_block_mask(seq_mask_mod(meta), B=b, H=None, Q_LEN=n, KV_LEN=n, device=meta["clip"].device, _compile=True)


def rope_at(pos: Tensor, dim: int, theta: float, dtype) -> tuple[Tensor, Tensor]:
    """pos (B, N) -> cos, sin (B, 1, N, dim)."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim))
    ang = pos.float()[..., None] * inv
    emb = torch.cat([ang, ang], -1)[:, None]
    return emb.cos().to(dtype), emb.sin().to(dtype)


class SeqLayer(Layer):
    """TarFlowVLA layer with flex attention (BlockMask) or a dense bool mask, per-token RoPE."""

    def forward(self, x: Tensor, mask, cos: Tensor, sin: Tensor, cache: dict | None = None) -> Tensor:
        b, n, h = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            if cache.get("persist", True):
                cache["k"], cache["v"] = k, v
        if isinstance(mask, BlockMask):
            a = _flex(q, k, v, block_mask=mask)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).reshape(b, n, h)
        x = x + self.n1b(self.o(a))
        g, u = self.w1(self.n2(x)).chunk(2, -1)
        return x + self.n2b(self.w2(F.silu(g) * u))


class SeqTarFlowVLA(nn.Module):
    def __init__(self, cfg: SeqVLAConfig):
        super().__init__()
        self.cfg = cfg
        v = cfg.vla()
        h = cfg.hidden
        self.text_in = nn.Linear(cfg.text_dim, h)
        self.null = nn.Parameter(torch.randn(h) * cfg.sos_init_std)
        self.state_in = nn.Linear(cfg.state_dim, h)
        self.act_in = nn.Linear(cfg.act_dim, h)
        self.sos = nn.Parameter(torch.randn(h) * cfg.sos_init_std)
        self.kind_emb = nn.Parameter(torch.zeros(3, h))
        self.layers = nn.ModuleList(SeqLayer(v) for _ in range(cfg.deep_layers))
        self.norm = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.head = AffineHead(v)
        self.shallow = make_shallow_blocks(v)
        for name, d in (("act", cfg.act_dim), ("state", cfg.state_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(d))
            self.register_buffer(f"{name}_std", torch.ones(d))

    # ------------------------------------------------------------ embeddings
    def embed_text(self, text: Tensor, text_valid: Tensor) -> Tensor:
        """text (B, S, Lt-1, D) Qwen states, text_valid (B, S, Lt-1) -> (B, S*Lt, h) with the null token first in each slot."""
        b, s = text.shape[:2]
        t = self.text_in(text) * text_valid[..., None]
        null = (self.null + self.kind_emb[TEXT]).to(t.dtype).expand(b, s, 1, -1)
        return torch.cat([null, t + self.kind_emb[TEXT].to(t.dtype)], 2).reshape(b, -1, t.shape[-1])

    def embed_state(self, state: Tensor) -> Tensor:
        return self.state_in((state - self.state_mean) / self.state_std) + self.kind_emb[STATE]

    def embed_chunks(self, xs: Tensor) -> Tensor:
        """xs (B, C, K, A) deep-block inputs (scan order) -> (B, C*K, h) shifted tokens [sos, x_0..x_{K-2}]."""
        b, c, k, _ = xs.shape
        w = self.act_in.weight.dtype
        tok = torch.cat([self.sos.to(w).expand(b, c, 1, -1), self.act_in(xs[:, :, :-1].to(w))], 2)
        return (tok + self.kind_emb[ACTION].to(tok.dtype)).reshape(b, c * k, -1)

    def shallow_fwd(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Data -> deep-block space for chunks x (N, K, A) -> (y, logdet (N,))."""
        logdet = torch.zeros(x.shape[0], device=x.device)
        for blk in self.shallow:
            x, ld = blk(x, None)
            logdet = logdet + ld
        return x, logdet

    def run(self, x: Tensor, mask, pos: Tensor, caches: list | None = None) -> Tensor:
        cos, sin = rope_at(pos, HEAD_DIM, self.cfg.rope_theta, x.dtype)
        for i, layer in enumerate(self.layers):
            c = caches[i] if caches is not None else None
            if self.cfg.grad_checkpoint and torch.is_grad_enabled() and c is None:
                x = torch.utils.checkpoint.checkpoint(layer, x, mask, cos, sin, use_reentrant=False)
            else:
                x = layer(x, mask, cos, sin, cache=c)
        return self.norm(x)

    # ------------------------------------------------------------ training
    def forward_packed(self, x: Tensor, batch: dict, mask) -> tuple[Tensor, Tensor]:
        """x (B, C, K, A) standardised noisy actions -> z (B, C, K, A), logdet (B, C)."""
        b, c, k, a = x.shape
        cfg = self.cfg
        y, ld = self.shallow_fwd(x.reshape(b * c, k, a))
        xs = y.view(b, c, k, a).float()
        seq = torch.cat([self.embed_text(batch["text"], batch["text_valid"]), self.embed_state(batch["state"]), self.embed_chunks(xs)], 1)
        hid = self.run(seq, mask, batch["meta"]["pos"])
        c0 = cfg.slots * cfg.text_len + cfg.state_len
        mu, sigma = self.head(hid[:, c0 : c0 + c * k])
        mu, sigma = mu.view(b, c, k, a), sigma.view(b, c, k, a)
        z = (xs - mu) / sigma
        return z, ld.view(b, c) - torch.log(sigma).sum((2, 3))

    def nll(self, batch: dict, mask) -> tuple[Tensor, dict]:
        """Mean exact NLL per scalar over valid chunks (raw action units, like TarFlowVLA.nll)."""
        x = (batch["actions"] - self.act_mean) / self.act_std
        x = x + self.cfg.sigma * torch.randn_like(x)
        z, logdet = self.forward_packed(x, batch, mask)
        n = x.shape[2] * x.shape[3]
        z2 = 0.5 * z.square().sum((2, 3))
        per = (z2 - logdet + 0.5 * n * LOG_2PI) / n + torch.log(self.act_std).mean()  # (B, C)
        valid = batch["chunk_valid"].float()
        cnt = valid.sum().clamp_min(1)
        return (per * valid).sum() / cnt, {"z2": ((z2 / n) * valid).sum().detach() / cnt, "neg_logdet": ((-logdet / n) * valid).sum().detach() / cnt}

    # ------------------------------------------------------------ inference (one clip per row, all rows at the same step)
    @torch.no_grad()
    def prefill(self, text: Tensor, text_valid: Tensor) -> list[dict]:
        """text (B, Lt-1, D) of each row's clip -> per-layer key / value caches holding the text slot."""
        b = text.shape[0]
        e = self.embed_text(text[:, None], text_valid[:, None])
        ok = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=text.device), text_valid], 1)
        caches = [dict(ok=ok) for _ in self.layers]
        m = (ok[:, None, :] & ok[:, :, None]) | torch.eye(ok.shape[1], dtype=torch.bool, device=ok.device)
        pos = torch.zeros(b, ok.shape[1], dtype=torch.long, device=text.device)
        self.run(e, m[:, None], pos, caches)
        return caches

    @torch.no_grad()
    def append_states(self, caches: list[dict], states: Tensor, t0: int) -> None:
        """states (B, n, 64) for steps t0..t0+n-1, appended to the caches (causal among themselves, see all text + past)."""
        b, n, _ = states.shape
        ok = caches[0]["ok"]
        past = ok.shape[1]
        m = torch.cat([ok[:, None, :].expand(b, n, past), torch.ones(n, n, dtype=torch.bool, device=states.device).tril().expand(b, n, n)], 2)
        pos = torch.arange(t0, t0 + n, device=states.device).expand(b, n)
        self.run(self.embed_state(states), m[:, None], pos, caches)
        new_ok = torch.cat([ok, torch.ones(b, n, dtype=torch.bool, device=ok.device)], 1)
        for c in caches:
            c["ok"] = new_ok

    @torch.no_grad()
    def sample_chunk(self, caches: list[dict], t: int, z: Tensor | None = None, denoise: bool = True,
                     caches_u: list[dict] | None = None, cfg_scale: float = 1.0, score: str = "full") -> Tensor:
        """Plan from step t (the caches hold the text and states s_0..s_t): -> (B, K, A) raw actions. The chunk tokens
        are decoded with temporary keys / values on top of the caches (they never enter the persistent cache).
        Guidance: caches_u = a second cache with the empty text (null token only) and the same states; every deep-block
        step runs the token through both and combines (mu, sigma) with STARFlow Prop. 2; the sampled token feeds both.
        denoise: one Tweedie step with the score of the conditional density, "full" or "layerwise" (no guidance)."""
        assert score in ("full", "layerwise")
        ok = caches[0]["ok"]
        b, k, a = ok.shape[0], self.cfg.chunk, self.cfg.act_dim
        z = torch.randn(b, k, a, device=ok.device) if z is None else z
        guide = caches_u is not None and cfg_scale > 1.0
        layerwise = denoise and score == "layerwise"
        if layerwise and guide:
            raise NotImplementedError("layerwise score with guidance: the guided deep block reads both branches")
        tmp = [dict(k=c["k"], v=c["v"]) for c in caches]
        tmp_u = [dict(k=c["k"], v=c["v"]) for c in caches_u] if guide else None
        ok_u = caches_u[0]["ok"] if guide else None
        xs = torch.zeros(b, k, a, device=ok.device)
        tok = (self.sos + self.kind_emb[ACTION])[None, None].expand(b, 1, -1)
        for j in range(k):
            ones = torch.ones(b, j + 1, dtype=torch.bool, device=ok.device)
            m = torch.cat([ok, ones], 1)[:, None, None, :]
            pos = torch.full((b, 1), t + j, device=ok.device)
            h = self.run(tok.to(self.act_in.weight.dtype), m, pos, tmp)
            mu, sigma = self.head(h)
            if guide:
                hu = self.run(tok.to(self.act_in.weight.dtype), torch.cat([ok_u, ones], 1)[:, None, None, :], pos, tmp_u)
                mu_u, sig_u = self.head(hu)
                mu, sigma = guided(mu, sigma, mu_u, sig_u, cfg_scale - 1.0)
            xs[:, j] = z[:, j] * sigma[:, 0] + mu[:, 0]
            tok = self.act_in(xs[:, j : j + 1].to(self.act_in.weight.dtype)) + self.kind_emb[ACTION]
        if layerwise:
            x, s = self._score_layerwise(xs, z, caches, t)
        else:
            x = xs
            for blk in reversed(self.shallow):
                x = blk.inverse(x, None)
            s = self._score_full(x, caches, t) if denoise else None
        if s is not None:
            x = x + self.cfg.sigma**2 * s
        return x * self.act_std + self.act_mean

    def _deep_params(self, y: Tensor, caches: list[dict], t: int) -> tuple[Tensor, Tensor]:
        """(mu, sigma) of all K tokens of chunks y (B, K, A) planned at t, one teacher-forced pass on the cached context."""
        b, k, _ = y.shape
        ok = caches[0]["ok"]
        tmp = [dict(k=c["k"], v=c["v"], persist=False) for c in caches]
        tok = self.embed_chunks(y[:, None].float())
        m = torch.cat([ok[:, None, :].expand(b, k, ok.shape[1]), torch.ones(k, k, dtype=torch.bool, device=y.device).tril().expand(b, k, k)], 2)
        pos = (t + torch.arange(k, device=y.device)).expand(b, k)
        return self.head(self.run(tok, m[:, None], pos, tmp))

    def _score_full(self, x: Tensor, caches: list[dict], t: int) -> Tensor:
        """grad_x log p(x | context) of standardised chunks x (B, K, A): the whole flow at x, one backward."""
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            y, ld = self.shallow_fwd(x)
            mu, sigma = self._deep_params(y, caches, t)
            z = (y.float() - mu) / sigma
            logp = -0.5 * z.square().sum((1, 2)) + ld - torch.log(sigma).sum((1, 2))
            (g,) = torch.autograd.grad(logp.sum(), x)
        return g

    def _score_layerwise(self, y: Tensor, z: Tensor, caches: list[dict], t: int) -> tuple[Tensor, Tensor]:
        """The same score block by block in decode order: the base score s_z = -z enters the deep block (z -> y), then the
        shallow blocks in reverse (y -> x); every block re-encodes its own output once and takes one vector-Jacobian
        product. Returns the decoded x and its score."""
        with torch.enable_grad():
            y_leaf = y.detach().float().requires_grad_(True)
            mu, sigma = self._deep_params(y_leaf, caches, t)
            z_rec = (y_leaf - mu) / sigma
            (s,) = torch.autograd.grad((-z.float() * z_rec).sum() - torch.log(sigma).sum(), y_leaf)
        x = y
        for blk in reversed(self.shallow):
            x = blk.inverse(x, None)
            s = blk.score(x, s)
        return x, s
