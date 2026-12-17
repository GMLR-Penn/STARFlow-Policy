"""TARFlow building blocks.

Affine autoregressive couplings, causal self-attention with 1D RoPE and an
incremental key/value cache, and the unconditioned *shallow* flow block. The
transformer layer layout (pre-LN, qkv/proj attention, 4x GELU MLP) follows
``nfvla/models/nf`` so parameter counts are comparable: 3 blocks x 3 layers at
1024 channels is 113.5 M parameters.

Conventions
-----------
``encode`` maps data -> noise and returns the per-sample log-determinant
*averaged* over tokens and channels, so ``0.5 * z**2 - logdet`` is the negative
log-likelihood in nats per dimension (up to the constant ``0.5 * log(2 * pi)``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# softplus(INV_SOFTPLUS_1) == 1: a raw scale of 0 gives sigma == 1, so a
# zero-initialised head starts as the identity for both parameterisations.
INV_SOFTPLUS_1 = 0.541324854612918


# --------------------------------------------------------------------------- #
# Affine coupling
# --------------------------------------------------------------------------- #
def full_precision(x: torch.Tensor) -> torch.Tensor:
    """Promote half / bfloat16 to float32; the couplings never run in reduced precision."""
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def coupling_sigma(raw: torch.Tensor, use_softplus: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(sigma, -log sigma)`` in full precision for a raw scale output."""
    raw = full_precision(raw)
    if not use_softplus:
        return raw.exp(), -raw
    sigma = F.softplus(raw + INV_SOFTPLUS_1)
    sigma = sigma.clamp_min(torch.finfo(sigma.dtype).tiny)
    return sigma, -sigma.log()


def coupling_encode(
    x: torch.Tensor, raw: torch.Tensor, shift: torch.Tensor, use_softplus: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """``z = (x - mu) / sigma`` and ``-log sigma``, both in full precision."""
    sigma, neg_log_sigma = coupling_sigma(raw, use_softplus)
    return (full_precision(x) - full_precision(shift)) / sigma, neg_log_sigma


def coupling_decode(z: torch.Tensor, raw: torch.Tensor, shift: torch.Tensor, use_softplus: bool) -> torch.Tensor:
    """Inverse of :func:`coupling_encode`: ``x = z * sigma + mu``."""
    sigma, _ = coupling_sigma(raw, use_softplus)
    return full_precision(z) * sigma + full_precision(shift)


class AffineHead(nn.Module):
    """LayerNorm + zero-initialised linear layer producing ``(raw_scale, shift)``.

    The head runs in its own (float32) precision even under bf16 autocast: the shift is compared
    against data perturbed by noise of std 0.05, and bf16 keeps only ~3
    significant digits, which is the same order as that noise once ``|mu| > 2``.
    ``soft_clip > 0`` bounds both outputs with ``c * tanh(out / c)``.
    """

    def __init__(self, channels: int, out_dim: int, soft_clip: float = 0.0):
        super().__init__()
        self.soft_clip = soft_clip
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.linear = nn.Linear(channels, 2 * out_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=h.device.type, enabled=False):
            out = self.linear(self.norm(h.to(self.linear.weight.dtype)))
            if self.soft_clip > 0:
                out = self.soft_clip * torch.tanh(out / self.soft_clip)
        raw, shift = out.chunk(2, dim=-1)
        return raw, shift


# --------------------------------------------------------------------------- #
# Rotary position embedding
# --------------------------------------------------------------------------- #
class RoPE1D(nn.Module):
    """Sequence positions ``[T]`` -> rotation angles ``[T, head_dim]``."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim={head_dim} must be even"
        freqs = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        angles = positions.to(self.freqs)[..., None] * self.freqs
        return angles.repeat_interleave(2, dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate ``x[..., T, D]`` by per-channel ``angles[T, D]``."""
    xf = x.float()
    return (xf * angles.cos() + _rotate_half(xf) * angles.sin()).type_as(x)


# --------------------------------------------------------------------------- #
# Transformer layer
# --------------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor | None = None,
        cache: dict | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full causal pass (``cache is None``) or one incremental step.

        In incremental mode ``x`` holds the newest token(s); their keys/values
        are appended to ``cache`` and the queries attend to the whole prefix.
        ``mask`` (boolean ``[S, S]``, True = may attend) replaces the causal
        mask of the full pass; :class:`ContextFlowBlock` uses it.
        """
        bsz, seq_len, channels = x.shape
        q, k, v = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        if angles is not None:
            q, k = apply_rope(q, angles), apply_rope(k, angles)
        if cache is None:
            if mask is None:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
            out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(bsz, seq_len, channels))


class TransformerLayer(nn.Module):
    def __init__(self, channels: int, num_heads: int, expansion: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attention = CausalSelfAttention(channels, num_heads)
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * expansion),
            nn.GELU(),
            nn.Linear(channels * expansion, channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor | None = None,
        cache: dict | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), angles, cache, mask)
        return x + self.mlp(self.norm2(x))


# --------------------------------------------------------------------------- #
# Shallow flow block
# --------------------------------------------------------------------------- #
class ShallowFlowBlock(nn.Module):
    """Unconditioned autoregressive affine flow over the action tokens.

    Token ``t`` (in the block's own order) is transformed with parameters
    predicted from tokens ``< t``; the first token is left unchanged. ``flip``
    reverses the token order, so consecutive blocks alternate the direction of
    the autoregression (the TARFlow permutation).
    """

    def __init__(
        self,
        in_dim: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        seq_len: int,
        flip: bool,
        use_rope: bool = True,
        use_softplus: bool = True,
        soft_clip: float = 0.0,
        expansion: int = 4,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.flip = flip
        self.use_softplus = use_softplus
        self.proj_in = nn.Linear(in_dim, channels)
        if use_rope:
            self.rope = RoPE1D(channels // num_heads)
            self.pos_embed = None
        else:
            self.rope = None
            self.pos_embed = nn.Parameter(torch.randn(seq_len, channels) * 1e-2)
        self.layers = nn.ModuleList([TransformerLayer(channels, num_heads, expansion) for _ in range(num_layers)])
        self.head = AffineHead(channels, in_dim, soft_clip=soft_clip)

    def _embed(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        h = self.proj_in(x.to(self.proj_in.weight.dtype))
        if self.pos_embed is not None:
            h = h + self.pos_embed[start : start + x.shape[1]]
        return h

    def _angles(self, start: int, length: int) -> torch.Tensor | None:
        if self.rope is None:
            return None
        return self.rope(torch.arange(start, start + length, device=self.rope.freqs.device))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``x [B, T, D]`` -> ``(z [B, T, D], logdet [B])``."""
        if self.flip:
            x = x.flip(1)
        h = self._embed(x)
        angles = self._angles(0, x.shape[1])
        for layer in self.layers:
            h = layer(h, angles)
        raw, shift = self.head(h)
        # parameters predicted at token t act on token t + 1; token 0 is the identity
        raw = F.pad(raw[:, :-1], (0, 0, 1, 0))
        shift = F.pad(shift[:, :-1], (0, 0, 1, 0))
        z, neg_log_sigma = coupling_encode(x, raw, shift, self.use_softplus)
        if self.flip:
            z = z.flip(1)
        return z, neg_log_sigma.mean(dim=(1, 2))

    @torch.no_grad()
    def reverse(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``z [B, T, D]`` -> ``x [B, T, D]`` token by token with a KV cache."""
        x = full_precision(z.flip(1) if self.flip else z).clone()
        caches: list[dict] = [{} for _ in self.layers]
        for i in range(x.shape[1] - 1):
            h = self._embed(x[:, i : i + 1], start=i)
            angles = self._angles(i, 1)
            for layer, cache in zip(self.layers, caches):
                h = layer(h, angles, cache)
            raw, shift = self.head(h)
            x[:, i + 1] = coupling_decode(x[:, i + 1], raw[:, 0], shift[:, 0], self.use_softplus)
        return x.flip(1) if self.flip else x


# --------------------------------------------------------------------------- #
# Context flow block
# --------------------------------------------------------------------------- #
class ContextFlowBlock(ShallowFlowBlock):
    """The shallow block's flow with a prefix of context tokens (the in-context conditioning of nfvla's ``context_nf``).

    The transformer runs over ``[context ; proj_in(actions)]``. Context tokens attend to all context
    tokens and to no action token; action token ``t`` attends to all context tokens and to action
    tokens ``<= t``. RoPE runs over the whole sequence like an LLM prompt: context at ``0 .. Lc-1``,
    actions at ``Lc .. Lc+T-1``. Everything else is the shallow block: the head at action token ``t``
    parameterises token ``t + 1``, the first token is left unchanged, ``flip`` reverses the order.

    Without a context (``context=None``) it is :class:`ShallowFlowBlock`, with the same parameters.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.rope is None:
            raise ValueError("ContextFlowBlock needs RoPE (use_rope=True): the context has no learned positions")

    @staticmethod
    def _mask(context_len: int, seq_len: int, device: torch.device) -> torch.Tensor:
        total = context_len + seq_len
        mask = torch.zeros(total, total, dtype=torch.bool, device=device)
        mask[:, :context_len] = True
        mask[context_len:, context_len:] = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
        return mask

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``x [B, T, D]`` given ``context [B, Lc, C]`` -> ``(z [B, T, D], logdet [B])``."""
        if context is None:
            return super().forward(x)
        if self.flip:
            x = x.flip(1)
        h = self._embed(x)
        context_len, seq_len = context.shape[1], x.shape[1]
        h = torch.cat([context.to(h.dtype), h], dim=1)
        angles = self._angles(0, context_len + seq_len)
        mask = self._mask(context_len, seq_len, h.device)
        for layer in self.layers:
            h = layer(h, angles, mask=mask)
        raw, shift = self.head(h[:, context_len:])
        # parameters predicted at token t act on token t + 1; token 0 is the identity
        raw = F.pad(raw[:, :-1], (0, 0, 1, 0))
        shift = F.pad(shift[:, :-1], (0, 0, 1, 0))
        z, neg_log_sigma = coupling_encode(x, raw, shift, self.use_softplus)
        if self.flip:
            z = z.flip(1)
        return z, neg_log_sigma.mean(dim=(1, 2))

    @torch.no_grad()
    def reverse(self, z: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """Decode ``z [B, T, D]`` given ``context``: one cached pass over the context, then one action token per step."""
        if context is None:
            return super().reverse(z)
        x = full_precision(z.flip(1) if self.flip else z).clone()
        context_len = context.shape[1]
        caches: list[dict] = [{} for _ in self.layers]
        h = context.to(self.proj_in.weight.dtype)
        angles = self._angles(0, context_len)
        for layer, cache in zip(self.layers, caches):
            h = layer(h, angles, cache)  # incremental mode without a mask: the context attends to all of itself
        for i in range(x.shape[1] - 1):
            h = self._embed(x[:, i : i + 1], start=i)
            angles = self._angles(context_len + i, 1)
            for layer, cache in zip(self.layers, caches):
                h = layer(h, angles, cache)
            raw, shift = self.head(h)
            x[:, i + 1] = coupling_decode(x[:, i + 1], raw[:, 0], shift[:, 0], self.use_softplus)
        return x.flip(1) if self.flip else x
