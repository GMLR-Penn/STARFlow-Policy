"""A TARFlow action policy conditioned on a VLM: SmolVLM encodes the observation, the flow is trained from scratch.

The second policy of this repository, after nfvla's ``context_nf``. In ``QwenStarFlowPolicy`` (model.py) the
VLM *is* the deep block. Here it is a condition::

    context = [ proprio_proj(state) ; vlm_proj(VLM hidden states of [view 1 ; view 2 ; instruction]) ]

    a  (normalised action chunk [B, H, D], + Gaussian noise in training)
    |  `shallow_blocks` autoregressive flow blocks of `shallow_layers` layers, alternating direction,
    |  each reading the context (`shallow_context`) or unconditioned
    u
    |  deep block: one more block of the same kind with `deep_layers` layers, always reading the context
    z

Every block is a ``ContextFlowBlock`` (flow.py): the transformer runs over ``[context ; action tokens]``,
action token ``t`` attends to the whole context and to action tokens ``<= t``, and parameterises token
``t + 1``. The first token of a block is left unchanged; block ``i`` runs in reverse order when ``i`` is
odd, so the six blocks of the nfvla layout end on a reversed deep block. Sampling inverts the blocks last
to first, each with a key/value cache primed with the context.

What goes into the VLM is what nfvla trained with, and is part of the model:

* images: ``x / 255`` and then the ImageNet mean / std (not SmolVLM's own 0.5 / 0.5);
* no chat template: the sequence is ``[tokens of view 1 ; tokens of view 2 ; instruction tokens]``, the
  instruction padded to ``max_text_tokens`` and the padding attended like any other token;
* vision position ids: the image's patch grid is mapped onto the vision tower's position table by
  bucketing fractional coordinates, and the bucket of a coordinate that falls exactly on a boundary
  depends on the transformers version. nfvla trained with 4.57.0; ``vision_position_ids`` is that
  formula, so the model does not change with the installed transformers. For a 384 px frame on
  SmolVLM's 32 x 32 table, 5.22.2 would give 287 of the 576 patches another position.

``from_nfvla_checkpoint`` reads a checkpoint directory written by nfvla (strictly: every tensor is placed,
or is one of the two that nothing reads); ``save_checkpoint`` / ``from_checkpoint`` use this repository's
directory format.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
import torch.nn as nn

from .flow import ContextFlowBlock, full_precision
from .hub import resolve_checkpoint
from .model import CONFIG_NAME, NORM_STATS_NAME, VLM_CONFIG_NAME, WEIGHTS_NAME, build_vlm_from_config, load_vlm

IMAGE_MEAN = (0.485, 0.456, 0.406)  # nfvla's training transform (torchvision Normalize)
IMAGE_STD = (0.229, 0.224, 0.225)
POLICY_NAME = "context"

# nfvla (models/modeling_smolvlm_vla.py, models/nf)
NFVLA_MODEL_TYPE = "smolvlm_vla"
NFVLA_SHALLOW_BLOCKS, NFVLA_SHALLOW_LAYERS = 5, 2  # layers_per_block = [2, 2, 2, 2, 2, depth - 10]
NFVLA_ACTION_DIMS = {"libero_joint": (7, 8)}  # action_mode -> (action_dim, proprio_dim)
NFVLA_DROPPED = ("vlm.lm_head.weight", "nf.var")  # the LM head is never called; `var` is a buffer no pass reads
# what a key missing from nfvla's config.json means (SmolVLMVLAConfig defaults; getattr defaults in _build_nf)
NFVLA_DEFAULTS = {
    "nf_model": "adaln", "use_rope": False, "rope_type": "3d", "action_mode": "galaxea_joint",
    "shallow_context": True, "use_softplus": False, "soft_clip": 0.0, "noise_std": 0.0, "image_size": 384,
    "smolvlm_model_path": "HuggingFaceTB/SmolVLM-500M-Instruct",
}  # fmt: skip
NFVLA_REQUIRED = {"nf_model": "context", "use_rope": True, "rope_type": "1d"}


@dataclass
class ContextPolicyConfig:
    policy: str = POLICY_NAME  # marks config.json as this policy's (a QwenStarFlowPolicy config has no such key)

    # ---- condition: the VLM and the robot state -----------------------------
    vlm_path: str = "HuggingFaceTB/SmolVLM-500M-Instruct"
    proprio_dim: int = 8  # LIBERO: end-effector position 3, axis-angle 3, gripper joints 2
    cameras: list[str] = field(default_factory=lambda: ["agentview", "wrist"])
    image_size: list[int] = field(default_factory=lambda: [384, 384])  # (H, W)
    max_text_tokens: int = 50  # the instruction is padded / truncated to exactly this many tokens

    # ---- action chunk -------------------------------------------------------
    action_dim: int = 7  # LIBERO: end-effector delta xyz 3, delta euler 3, gripper
    num_actions: int = 10

    # ---- flow ---------------------------------------------------------------
    hidden: int = 1024
    heads: int = 16
    shallow_blocks: int = 5
    shallow_layers: int = 2
    deep_layers: int = 14
    shallow_context: bool = True  # False: only the deep block reads the context, the shallow blocks are unconditioned

    # ---- coupling parameterisation ------------------------------------------
    use_softplus: bool = True  # sigma = softplus(raw + c); False: sigma = exp(raw)
    soft_clip: float = 4.0  # bound raw scale and shift with c * tanh(out / c); 0 disables

    # ---- training-time input noise on normalised actions --------------------
    noise_std: float = 0.05

    def __post_init__(self) -> None:
        self.cameras = list(self.cameras)
        self.image_size = [int(v) for v in self.image_size]
        if self.policy != POLICY_NAME:
            raise ValueError(f"policy must be {POLICY_NAME!r}, got {self.policy!r}")
        if len(self.image_size) != 2:
            raise ValueError(f"image_size must be (H, W), got {self.image_size}")
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if min(self.shallow_blocks, self.shallow_layers, self.deep_layers) < 1:
            raise ValueError("shallow_blocks, shallow_layers and deep_layers must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ContextPolicyConfig":
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ContextPolicyConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


def vision_position_ids(rows: int, cols: int, table_side: int) -> torch.Tensor:
    """Position-table index of every patch of a ``rows x cols`` grid -> ``[rows * cols]``, row-major.

    The formula of ``Idefics3VisionEmbeddings`` in transformers 4.57.0, in float32: the fractional
    coordinate ``k / n`` is scaled by ``1 - 1e-6`` before bucketing, so a coordinate on a bucket boundary
    takes the lower bucket. (5.22.2 clamps instead of scaling, and such a coordinate takes the upper one.)
    """
    boundaries = torch.arange(1 / table_side, 1.0, 1 / table_side)

    def buckets(count: int) -> torch.Tensor:
        fractional = torch.arange(count, dtype=torch.float32) / count * (1 - 1e-6)
        return torch.bucketize(fractional, boundaries, right=True)

    return (buckets(rows)[:, None] * table_side + buckets(cols)).flatten()


class ContextStarFlowPolicy(nn.Module):
    def __init__(self, config: ContextPolicyConfig, vlm: nn.Module | None = None):
        super().__init__()
        self.config = config
        self.vlm = load_vlm(config.vlm_path) if vlm is None else vlm
        vlm_dim = self.vlm.config.text_config.hidden_size
        self.vlm_proj = nn.Linear(vlm_dim, config.hidden)
        self.proprio_proj = nn.Linear(config.proprio_dim, config.hidden)
        layers = [config.shallow_layers] * config.shallow_blocks + [config.deep_layers]
        self.blocks = nn.ModuleList(
            ContextFlowBlock(
                in_dim=config.action_dim,
                channels=config.hidden,
                num_layers=num_layers,
                num_heads=config.heads,
                seq_len=config.num_actions,
                flip=index % 2 == 1,  # nfvla's parity: identity, flip, identity, ...
                use_softplus=config.use_softplus,
                soft_clip=config.soft_clip,
            )
            for index, num_layers in enumerate(layers)
        )
        self.register_buffer("image_mean", torch.tensor(IMAGE_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(IMAGE_STD).view(1, 1, 3, 1, 1), persistent=False)

    def reads_context(self, index: int) -> bool:
        """Whether block ``index`` gets the context: the deep (last) block always, the others with ``shallow_context``."""
        return self.config.shallow_context or index == len(self.blocks) - 1

    # ------------------------------------------------------------------ #
    # Condition
    # ------------------------------------------------------------------ #
    def normalize_images(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 ``[B, V, 3, H, W]`` RGB -> float32, as torchvision's ``ToTensor`` + ``Normalize``."""
        return (images.float().div(255) - self.image_mean) / self.image_std

    def image_features(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 ``[B, V, 3, H, W]`` -> the views' tokens in the text model's width, ``[B, V * P, C]``.

        The vision tower is called part by part, with this module's own position ids (module docstring).
        """
        config = self.config
        if images.dim() != 5 or images.shape[1] != len(config.cameras) or list(images.shape[-2:]) != config.image_size:
            raise ValueError(
                f"expected images [B, {len(config.cameras)}, 3, {config.image_size[0]}, {config.image_size[1]}] "
                f"(cameras {config.cameras}), got {list(images.shape)}"
            )
        vision = self.vlm.vision_model
        embeddings = vision.embeddings
        patches = embeddings.patch_embedding(self.normalize_images(images).flatten(0, 1))  # [B * V, C, rows, cols]
        position_ids = vision_position_ids(patches.shape[-2], patches.shape[-1], embeddings.num_patches_per_side)
        hidden = patches.flatten(2).transpose(1, 2) + embeddings.position_embedding(position_ids.to(patches.device))
        hidden = vision.post_layernorm(vision.encoder(inputs_embeds=hidden).last_hidden_state)
        features = self.vlm.connector(hidden)
        return features.reshape(images.shape[0], -1, features.shape[-1])

    def vlm_features(self, input_ids: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """Last hidden states of the VLM's text model over ``[view tokens ; instruction tokens]`` -> ``[B, L, C]``."""
        text_model = self.vlm.text_model
        text = text_model.get_input_embeddings()(input_ids)
        embeds = torch.cat([self.image_features(images).to(text.dtype), text], dim=1)
        # nfvla's mask: ones over the whole sequence, the instruction's padding included
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        return text_model(inputs_embeds=embeds, attention_mask=mask).last_hidden_state

    def context_from_features(self, vlm_features: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """``[state token ; projected VLM tokens]`` -> ``[B, 1 + L, hidden]``. ``proprio`` is the normalised state."""
        if proprio.dim() != 2 or proprio.shape[1] != self.config.proprio_dim:
            raise ValueError(f"expected proprio [B, {self.config.proprio_dim}], got {list(proprio.shape)}")
        state = self.proprio_proj(proprio.to(self.proprio_proj.weight.dtype)).unsqueeze(1)
        return torch.cat([state, self.vlm_proj(vlm_features).to(state.dtype)], dim=1)

    def condition(self, input_ids: torch.Tensor, images: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        if proprio.dim() != 2 or proprio.shape[1] != self.config.proprio_dim:  # before the VLM runs
            raise ValueError(f"expected proprio [B, {self.config.proprio_dim}], got {list(proprio.shape)}")
        return self.context_from_features(self.vlm_features(input_ids, images), proprio)

    # ------------------------------------------------------------------ #
    # Flow
    # ------------------------------------------------------------------ #
    def flow_encode(self, context: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalised actions ``[B, H, D]`` given a context -> ``(z, logdet_shallow [B], logdet_deep [B])``."""
        x = full_precision(actions)
        logdet_shallow = x.new_zeros(x.shape[0])
        for index, block in enumerate(self.blocks[:-1]):
            x, logdet = block(x, context if self.reads_context(index) else None)
            logdet_shallow = logdet_shallow + logdet
        z, logdet_deep = self.blocks[-1](x, context)
        return z, logdet_shallow, logdet_deep

    @torch.no_grad()
    def flow_decode(self, context: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Invert :meth:`flow_encode`: the blocks last to first, each decoding token by token."""
        x = full_precision(z)
        for index in reversed(range(len(self.blocks))):
            x = self.blocks[index].reverse(x, context if self.reads_context(index) else None)
        return x

    def encode(
        self, input_ids: torch.Tensor, images: torch.Tensor, proprio: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.flow_encode(self.condition(input_ids, images, proprio), actions)

    def nll(self, context: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact negative log-likelihood of normalised chunks given a context, in nats summed over the
        ``H x D`` dimensions (without the ``0.5 log 2 pi`` constant) -> ``(nll [B], z [B, H, D])``."""
        z, logdet_shallow, logdet_deep = self.flow_encode(context, actions)
        per_dim = 0.5 * z.pow(2).mean(dim=(1, 2)) - logdet_shallow - logdet_deep
        return per_dim * (self.config.num_actions * self.config.action_dim), z

    def denoise(
        self, context: torch.Tensor, sample: torch.Tensor, strength: float = 1.0, noise_std: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score-based denoising (TARFlow, Zhai et al. 2024) -> ``(denoised, nll of the sample [B])``.

        The flow is trained on actions + N(0, sigma^2), so a sample carries that noise. One Tweedie step
        with the model's own likelihood gives the posterior mean of the clean chunk::

            a = y + strength * sigma^2 * grad_y log p(y | context),      sigma = noise_std

        ``noise_std=None`` takes the checkpoint's. nfvla's LIBERO server wrote the same step with the
        per-element mean NLL: ``y - strength * B * D * sigma^2 * grad(mean NLL)``.
        """
        sigma = float(self.config.noise_std if noise_std is None else noise_std)
        if sigma <= 0:
            raise ValueError(
                f"score-based denoising needs a positive noise_std, got {sigma} "
                "(a checkpoint trained without input noise has none: pass noise_std)"
            )
        y = sample.detach().float().requires_grad_(True)
        with torch.enable_grad():
            nll, _ = self.nll(context.detach(), y)
            (grad,) = torch.autograd.grad(nll.sum(), y)
        return (y - strength * sigma**2 * grad).detach(), nll.detach()

    def forward(
        self,
        input_ids: torch.Tensor,
        images: torch.Tensor,
        proprio: torch.Tensor,
        actions: torch.Tensor,
        noise_std: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Negative log-likelihood of a batch of normalised action chunks (``QwenStarFlowPolicy.forward``'s keys).

        Keys prefixed ``log_`` are monitoring values and not part of the loss.
        Input noise is added in training mode only.
        """
        noise_std = self.config.noise_std if noise_std is None else noise_std
        if self.training and noise_std > 0:
            actions = actions + noise_std * torch.randn_like(actions)
        z, logdet_shallow, logdet_deep = self.encode(input_ids, images, proprio, actions)
        return {
            "latent_loss": 0.5 * z.pow(2).mean(),
            "logdet_loss": -(logdet_shallow + logdet_deep).mean(),
            "log_logdet_shallow": logdet_shallow.mean().detach(),
            "log_logdet_deep": logdet_deep.mean().detach(),
            "log_z_std": z.detach().std(),
        }

    @torch.no_grad()
    def sample(
        self,
        input_ids: torch.Tensor,
        images: torch.Tensor,
        proprio: torch.Tensor,
        temperature: float = 1.0,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draw normalised action chunks ``[B, H, D]``; ``z`` overrides the prior sample."""
        if z is None:
            shape = (input_ids.shape[0], self.config.num_actions, self.config.action_dim)
            z = torch.randn(shape, device=input_ids.device) * temperature
        return self.flow_decode(self.condition(input_ids, images, proprio), z)

    # ------------------------------------------------------------------ #
    # Checkpoints
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: str | Path, norm_stats: dict | None = None) -> None:
        """Write the weights and configs in the directory format of ``QwenStarFlowPolicy.save_checkpoint``."""
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path / WEIGHTS_NAME))
        self.config.save(path / CONFIG_NAME)
        (path / VLM_CONFIG_NAME).write_text(json.dumps(self.vlm.config.to_dict(), indent=2, default=str))
        if norm_stats is not None:
            (path / NORM_STATS_NAME).write_text(json.dumps(norm_stats, indent=2))

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "ContextStarFlowPolicy":
        """Rebuild the model from a checkpoint of this repository (every weight is in it): a directory, or
        a checkpoint on the Hugging Face Hub (``<user>/<repo>/<folder>``, ``hub.py``)."""
        from safetensors.torch import load_file

        path = resolve_checkpoint(path)
        data = json.loads((path / CONFIG_NAME).read_text())
        if is_nfvla_config(data):
            raise ValueError(f"{path} is an nfvla checkpoint: load it with ContextStarFlowPolicy.from_nfvla_checkpoint")
        if data.get("policy") != POLICY_NAME:
            raise ValueError(
                f"{path} is not a context-policy checkpoint (its config.json has no policy: {POLICY_NAME!r}); "
                "a QwenStarFlowPolicy checkpoint loads with QwenStarFlowPolicy.from_checkpoint / StarFlowPolicy"
            )
        config = ContextPolicyConfig.from_dict(data)
        vlm = build_vlm_from_config(json.loads((path / VLM_CONFIG_NAME).read_text()))
        model = cls(config, vlm=vlm.float())  # float32 whatever the VLM's config says (see from_nfvla_checkpoint)
        model.load_state_dict(load_file(str(path / WEIGHTS_NAME), device="cpu"), strict=True)
        return model.to(device)

    @classmethod
    def from_nfvla_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu", vlm: nn.Module | None = None
    ) -> "ContextStarFlowPolicy":
        """Load a checkpoint written by nfvla (``config.json`` + ``model.safetensors``): a directory, or a
        checkpoint on the Hugging Face Hub such as ``Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO`` (``hub.py``).

        Strict: after renaming, the tensors must be exactly this model's, by name and shape; the only
        tensors left out are ``NFVLA_DROPPED``. ``vlm`` is the VLM architecture to fill (default: the one
        of the checkpoint's ``smolvlm_model_path``, built from its config, no pretrained weights read).
        """
        from safetensors.torch import load_file

        path = resolve_checkpoint(path)
        config = nfvla_config(json.loads((path / CONFIG_NAME).read_text()))
        if vlm is None:
            from transformers import AutoConfig, AutoModel

            vlm = AutoModel.from_config(AutoConfig.from_pretrained(config.vlm_path), dtype=torch.float32)
        # SmolVLM's config names bfloat16, and transformers 4.57 builds the vision and text models in it even
        # when float32 is asked for (nfvla's own loader rounded the checkpoint to bf16 this way). The weights
        # of the file are float32 and stay float32 here, under every transformers version.
        model = cls(config, vlm=vlm.float())
        renamed = {}
        for key, tensor in load_file(str(path / WEIGHTS_NAME), device="cpu").items():
            new_key = rename_nfvla_key(key)
            if new_key is not None:
                renamed[new_key] = tensor
        expected = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
        missing, unexpected = sorted(set(expected) - set(renamed)), sorted(set(renamed) - set(expected))
        if missing or unexpected:
            raise RuntimeError(
                f"{path} does not fit the model: missing {missing[:5]}, unexpected {unexpected[:5]} "
                f"({len(missing)} missing, {len(unexpected)} unexpected)"
            )
        wrong = [f"{key}: checkpoint {tuple(renamed[key].shape)} vs model {shape}" for key, shape in expected.items() if tuple(renamed[key].shape) != shape]
        if wrong:
            raise RuntimeError(f"{path} does not fit the model: " + "; ".join(wrong[:5]))
        model.load_state_dict(renamed, strict=True)
        return model.to(device)


# --------------------------------------------------------------------------- #
# nfvla checkpoints
# --------------------------------------------------------------------------- #
def is_nfvla_config(data: dict) -> bool:
    return data.get("model_type") == NFVLA_MODEL_TYPE


def nfvla_config(data: dict) -> ContextPolicyConfig:
    """nfvla's ``config.json`` -> this policy's config. Raises ``ValueError`` for the variants not ported."""

    def get(key: str):
        return data.get(key, NFVLA_DEFAULTS[key])

    for key, wanted in NFVLA_REQUIRED.items():
        if get(key) != wanted:
            raise ValueError(f"nfvla checkpoints with {key}: {get(key)!r} are not supported (only {key}: {wanted!r})")
    action_mode = str(get("action_mode")).lower()
    if action_mode not in NFVLA_ACTION_DIMS:
        raise ValueError(
            f"nfvla checkpoints with action_mode: {action_mode!r} are not supported (only {sorted(NFVLA_ACTION_DIMS)})"
        )
    action_dim, proprio_dim = NFVLA_ACTION_DIMS[action_mode]
    return ContextPolicyConfig(
        vlm_path=get("smolvlm_model_path"),
        proprio_dim=proprio_dim,
        image_size=[int(get("image_size"))] * 2,
        action_dim=action_dim,
        num_actions=int(data["num_actions"]),
        hidden=int(data["hidden_size"]),
        heads=int(data["num_heads"]),
        shallow_blocks=NFVLA_SHALLOW_BLOCKS,
        shallow_layers=NFVLA_SHALLOW_LAYERS,
        deep_layers=int(data["depth"]) - NFVLA_SHALLOW_BLOCKS * NFVLA_SHALLOW_LAYERS,
        shallow_context=bool(get("shallow_context")),
        use_softplus=bool(get("use_softplus")),
        soft_clip=float(get("soft_clip")),
        noise_std=float(get("noise_std")),
    )


def rename_nfvla_key(key: str) -> str | None:
    """nfvla's state-dict name -> this model's; ``None`` for the tensors that are left out.

    A name this function does not know keeps its spelling and fails the strict comparison of the loader.
    """
    if key in NFVLA_DROPPED:
        return None
    if key.startswith("vlm.model."):
        return "vlm." + key[len("vlm.model.") :]
    if key.startswith("nf."):
        key = key[len("nf.") :]
        key = key.replace(".attn_blocks.", ".layers.").replace(".mlp.main.", ".mlp.")
        return key.replace(".proj_out.norm_final.", ".head.norm.").replace(".proj_out.linear.", ".head.linear.")
    return key
