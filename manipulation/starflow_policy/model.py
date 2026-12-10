"""Qwen3-VL as the deep block of a TARFlow action policy.

Encode direction (training, exact likelihood)::

    a  (normalised action chunk [B, H, D], + Gaussian noise)
    |  shallow flow: `shallow_blocks` unconditioned autoregressive blocks,
    |                alternating direction, the last one reversed
    u
    |  deep block:  VLM over  [prompt ; <sos> ; deep_in(u_0) ... deep_in(u_{H-2})]
    |               token j of the action span -> deep_head -> (mu_j, sigma_j)
    z_j = (u_j - mu_j) / sigma_j

The VLM is causal, so ``(mu_j, sigma_j)`` depends on the images, the
instruction and ``u_{<j}`` only: the deep block is an autoregressive affine
flow whose conditioner is the whole VLM. Sampling runs the chain backwards:
``z ~ N(0, I)``, the VLM generates ``u`` token by token with a KV cache, then
the shallow blocks are inverted.

The VLM is either trained in full (``use_lora`` off) or frozen under LoRA adapters
(``use_lora`` on, peft): every linear layer ``W`` of the VLM computes
``W x + (lora_alpha / lora_rank) B A x`` with only ``A`` and ``B`` trained. ``B``
starts at zero, so both modes start from the pretrained VLM. A LoRA checkpoint
stores the adapters and the flow, not the frozen weights (``from_checkpoint``).

With ``finetune_from`` the model starts from another policy's checkpoint rather
than from the pretrained VLM and a fresh flow: that policy's VLM is the one
trained, or the frozen base under the adapters, and its flow is taken as well
when it has this model's shape, i.e. the same action dimension
(``QwenStarFlowPolicy.__init__``).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import StarFlowPolicyConfig
from .flow import AffineHead, ShallowFlowBlock, full_precision, coupling_decode, coupling_encode
from .processor import patchify_images

WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
VLM_CONFIG_NAME = "vlm_config.json"
NORM_STATS_NAME = "norm_stats.json"
FINGERPRINT_KEY = "base_fingerprint"  # safetensors metadata of a LoRA checkpoint
LORA_MARK = "lora_"  # peft names every adapter tensor lora_A, lora_B, ...; no Qwen weight contains it
REPO_ROOT = Path(__file__).resolve().parents[1]  # the directory train.py runs in and its paths are relative to


def is_frozen_vlm_weight(key: str) -> bool:
    """Whether a state-dict key of a LoRA model is a pretrained VLM weight (not saved) rather than an adapter."""
    return key.startswith("vlm.") and LORA_MARK not in key


def weights_fingerprint(module: nn.Module) -> str:
    """SHA-256 over a fixed sample (about 1024 values per tensor) of a module's weights.

    Identifies the pretrained VLM a set of adapters was trained on: other weights, a fine-tuned copy
    included, differ in practically every value.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        flat = tensor.detach().reshape(-1)
        sample = flat[:: max(1, flat.numel() // 1024)]
        digest.update(name.encode())
        digest.update(sample.to("cpu", torch.float32).numpy().tobytes())
    return digest.hexdigest()


def add_lora(vlm: nn.Module, config: StarFlowPolicyConfig) -> None:
    """Freeze the VLM and put a trainable LoRA adapter on its linear layers, in place.

    openvla-oft's recipe: every ``nn.Linear`` (attention and MLP projections of the language model, and
    with ``lora_vision`` the vision blocks and mergers), ``A`` Gaussian, ``B`` zero. The VLM keeps its
    class and module paths; an adapted layer becomes ``<layer>.base_layer`` + ``<layer>.lora_A / lora_B``.
    """
    from peft import LoraConfig, inject_adapter_in_model
    from peft.tuners.lora import LoraLayer

    vlm.requires_grad_(False)
    lora = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules="all-linear",
        exclude_modules=None if config.lora_vision else r"visual\..*",
        init_lora_weights="gaussian",
    )
    inject_adapter_in_model(lora, vlm)
    for module in vlm.modules():
        if isinstance(module, LoraLayer):
            # peft converts the layer input to the adapter's float32 before using it. Under bf16
            # autocast that is undone inside the next op and leaves a private copy of the activation
            # per adapter in the graph; the model only runs in float32 or under autocast, where the
            # adapter can take the input as it is.
            module.cast_input_dtype_enabled = False


def load_vlm(path: str) -> nn.Module:
    """Load the pretrained Qwen3-VL backbone (vision tower + language model, no LM head) in float32."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(path, dtype=torch.float32)


def find_checkpoint(path: str) -> Path:
    """The checkpoint directory a ``finetune_from`` value names.

    The value is kept as written in the config. A relative one (``runs/<run>/ckpt-<step>``) is looked up
    from the working directory and then from the repository, where training runs: a LoRA checkpoint
    fine-tuned from it is also loaded from other directories (``deploy-xarm``) and on other computers,
    which only have to hold the source at the same place under the repository. A value that is at neither
    place and names a checkpoint on the Hugging Face Hub (``<user>/<repo>/<folder>``, ``hub.py``) is read
    from there, which needs no copy at all.
    """
    from .hub import download_checkpoint, parse_hub_reference, resolve_checkpoint

    if path.startswith("hf:"):  # hf://<user>/<repo>/<folder>: the Hub, whatever is on the disk
        return resolve_checkpoint(path)
    candidates = [Path(path)] if Path(path).is_absolute() else [Path(path), REPO_ROOT / path]
    for candidate in candidates:
        if (candidate / CONFIG_NAME).is_file():
            return candidate
    message = f"finetune_from: no checkpoint ({CONFIG_NAME}) at {' or '.join(str(c) for c in candidates)}"
    reference = parse_hub_reference(path)
    if reference is not None:
        try:
            return download_checkpoint(reference)
        except FileNotFoundError as error:
            message += f", and none of that name on the Hugging Face Hub ({error})"
    raise FileNotFoundError(f"{message}. The VLM of this model is read from that checkpoint.")


def build_vlm_from_config(vlm_config: dict) -> nn.Module:
    """Instantiate the VLM architecture without pretrained weights (they come from a checkpoint)."""
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.for_model(**vlm_config)
    return AutoModel.from_config(config, dtype=torch.float32)


@dataclass
class Prefix:
    """The embedded prompt plus everything the language model needs for the full sequence."""

    embeds: torch.Tensor  # [B, L, C] prompt embeddings with image features scattered in
    attention_mask: torch.Tensor  # [B, L + H] 1 = real token (prompt is left-padded)
    position_ids: torch.Tensor  # [3, B, L + H] multimodal RoPE positions
    visual_mask: torch.Tensor  # [B, L] image-token positions (DeepStack injection sites)
    deepstack: list[torch.Tensor]  # per level: [num_image_tokens, C]


class QwenStarFlowPolicy(nn.Module):
    def __init__(self, config: StarFlowPolicyConfig, vlm: nn.Module | None = None):
        super().__init__()
        self.config = config
        # The policy to fine-tune, when the caller does not bring the VLM (a full checkpoint holds its own):
        # its VLM stands in for the pretrained one, and its flow is copied below if it fits.
        source = None
        if vlm is None and config.finetune_from:
            source = QwenStarFlowPolicy.from_checkpoint(find_checkpoint(config.finetune_from), merge_lora=True)
            vlm = source.vlm
        self.vlm = load_vlm(config.vlm_path) if vlm is None else vlm
        self.base_fingerprint = None  # of the frozen VLM under the adapters; None when every weight is trained
        if config.use_lora:
            self.base_fingerprint = weights_fingerprint(self.vlm)
            add_lora(self.vlm, config)
        self.set_gradient_checkpointing(config.gradient_checkpointing)
        vlm_dim = self.vlm.config.text_config.hidden_size
        dim, horizon = config.action_dim, config.num_actions

        # Shallow flow. The deep block runs in temporal order, so the shallow block
        # next to it is reversed and the direction alternates outwards from there.
        self.shallow = nn.ModuleList(
            ShallowFlowBlock(
                in_dim=dim,
                channels=config.shallow_hidden,
                num_layers=config.shallow_layers,
                num_heads=config.shallow_heads,
                seq_len=horizon,
                flip=(config.shallow_blocks - i) % 2 == 1,
                use_rope=config.shallow_use_rope,
                use_softplus=config.use_softplus,
                soft_clip=config.soft_clip,
            )
            for i in range(config.shallow_blocks)
        )

        # Deep block I/O. New inputs are initialised at the scale of the pretrained
        # token embeddings so they enter the residual stream like ordinary tokens.
        embed_std = self.vlm.language_model.embed_tokens.weight.detach().float().std().item()
        self.deep_in = nn.Linear(dim, vlm_dim)
        nn.init.normal_(self.deep_in.weight, std=embed_std / math.sqrt(dim))
        nn.init.zeros_(self.deep_in.bias)
        self.sos = nn.Parameter(torch.randn(vlm_dim) * embed_std)
        self.deep_head = AffineHead(vlm_dim, dim, soft_clip=config.soft_clip)

        # Fine-tuning: the flow comes with the VLM when the source has all of it in this model's shape, and
        # the model then starts as the source. With another action_dim (or other flow sizes) it stays as
        # initialised above and only the VLM is taken. Copying the tensors that still fit, the transformer
        # layers between input and output layers that have to be new, was measured from RoboTwin to the
        # xArm7 and slows the start: about 200 steps behind a fresh flow after 600 (README).
        self.flow_from_source = None  # None: not built from a source
        if source is not None:
            own = {key: value for key, value in self.state_dict().items() if not key.startswith("vlm.")}
            theirs = {key: value for key, value in source.state_dict().items() if not key.startswith("vlm.")}
            self.flow_from_source = own.keys() == theirs.keys() and all(
                theirs[key].shape == value.shape for key, value in own.items()
            )
            if self.flow_from_source:
                self.load_state_dict(theirs, strict=False)

    # ------------------------------------------------------------------ #
    # VLM plumbing
    # ------------------------------------------------------------------ #
    @property
    def language_model(self) -> nn.Module:
        return self.vlm.language_model

    def set_gradient_checkpointing(self, mode: str) -> None:
        """``none`` | ``vision`` (vision tower only) | ``all``. A memory / speed knob; gradients are unchanged."""
        if mode not in ("none", "vision", "all"):
            raise ValueError(f"gradient_checkpointing must be none, vision or all, got {mode!r}")
        self.config.gradient_checkpointing = mode
        self.vlm.gradient_checkpointing_disable()
        if mode == "all":
            self.vlm.gradient_checkpointing_enable()
        elif mode == "vision":
            # transformers warns that the vision model "does not expose input embeddings"; that concerns
            # adapters behind frozen inputs under reentrant checkpointing. In full fine-tuning the patch
            # embedding is trained; with LoRA it is frozen, but transformers checkpoints non-reentrantly,
            # so the adapters of the vision blocks still receive their gradients (tests/test_lora.py).
            self.vlm.visual.gradient_checkpointing_enable()

    def _embed_prefix(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, images: torch.Tensor) -> Prefix:
        """Embed the prompt, encode the images with the VLM's vision tower and place their features.

        ``images``: uint8 ``[B, V, 3, H, W]`` RGB.
        """
        vision_cfg = self.vlm.config.vision_config
        pixel_values, grid_thw = patchify_images(
            images.flatten(0, 1),
            patch_size=vision_cfg.patch_size,
            merge_size=vision_cfg.spatial_merge_size,
            temporal_patch_size=vision_cfg.temporal_patch_size,
        )
        vision = self.vlm.get_image_features(pixel_values, grid_thw, return_dict=True)
        embeds = self.language_model.embed_tokens(input_ids)
        image_embeds = torch.cat(vision.pooler_output, dim=0).to(embeds.dtype)
        visual_mask = input_ids == self.vlm.config.image_token_id
        if int(visual_mask.sum()) != image_embeds.shape[0]:
            raise ValueError(
                f"{int(visual_mask.sum())} image placeholder tokens but {image_embeds.shape[0]} image features; "
                "the processor's image_size / cameras must match the images passed to the model"
            )
        embeds = embeds.masked_scatter(visual_mask.unsqueeze(-1), image_embeds)
        deepstack = [torch.cat(level, dim=0) for level in vision.deepstack_features]

        # Positions for the whole sequence: the H action slots are ordinary text positions.
        horizon = self.config.num_actions
        full_ids = F.pad(input_ids, (0, horizon), value=0)
        full_mask = F.pad(attention_mask, (0, horizon), value=1)
        token_types = F.pad(visual_mask.long(), (0, horizon), value=0)
        position_ids, _ = self.vlm.get_rope_index(
            full_ids, mm_token_type_ids=token_types, image_grid_thw=grid_thw, attention_mask=full_mask
        )
        return Prefix(embeds, full_mask, position_ids, visual_mask, deepstack)

    def _deep_params(self, prefix: Prefix, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced pass of the deep block: ``(raw_scale, shift)`` for every ``u_j`` -> ``[B, H, D]`` each."""
        bsz, horizon, _ = u.shape
        action_tokens = torch.cat([self.sos.expand(bsz, 1, -1), self.deep_in(u[:, :-1])], dim=1)
        embeds = torch.cat([prefix.embeds, action_tokens.to(prefix.embeds.dtype)], dim=1)
        hidden = self.language_model(
            inputs_embeds=embeds,
            attention_mask=prefix.attention_mask,
            position_ids=prefix.position_ids,
            visual_pos_masks=F.pad(prefix.visual_mask, (0, horizon), value=False),
            deepstack_visual_embeds=prefix.deepstack,
            use_cache=False,
        ).last_hidden_state
        return self.deep_head(hidden[:, -horizon:])

    # ------------------------------------------------------------------ #
    # Flow
    # ------------------------------------------------------------------ #
    def encode(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, images: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalised actions ``[B, H, D]`` -> ``(z, logdet_shallow [B], logdet_deep [B])``."""
        x = full_precision(actions)
        logdet_shallow = x.new_zeros(x.shape[0])
        for block in self.shallow:
            x, logdet = block(x)
            logdet_shallow = logdet_shallow + logdet
        prefix = self._embed_prefix(input_ids, attention_mask, images)
        raw, shift = self._deep_params(prefix, x)
        z, neg_log_sigma = coupling_encode(x, raw, shift, self.config.use_softplus)
        return z, logdet_shallow, neg_log_sigma.mean(dim=(1, 2))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        actions: torch.Tensor,
        noise_std: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Negative log-likelihood of a batch of normalised action chunks.

        Keys prefixed ``log_`` are monitoring values and not part of the loss.
        Input noise is added in training mode only.
        """
        noise_std = self.config.noise_std if noise_std is None else noise_std
        if self.training and noise_std > 0:
            actions = actions + noise_std * torch.randn_like(actions)
        z, logdet_shallow, logdet_deep = self.encode(input_ids, attention_mask, images, actions)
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
        attention_mask: torch.Tensor,
        images: torch.Tensor,
        temperature: float = 1.0,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draw normalised action chunks ``[B, H, D]``; ``z`` overrides the prior sample."""
        from transformers import DynamicCache

        bsz, prompt_len = input_ids.shape
        horizon, dim = self.config.num_actions, self.config.action_dim
        lm = self.language_model
        if z is None:
            z = torch.randn(bsz, horizon, dim, device=input_ids.device) * temperature
        z = full_precision(z)

        # ---- deep block: prompt + <sos> once, then one action token per step ----
        prefix = self._embed_prefix(input_ids, attention_mask, images)
        cache = DynamicCache(config=lm.config)
        embeds = torch.cat([prefix.embeds, self.sos.expand(bsz, 1, -1).to(prefix.embeds.dtype)], dim=1)
        hidden = lm(
            inputs_embeds=embeds,
            attention_mask=prefix.attention_mask[:, : prompt_len + 1],
            position_ids=prefix.position_ids[:, :, : prompt_len + 1],
            visual_pos_masks=F.pad(prefix.visual_mask, (0, 1), value=False),
            deepstack_visual_embeds=prefix.deepstack,
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state[:, -1:]
        u = torch.empty_like(z)
        for j in range(horizon):
            raw, shift = self.deep_head(hidden)
            u[:, j] = coupling_decode(z[:, j], raw[:, 0], shift[:, 0], self.config.use_softplus)
            if j == horizon - 1:
                break
            end = prompt_len + j + 2
            hidden = lm(
                inputs_embeds=self.deep_in(u[:, j : j + 1]).to(prefix.embeds.dtype),
                attention_mask=prefix.attention_mask[:, :end],
                position_ids=prefix.position_ids[:, :, end - 1 : end],
                past_key_values=cache,
                use_cache=True,
            ).last_hidden_state

        # ---- shallow flow, inverted in reverse order ----
        x = u
        for block in reversed(self.shallow):
            x = block.reverse(x)
        return x

    # ------------------------------------------------------------------ #
    # Parameters / checkpoints
    # ------------------------------------------------------------------ #
    def param_groups(self) -> dict[str, list[nn.Parameter]]:
        """``vlm``: what is trained of the pretrained backbone (all of it, or its LoRA adapters).
        ``flow``: everything trained from scratch."""
        vlm = [p for p in self.vlm.parameters() if p.requires_grad]
        vlm_ids = {id(p) for p in vlm}
        flow = [p for p in self.parameters() if p.requires_grad and id(p) not in vlm_ids]
        return {"vlm": vlm, "flow": flow}

    def parameter_summary(self) -> dict[str, int]:
        def count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters())

        deep_io = count(self.deep_in) + count(self.deep_head) + self.sos.numel()
        return {
            "shallow_flow": count(self.shallow),
            "deep_block_vlm": count(self.vlm),
            "vlm_lora": sum(p.numel() for name, p in self.vlm.named_parameters() if LORA_MARK in name),
            "deep_in_head_sos": deep_io,
            "total": count(self),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def merge_lora(self) -> None:
        """Fold the adapters into the VLM weights and remove them.

        ``W`` becomes ``W + (lora_alpha / lora_rank) B A``: the same function up to float32 rounding, at
        the sampling cost of a fully fine-tuned model. What is left is an ordinary full model
        (``use_lora`` off), which saves as a self-contained checkpoint.
        """
        from peft.tuners.lora import LoraLayer

        for name, module in list(self.vlm.named_modules()):
            if isinstance(module, LoraLayer):
                module.merge()
                parent, _, child = name.rpartition(".")
                setattr(self.vlm.get_submodule(parent), child, module.get_base_layer())
        self.vlm.requires_grad_(True)
        self.config.use_lora = False
        self.base_fingerprint = None

    def save_checkpoint(self, path: str | Path, norm_stats: dict | None = None) -> None:
        """Write the weights and configs. With LoRA the frozen VLM weights are left out: the file holds the
        adapters and the flow, and names the pretrained VLM they belong to by its fingerprint."""
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state, metadata = self.state_dict(), None
        if self.config.use_lora:
            state = {k: v for k, v in state.items() if not is_frozen_vlm_weight(k)}
            metadata = {FINGERPRINT_KEY: self.base_fingerprint}
        save_file({k: v.contiguous() for k, v in state.items()}, str(path / WEIGHTS_NAME), metadata=metadata)
        self.config.save(path / CONFIG_NAME)
        (path / VLM_CONFIG_NAME).write_text(json.dumps(self.vlm.config.to_dict(), indent=2, default=str))
        if norm_stats is not None:
            (path / NORM_STATS_NAME).write_text(json.dumps(norm_stats, indent=2))

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu", merge_lora: bool = False
    ) -> "QwenStarFlowPolicy":
        """Rebuild the model from a checkpoint directory, or from a checkpoint on the Hugging Face Hub
        (``<user>/<repo>/<folder>``, downloaded on first use: ``hub.py``).

        A full checkpoint (``use_lora`` off) holds every weight: the pretrained VLM is not downloaded or
        read. A LoRA checkpoint holds the adapters and the flow: the VLM under them is loaded from
        ``config.vlm_path``, or from the checkpoint at ``config.finetune_from`` when the model was
        fine-tuned from one, and has to be the one the adapters were trained on. ``merge_lora`` then
        folds the adapters into it, for inference; leave it off to continue training.
        """
        from safetensors import safe_open
        from safetensors.torch import load_file

        from .hub import resolve_checkpoint

        path = resolve_checkpoint(path)
        config = StarFlowPolicyConfig.load(path / CONFIG_NAME)
        weights = str(path / WEIGHTS_NAME)
        if not config.use_lora:
            vlm = build_vlm_from_config(json.loads((path / VLM_CONFIG_NAME).read_text()))
            model = cls(config, vlm=vlm)
            model.load_state_dict(load_file(weights, device="cpu"), strict=True)
            return model.to(device)

        model = cls(config)  # the base VLM: of config.finetune_from, else the pretrained one at config.vlm_path
        with safe_open(weights, framework="pt") as f:
            trained_on = (f.metadata() or {}).get(FINGERPRINT_KEY)
        if trained_on != model.base_fingerprint:
            raise ValueError(
                f"the adapters in {path} were trained on a different VLM than the one at "
                f"{config.finetune_from or config.vlm_path!r} (fingerprint {trained_on} != {model.base_fingerprint})"
            )
        missing, unexpected = model.load_state_dict(load_file(weights, device="cpu"), strict=False)
        missing = [key for key in missing if not is_frozen_vlm_weight(key)]
        if missing or unexpected:
            raise RuntimeError(f"{weights} does not fit the model: missing {missing}, unexpected {unexpected}")
        if merge_lora:
            model.merge_lora()
        return model.to(device)
