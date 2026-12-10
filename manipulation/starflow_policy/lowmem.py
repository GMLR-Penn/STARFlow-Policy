"""Strict, low-memory load of a full checkpoint.

``QwenStarFlowPolicy.from_checkpoint`` builds a randomly initialised model and then reads a second full copy
of the weights from ``model.safetensors``: host memory of about twice the checkpoint (36 GB for the 4.55 B
float32 parameters, 18.2 GB, of the RoboTwin checkpoint), and the whole model in float32 on the GPU.
``load_low_memory`` builds the model on the meta device and fills it tensor by tensor from the memory-mapped
file, so neither the host nor the GPU ever holds more than the model keeps: under 1 GiB of host memory of the
process's own for that checkpoint (the mapped pages are page cache). It is also the faster way to load on a
large machine (3 s from a warm page cache).

With ``vlm_precision="bf16"`` the weights and biases of the VLM's Linear / Conv layers are stored in bfloat16
(8.7 GB on the GPU for that checkpoint) and the VLM has to run under bf16 autocast. Every other parameter
(norm gains, position tables, the shallow flow, ``deep_in``, ``<sos>``, ``deep_head``) stays float32. Those
are the numerics of bf16 autocast over float32 weights, which casts exactly those weights at every call:
``StarFlowPolicy(precision="bf16")`` samples the same actions from either loader (tests/test_lowmem.py).

The token-embedding table (389 M parameters of Qwen3-VL-4B, lookups only) is kept in host memory in float32,
mapped from the weights file, which therefore must not be overwritten while the model is in use.

Full checkpoints only. A LoRA checkpoint holds adapters that are merged into a pretrained VLM in float32
first: ``QwenStarFlowPolicy.from_checkpoint(path, merge_lora=True)``.

Ported from ``load_model`` in ``benchmark/starflow_infer.py`` of starflow-policy (branch ``main``, 33af5b4).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import StarFlowPolicyConfig
from .hub import resolve_checkpoint
from .model import CONFIG_NAME, VLM_CONFIG_NAME, WEIGHTS_NAME, QwenStarFlowPolicy, build_vlm_from_config

EMBED_KEY = "vlm.language_model.embed_tokens.weight"


class HostEmbedding(nn.Module):
    """Token-embedding table kept in host memory (float32). Lookups only; results go to the ids' device."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self._table = [weight]  # neither a parameter nor a buffer: Module.to() leaves it where it is

    @property
    def weight(self) -> torch.Tensor:
        return self._table[0]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.to(self._table[0].device), self._table[0]).to(input_ids.device)


def _is_matmul_layer(module: nn.Module) -> bool:
    """Layers whose weight and bias autocast converts to the autocast dtype at every call."""
    return isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))


def load_low_memory(
    checkpoint: str | Path,
    device: str | torch.device = "cuda",
    vlm_precision: str = "bf16",
    verbose: bool = False,
) -> QwenStarFlowPolicy:
    """The model of a full checkpoint on ``device``, in eval mode with gradients off. ``checkpoint`` is a
    directory or a checkpoint on the Hugging Face Hub (``<user>/<repo>/<folder>``, ``hub.py``).

    ``vlm_precision``: ``bf16`` (see the module docstring; run the VLM under bf16 autocast) or ``fp32``.
    Names and shapes are checked against the model before any weight is read.
    """
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open

    if vlm_precision not in ("bf16", "fp32"):
        raise ValueError(f"vlm_precision must be bf16 or fp32, got {vlm_precision!r}")
    checkpoint = resolve_checkpoint(checkpoint)
    device = torch.device(device)
    tick = time.time()
    config = StarFlowPolicyConfig.load(checkpoint / CONFIG_NAME)
    if config.use_lora:
        raise ValueError(
            f"{checkpoint} is a LoRA checkpoint (adapters and flow, without the VLM under them); "
            "load it with QwenStarFlowPolicy.from_checkpoint(path, merge_lora=True)"
        )
    with init_empty_weights():
        vlm = build_vlm_from_config(json.loads((checkpoint / VLM_CONFIG_NAME).read_text()))
    counts = {"bf16": 0, "fp32": 0, "host": 0}
    with safe_open(str(checkpoint / WEIGHTS_NAME), framework="pt", device="cpu") as weights:
        stored = set(weights.keys())
        if EMBED_KEY not in stored:
            raise RuntimeError(f"{checkpoint / WEIGHTS_NAME} has no {EMBED_KEY}: not a full checkpoint")
        # QwenStarFlowPolicy.__init__ reads the std of the token embeddings, so they must be real first.
        embed = weights.get_tensor(EMBED_KEY).float()
        set_module_tensor_to_device(vlm, EMBED_KEY.removeprefix("vlm."), "cpu", value=embed)
        model = QwenStarFlowPolicy(config, vlm=vlm)
        expected = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
        if stored != set(expected):
            raise RuntimeError(
                f"checkpoint / model key mismatch: missing in the checkpoint {sorted(set(expected) - stored)[:5]}, "
                f"unexpected {sorted(stored - set(expected))[:5]}"
            )
        shapes = {name: tuple(weights.get_slice(name).get_shape()) for name in stored}
        wrong = [f"{name}: checkpoint {shapes[name]} vs model {expected[name]}" for name in sorted(stored) if shapes[name] != expected[name]]
        if wrong:
            raise RuntimeError("checkpoint / model shape mismatch: " + "; ".join(wrong[:5]))
        for name in sorted(stored):
            if name == EMBED_KEY:
                counts["host"] += embed.numel()
                continue
            tensor = weights.get_tensor(name)
            owner = model.get_submodule(name.rpartition(".")[0])
            half = vlm_precision == "bf16" and name.startswith("vlm.") and _is_matmul_layer(owner)
            set_module_tensor_to_device(
                model, name, device, value=tensor, dtype=torch.bfloat16 if half else torch.float32
            )
            counts["bf16" if half else "fp32"] += tensor.numel()
    model.vlm.language_model.embed_tokens = HostEmbedding(embed)
    model.to(device)  # non-persistent buffers (RoPE tables); parameters are already in place
    stray = [name for name, p in model.named_parameters() if p.is_meta or p.device.type != device.type]
    if stray:
        raise RuntimeError(f"parameters not materialised on {device}: {stray[:5]}")
    model.eval().requires_grad_(False)
    if verbose:
        gpu = f", {torch.cuda.memory_allocated() / 2**30:.2f} GiB on the GPU" if device.type == "cuda" else ""
        print(
            f"loaded {checkpoint} in {time.time() - tick:.0f}s: {counts['bf16'] / 1e9:.3f} B parameters in bf16, "
            f"{counts['fp32'] / 1e9:.3f} B in fp32 on {device}, {counts['host'] / 1e9:.3f} B (token embeddings) "
            f"in host memory{gpu}",
            flush=True,
        )
    return model
