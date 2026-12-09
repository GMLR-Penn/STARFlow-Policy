"""QwenTarFlow: a vision-language-action policy whose action head is an exact-likelihood autoregressive normalizing
flow (TarFlow / STARFlow) and whose deep flow block is the VLM itself.

The prompt is the one of QwenOFT: images + instruction (+ discretised state text) + K action placeholder tokens.
The action chunk is modelled as

  x = standardised min-max-normalised chunk + sigma * eps              (data noise, sigma in std units)
  x --shallow AF blocks (outside the VLM, unconditional)--> u          (with log-det)
  u --deep block = Qwen3-VL--> z ~ N(0, I):  the embedding of placeholder j is replaced by deep_in(u_{j-1}) (a learned
      SOS at j = 0) through a forward hook on the input embedding layer, so the causal VLM sees images + text + u_{<j};
      its last hidden state at placeholder j gives (mu_j, sigma_j) of u_j through a zero-initialised affine head.
  loss = exact negative log-likelihood per scalar. No other loss, no world model.

Inference: prefill the VLM on the prompt up to the first placeholder (KV cache), decode the K tokens one at a time at
temperature 1 (optional classifier-free guidance against the empty instruction, STARFlow Prop. 2), invert the shallow
blocks, then one score-denoising (Tweedie) step x + sigma^2 grad_x log p(x) under the model's own density. The score is
computed either by differentiating the whole flow at the final x (score_mode "full") or block by block along the
decode, each block doing one forward and one backward of itself (score_mode "layerwise"). The result is the
min-max-normalised chunk; the policy server un-normalises it exactly as for the other starVLA heads.

Reasoning (framework.action_model.reasoning): the prompt carries "Memory: <text>." and the model first writes
"<think>thought</think>" (cross-entropy on the thought tokens, added to the flow NLL), then the action placeholders
follow. Examples carry "memory" (the text carried in from the previous query) and, in training, "thought" (the label).
"""

import contextlib
import random
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import add_discretized_state_to_instruction, merge_framework_config
from starVLA.model.modules.action_model.TarFlow_ActionHeader import TarFlowActionHead, guided
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images


@dataclass
class QwenTarFlowDefaultConfig:
    name: str = "QwenTarFlow"
    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "./playground/Pretrained_models/Qwen3-VL-4B-Instruct",
            "attn_implementation": "sdpa",
        }
    )
    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "TarFlow",
            "action_dim": 29,
            "action_horizon": 16,
            # shallow blocks: 3 blocks x 3 layers, head_dim 128, SwiGLU 8/3 h
            "shallow_blocks": 3,
            "shallow_order": None,  # alternate R, F, ... after the forward deep block
            "shallow_layers": 3,
            "shallow_hidden": 1024,
            "shallow_ffn": 2736,
            "rope_theta": 512.0,
            # flow numerics
            "sigma": 0.1,  # data noise on the standardised actions (std units)
            "sigma_floor": 1.0e-4,
            "sos_init_std": 0.02,
            "norm_eps": 1.0e-6,
            # per-dim mean / std of the min-max-normalised actions (json with "mean", "std")
            "norm_stats_path": None,
            # classifier-free guidance: the instruction is dropped with this probability during training
            "cfg_dropout": 0.05,
            "cfg_scale": 1.0,  # 1 = no guidance at inference
            # score denoising after sampling: x + sigma^2 * score. score_mode "full": the whole flow is differentiated at
            # the final x; "layerwise": each block hands (sample, score) to the next along the decode (no guidance)
            "tweedie": True,
            "score_mode": "full",
            # clamp the chunk to [-1, 1], the min-max range of the training actions
            "clip_actions": True,
            # run the whole decode (thought, AR decode, shallow inverse, score) in float32 instead of bf16 autocast;
            # the policy server then keeps the parameters in float32
            "decode_fp32": False,
            # reasoning: "Memory: <memory>. <think>thought</think>" before the action placeholders; the cross-entropy of
            # the thought tokens (incl. </think>) is added to the flow NLL with weight text_loss_weight
            "reasoning": False,
            "text_loss_weight": 1.0,
            "max_thought_tokens": 48,
        }
    )


@FRAMEWORK_REGISTRY.register("QwenTarFlow")
class QwenTarFlow(baseframework):
    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(QwenTarFlowDefaultConfig, config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        self.action_model = TarFlowActionHead(self.config, self.qwen_vl_interface.model.config.hidden_size)
        self.chunk_len = self.action_model.chunk
        tok = self.qwen_vl_interface.processor.tokenizer
        self.action_token = "🔍"
        self.action_token_id = tok(self.action_token, add_special_tokens=False)["input_ids"][0]
        self.reasoning = bool(self.config.framework.action_model.get("reasoning", False))
        self.think_id, self.end_think_id = tok.convert_tokens_to_ids("<think>"), tok.convert_tokens_to_ids("</think>")
        self._pending_embeds = None
        self.qwen_vl_interface.model.get_input_embeddings().register_forward_hook(self._embed_hook)

    # ------------------------------------------------------------------ prompt and deep-block input injection
    def _embed_hook(self, module, inputs, output):
        """Replace the placeholder-token embeddings by the flow's deep-block inputs (row-major = temporal order)."""
        if self._pending_embeds is None:
            return output
        emb = self._pending_embeds.reshape(-1, self._pending_embeds.shape[-1])
        mask = inputs[0] == self.action_token_id
        if int(mask.sum()) != emb.shape[0]:
            raise RuntimeError(f"{int(mask.sum())} action placeholders in the prompt, {emb.shape[0]} embeddings")
        out = output.clone()
        out[mask] = emb.to(out.dtype)
        return out

    def _instructions(self, examples: List[dict]) -> List[str]:
        """Task instruction; examples that carry a proprio "state" get it appended as discretised text (as QwenOFT)."""
        instructions = [ex["lang"] for ex in examples]
        if "state" not in examples[0]:
            return instructions
        return add_discretized_state_to_instruction(instructions, [ex["state"] for ex in examples])

    def _prompts(self, instructions: List[str], memory: Optional[List[str]] = None,
                 thoughts: Optional[List[str]] = None) -> List[str]:
        """With reasoning and thoughts = None, the prompt ends with the <think> that opens the thought to generate."""
        request = f" Please predict the next {self.chunk_len} robot actions: <action>{self.action_token * self.chunk_len}<action>."
        if not self.reasoning:
            return [ins + request for ins in instructions]
        heads = [f"{ins} Memory: {m}. <think>" for ins, m in zip(instructions, memory)]
        return heads if thoughts is None else [h + t + "</think>" + request for h, t in zip(heads, thoughts)]

    @staticmethod
    def _memory(examples: List[dict]) -> List[str]:
        return [ex["memory"] or "none" for ex in examples]

    def _thought_ce(self, hidden: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Mean cross-entropy of the thought tokens: every token after <think> up to and including </think>, predicted
        from the hidden state one position earlier."""
        n_open, n_close = (ids == self.think_id).sum(1), (ids == self.end_think_id).sum(1)
        if not (bool((n_open == 1).all()) and bool((n_close == 1).all())):
            raise RuntimeError(f"expected one <think> and one </think> per prompt, got {n_open.tolist()} / {n_close.tolist()}")
        start, end = (ids == self.think_id).float().argmax(1), (ids == self.end_think_id).float().argmax(1)
        rows, pos = [], []
        for i in range(ids.shape[0]):
            j = torch.arange(int(start[i]) + 1, int(end[i]) + 1, device=ids.device)
            rows.append(torch.full_like(j, i))
            pos.append(j)
        rows, pos = torch.cat(rows), torch.cat(pos)
        logits = self.qwen_vl_interface.model.lm_head(hidden[rows, pos - 1]).float()
        return F.cross_entropy(logits, ids[rows, pos])

    def _gather(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """(B, L, H) -> (B, K, H) at the K placeholder positions, temporal order."""
        mask = input_ids == self.action_token_id
        b, l, h = hidden.shape
        idx = torch.arange(l, device=hidden.device).expand(b, l)
        pos = torch.where(mask, idx, torch.full_like(idx, -1)).topk(self.chunk_len, -1).values.sort(-1).values
        return hidden.gather(1, pos.unsqueeze(-1).expand(-1, -1, h))

    def _deep(self, **kwargs):
        """Qwen3-VL backbone without the LM head (hidden states only)."""
        return self.qwen_vl_interface.model.model(**kwargs)

    # ------------------------------------------------------------------ training
    def forward(self, examples: List[dict] = None, **kwargs) -> dict:
        head = self.action_model
        a_cfg = self.config.framework.action_model
        images = [ex["image"] for ex in examples]
        instructions = self._instructions(examples)
        p = float(a_cfg.get("cfg_dropout", 0.0))
        if self.training and p > 0:
            instructions = ["" if random.random() < p else s for s in instructions]
        memory = thoughts = None
        if self.reasoning:
            memory, thoughts = self._memory(examples), [ex["thought"] for ex in examples]
        actions = torch.as_tensor(np.array([ex["action"] for ex in examples]), dtype=torch.float32)[:, -self.chunk_len :]
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=images, instructions=self._prompts(instructions, memory, thoughts))
        x = head.standardize(actions.to(inputs["input_ids"].device))
        x = x + head.sigma * torch.randn_like(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            u, logdet = head.shallow_forward(x)
            self._pending_embeds = head.deep_inputs(u)
            try:
                out = self._deep(**inputs, use_cache=False)
            finally:
                self._pending_embeds = None
            mu, sigma = head.deep_head(self._gather(out.last_hidden_state, inputs["input_ids"]))
        z = (u - mu) / sigma
        nll = head.nll(z, logdet - torch.log(sigma).sum((1, 2)))
        if not self.reasoning:
            return {"action_loss": nll.mean()}
        text_loss = self._thought_ce(out.last_hidden_state, inputs["input_ids"])
        return {"action_loss": nll.mean(), "text_loss": text_loss,
                "aux_loss": float(a_cfg.get("text_loss_weight", 1.0)) * text_loss}

    # ------------------------------------------------------------------ inference
    def _fp32(self) -> bool:
        return bool(self.config.framework.action_model.get("decode_fp32", False))

    def _amp(self):
        return contextlib.nullcontext() if self._fp32() else torch.autocast("cuda", dtype=torch.bfloat16)

    def _dt(self):
        return torch.float32 if self._fp32() else torch.bfloat16

    @torch.no_grad()
    def predict_action(self, examples: List[dict] = None, cfg_scale: Optional[float] = None, **kwargs) -> dict:
        if type(examples) is not list:
            examples = [examples]
        a_cfg = self.config.framework.action_model
        omega = float(a_cfg.get("cfg_scale", 1.0) if cfg_scale is None else cfg_scale) - 1.0
        images = [to_pil_preserve(ex["image"]) for ex in examples]
        instructions = self._instructions(examples)
        size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if size:
            images = resize_images(images, target_size=size)
        b = len(examples)
        memory = thoughts = None
        if self.reasoning:
            memory = self._memory(examples)
            thoughts = self._generate_thoughts(images, instructions, memory)
        if omega > 0:  # unconditional branch = empty instruction, same images, decoded in the same batch
            images, instructions = images + images, instructions + [""] * b
            if self.reasoning:
                memory, thoughts = memory + memory, thoughts + thoughts
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=images, instructions=self._prompts(instructions, memory, thoughts))
        res = {"normalized_actions": self._decode(inputs, b, omega)}
        if self.reasoning:
            res["thoughts"] = thoughts[:b]
        return res

    @torch.no_grad()
    def _generate_thoughts(self, images, instructions: List[str], memory: List[str]) -> List[str]:
        """Greedy continuation of "... Memory: m. <think>" up to </think> (at least one token)."""
        inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=images, instructions=self._prompts(instructions, memory))
        ids, am = inputs["input_ids"], inputs["attention_mask"]
        rows = []
        for i in range(ids.shape[0]):  # drop the chat-template tail after <think>, then left-pad again
            real = ids[i][am[i].bool()]
            rows.append(real[: int(torch.nonzero(real == self.think_id).flatten()[-1]) + 1])
        L = max(len(r) for r in rows)
        tok = self.qwen_vl_interface.processor.tokenizer
        new_ids = torch.full((len(rows), L), tok.pad_token_id, dtype=ids.dtype, device=ids.device)
        new_am = torch.zeros((len(rows), L), dtype=am.dtype, device=am.device)
        for i, r in enumerate(rows):
            new_ids[i, L - len(r):], new_am[i, L - len(r):] = r, 1
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}
        self.qwen_vl_interface.model.model.rope_deltas = None
        with self._amp():
            gen = self.qwen_vl_interface.model.generate(
                input_ids=new_ids, attention_mask=new_am, **extra, do_sample=False,
                max_new_tokens=int(self.config.framework.action_model.get("max_thought_tokens", 48)),
                eos_token_id=self.end_think_id, pad_token_id=tok.pad_token_id,
                begin_suppress_tokens=[self.end_think_id])
        self.qwen_vl_interface.model.model.rope_deltas = None
        out = []
        for g in gen[:, L:]:
            g = g.tolist()
            g = g[: g.index(self.end_think_id)] if self.end_think_id in g else g
            out.append(tok.decode(g, skip_special_tokens=True).strip())
        return out

    def _decode(self, inputs, b: int, omega: float) -> np.ndarray:
        """Prefill + AR decode of the K placeholders at T = 1 (rows b: = the guidance branch), shallow inverse, score
        denoising, destandardise, clip -> (b, K, A) min-max-normalised actions."""
        head = self.action_model
        a_cfg = self.config.framework.action_model
        ids, am = inputs["input_ids"], inputs["attention_mask"]
        first = (ids == self.action_token_id).float().argmax(1)
        if not bool((first == first[0]).all()):
            raise RuntimeError("placeholders are not aligned across the batch (expected left padding)")
        p0 = int(first[0])
        bt, k, dev = ids.shape[0], self.chunk_len, ids.device
        mode = str(a_cfg.get("score_mode", "full")) if a_cfg.get("tweedie", True) else None
        if mode not in (None, "full", "layerwise"):
            raise ValueError(f"score_mode must be full or layerwise, got {mode}")
        if mode == "layerwise" and omega > 0:
            raise NotImplementedError("layerwise score with guidance: the guided deep block reads both branches")
        prefix = {kk: v for kk, v in inputs.items() if kk not in ("input_ids", "attention_mask")}
        self.qwen_vl_interface.model.model.rope_deltas = None
        with self._amp():
            out = self._deep(input_ids=ids[:, :p0], attention_mask=am[:, :p0], use_cache=True,
                             cache_position=torch.arange(p0, device=dev), **prefix)
            cache = out.past_key_values
            mask = am[:, :p0]
            u = torch.zeros(bt, k, head.dim, device=dev)
            z = torch.zeros(b, k, head.dim, device=dev)  # the base sample
            tok = head.deep_sos.expand(bt, 1, -1)
            for j in range(k):
                mask = torch.cat([mask, torch.ones(bt, 1, dtype=mask.dtype, device=dev)], 1)
                o = self._deep(inputs_embeds=tok.to(self._dt()), attention_mask=mask, past_key_values=cache,
                               use_cache=True, cache_position=torch.tensor([p0 + j], device=dev))
                mu, sigma = head.deep_head(o.last_hidden_state[:, -1])
                if omega > 0:
                    mu, sigma = guided(mu[:b], sigma[:b], mu[b:], sigma[b:], omega)
                z[:, j] = torch.randn_like(mu)
                uj = mu + sigma * z[:, j]  # T = 1
                if omega > 0:
                    uj = torch.cat([uj, uj], 0)
                u[:, j] = uj
                tok = head.deep_in(uj)[:, None]
        cache.crop(p0)  # back to the prompt prefix: the score passes re-read the chunk tokens
        if mode == "layerwise":
            x, s = self._score_layerwise(u[:b], z, cache, am[:, :p0], p0)
        else:
            with self._amp():
                x = head.shallow_inverse(u[:b])
            s = self._score_full(x, cache, am[:, :p0], p0, bt, b) if mode == "full" else None
        if s is not None:
            if not torch.isfinite(s).all():
                raise RuntimeError("non-finite score in the denoising step")
            x = x + head.sigma**2 * s
        actions = head.destandardize(x).float()
        if a_cfg.get("clip_actions", True):
            actions = actions.clamp(-1.0, 1.0)
        return actions.cpu().numpy()

    def _deep_params(self, u: torch.Tensor, cache, mask: torch.Tensor, p0: int):
        """(mu, sigma) of all K chunk tokens in one teacher-forced pass on the prompt-prefix cache."""
        head, k, dev = self.action_model, self.chunk_len, u.device
        o = self._deep(inputs_embeds=head.deep_inputs(u).to(self._dt()),
                       attention_mask=torch.cat([mask, torch.ones(u.shape[0], k, dtype=mask.dtype, device=dev)], 1),
                       past_key_values=cache, use_cache=True, cache_position=torch.arange(p0, p0 + k, device=dev))
        return head.deep_head(o.last_hidden_state)

    def _score_full(self, x: torch.Tensor, cache, mask: torch.Tensor, p0: int, bt: int, b: int) -> torch.Tensor:
        """grad_x log p(x | context): one pass of the whole flow at x (shallow blocks, then the VLM on the prefix
        cache) and one backward through all of it. With guidance, the score of the conditional density."""
        head = self.action_model
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            xx = torch.cat([x, x], 0) if bt > b else x
            with self._amp():
                u, logdet = head.shallow_forward(xx)
                mu, sigma = self._deep_params(u, cache, mask, p0)
            z = (u - mu) / sigma
            logp = -0.5 * z.square().sum((1, 2)) + logdet - torch.log(sigma).sum((1, 2))
            (g,) = torch.autograd.grad(logp[:b].sum(), x)
        return g

    def _score_layerwise(self, u: torch.Tensor, z: torch.Tensor, cache, mask: torch.Tensor, p0: int):
        """The same score, block by block in decode order: the base score s_z = -z enters the deep block (z -> u), then
        the shallow blocks in reverse (u -> x). Every block re-encodes its own output once (forward) and takes one
        vector-Jacobian product (backward): s_out = J^T s_in + grad log|det J|, J = d(block input) / d(block output).
        Returns the decoded x and its score. No guidance."""
        head = self.action_model
        with torch.enable_grad():
            u_leaf = u.detach().float().requires_grad_(True)
            with self._amp():
                mu, sigma = self._deep_params(u_leaf, cache, mask, p0)
            z_rec = (u_leaf - mu) / sigma
            (s,) = torch.autograd.grad((-z.float() * z_rec).sum() - torch.log(sigma).sum(), u_leaf)
        y = u
        for blk in reversed(head.shallow):
            with self._amp():
                x = blk.inverse(y)
                s = blk.score(x, s)
            y = x
        return y, s
