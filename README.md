# STARFlow Policy: Learning Robot Actions with Normalizing Flows

A minimal implementation of the TarFlow / STARFlow action policies, in two independent parts:

| directory | what | built on | settings |
|---|---|---|---|
| `manipulation/` | **QwenStarFlow**: a vision-language-action model whose deep flow block is the VLM itself (Qwen3-VL-4B), trained in full or under LoRA adapters. **ContextStarFlow**: on the same flow code, a single-arm policy with the VLM (SmolVLM-500M) as the condition and a deep block trained from scratch | self-contained: transformers ≥ 5, accelerate, peft | RoboTwin 2.0 (bimanual, 50-step chunks of 14 joint targets); a real xArm7 (LoRA fine-tuning, deployment client and policy server); LIBERO (single arm, 10-step chunks of 7 end-effector deltas; inference from nfvla checkpoints) |
| `g1/` | **TarFlow policies for the Unitree G1**: 3-point tracking (head + two wrists) and text → action | [SuperMimic](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) (simulator, tracker, data), a git submodule under `thirdparty/` | whole-body 29-DoF control at 50 Hz |

`manipulation/` holds its own model, trainer and data code; `g1/` is a small package that runs on SuperMimic,
checked out under `thirdparty/` as a git submodule. See the README inside each. Nothing here depends on a particular
cluster: every path in the configs is relative, and the launch commands are the standard ones (`accelerate launch`,
`torchrun`).

## Getting the code

```bash
git clone --recursive https://github.com/GMLR-Penn/STARFlow-Policy.git
# in a clone made without --recursive:
git submodule update --init --recursive
```

The submodule (`thirdparty/SuperMimic-Repro-Sim2Real`, commit `f8f60d7`) is needed only for `g1/`.

## Checkpoints

The trained `manipulation/` checkpoints are on the Hugging Face Hub, in
[`Rayykia/STARFlow-Policy`](https://huggingface.co/Rayykia/STARFlow-Policy):

| name | policy | trained on | size |
|---|---|---|---|
| `Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean` | QwenStarFlow | RoboTwin 2.0 `demo_clean` | 18.2 GB |
| `Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO` | ContextStarFlow | LIBERO | 3.2 GB |

The loaders and scripts of `manipulation/` take these names in place of a checkpoint directory and download
the checkpoint on first use: `StarFlowPolicy.from_checkpoint("Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean")`.
See [Checkpoints](manipulation/README.md#checkpoints) in `manipulation/README.md`.

## The model in one page

An action chunk `a` (K steps × A dims, standardised per dim) is modelled by an autoregressive normalizing flow with exact
likelihood:

```
x = a + sigma * eps                      data noise, sigma in std units (0.05 - 0.1)
x --shallow blocks--> u --deep block--> z ~ N(0, I)
loss = -log p(x) = 0.5 |z|^2 - log|det dz/dx| + const        (per scalar)
```

* **Shallow blocks** (3 blocks × 2-3 layers): unconditional affine autoregressive blocks over the K chunk tokens,
  alternating scan direction. One token = one action step; there is no autoregression inside a token.
* **Deep block**: an affine autoregressive block that reads the context. In `manipulation/` it is the VLM: the chunk
  tokens follow the chat prompt (the camera frames, then the instruction) as `<sos>, deep_in(u_0), ..., deep_in(u_{K-2})`,
  and the hidden state at token `j` gives `(mu_j, sigma_j)` of `u_j`. In `g1/` it is a transformer over
  `[condition | state history | chunk tokens]`. The second policy of `manipulation/` (ContextStarFlow) is of
  that kind too: a transformer trained from scratch over `[robot state | VLM tokens | chunk tokens]`, where
  the VLM tokens are SmolVLM's hidden states for the camera frames and the instruction; its shallow blocks
  can read the same context.
* **Numerics**: the affine heads are zero-initialised (the flow is the identity at init), and `mu`, `sigma`, `z` and the
  log-det are computed in fp32. `g1/`: sandwich RMSNorm, 1-D RoPE, SwiGLU (8/3 h), head_dim 128,
  `sigma = softplus(s + softplus^-1(1)) + 1e-4`. `manipulation/`: pre-norm LayerNorm, 1-D RoPE, GELU MLP (4 h),
  head_dim 64 in the shallow blocks, `sigma = softplus(s + softplus^-1(1))` with `s` and `mu` bounded to ±4 by
  `c * tanh(. / c)`.
* **Sampling**: the deep block samples at temperature 1. Each shallow block decodes in its own temporal order with
  a fresh key/value cache. One **score-denoising (Tweedie) step** `x <- x + sigma^2 * grad_x log p(x | context)`
  refines the action proposal. `g1/` also has classifier-free guidance, which combines the conditional and
  unconditional Gaussians at each step (STARFlow Prop. 2); guided sampling uses the conditional density for the
  Tweedie step. In `manipulation/` the Tweedie step is applied by the benchmark and deployment servers
  (RoboTwin: `benchmark/robotwin/starflow_infer.py`; LIBERO: `ContextStarFlowPolicy.denoise`; xArm7:
  `deploy-xarm/policy_server.py`); `StarFlowPolicy.predict` and `ContextPolicy.predict` return the sample as
  drawn unless asked to denoise.

### Shallow scan order

`shallow_order` assigns one temporal direction to each shallow block, listed from the deep block toward the actions.
`F` scans from the first step to the last and `R` scans in reverse. Each block keeps its direction in both passes.
Training visits the same blocks in reverse layer order when computing the likelihood.

| Setting | Training (actions to noise) | Sampling (noise to actions) |
|---|---|---|
| Default `RFR` | R → F → R → deep F | deep F → R → F → R |
| Original recipes `FRF` | F → R → F → deep F | deep F → F → R → F |

Use `framework.action_model.shallow_order` in the manipulation YAMLs or `--shallow-order` in the G1 trainers.
The supplied recipes pin `FRF` to reproduce the original runs. Use a new run directory when changing the order.

### Score denoising: `full` and `layerwise`

In `g1/` the score `grad_x log p(x)` can be computed in two ways, selected by one option (`score=`); both are exact and
agree to float precision:

* `full` (default): run the whole flow at the final `x` (shallow blocks, then the deep block on the cached context) and
  back-propagate through all of it once.
* `layerwise`: along the decode, each block hands `(sample, score)` to the next. Starting from the base score
  `s_z = -z`, a block with decoded output `x` and input-side score `s_y` returns

  ```
  s_x = J(x)^T s_y + grad_x log|det J(x)|,      J = dy/dx  of that block
  ```

  with one forward (re-encode its own output) and one backward (a vector-Jacobian product) of that block alone: first
  the deep block (`z -> u`), then the shallow blocks in reverse (`u -> x`). Guidance is not supported in this mode.

Compute scores in float32: under bf16 autocast the two modes differ by a few percent from each other and from the
float32 score.

`manipulation/` computes the full score. For QwenStarFlow the prompt is encoded once, and its key/value cache serves
both the sampler and the likelihood pass, whose graph then spans the action tokens only; for ContextStarFlow the
context (VLM tokens and state) is computed once and the six flow blocks are differentiated.

Closed-loop benchmarks are in `manipulation/benchmark/`: RoboTwin 2.0 for QwenStarFlow and LIBERO for ContextStarFlow.
