# STARFlow policies: exact-likelihood autoregressive flows over action chunks

A minimal implementation of the TarFlow / STARFlow action policies, in two independent parts:

| directory | what | built on | settings |
|---|---|---|---|
| `manipulation/` | **QwenTarFlow**: a vision-language-action model whose deep flow block is the VLM itself (Qwen3-VL-4B) | [starVLA](https://github.com/starVLA/starVLA) (pinned commit) | RoboCasa GR1 tabletop, RoboTwin 2.0 (clean, clean + randomized), RoboDojo (with reasoning) |
| `g1/` | **TarFlow policies for the Unitree G1**: 3-point tracking (head + two wrists) and text → action | [SuperMimic](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) (simulator, tracker, data) | whole-body 29-DoF control at 50 Hz |

Each part is a small set of files that goes on top of its public code base; see the README inside. Nothing here depends on
a particular cluster: every path in the configs is relative, and the launch commands are the standard ones of the two
code bases (`accelerate launch`, `torchrun`).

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
* **Deep block**: an affine autoregressive block that reads the context. In `manipulation/` it is the VLM: chunk token `j`
  enters the VLM sequence at the j-th action placeholder as `deep_in(u_{j-1})`, and the hidden state there gives
  `(mu_j, sigma_j)` of `u_j`. In `g1/` it is a transformer over `[condition | state history | chunk tokens]`.
* **Numerics**: sandwich RMSNorm, 1-D RoPE, SwiGLU (8/3 h), head_dim 128; affine head
  `sigma = softplus(s + softplus^-1(1)) + 1e-4`, zero-initialised (the flow is the identity at init); `mu`, `sigma`, `z`
  and the log-det are computed in fp32.
* **Sampling**: the deep block samples at temperature 1. With classifier-free guidance, it combines the conditional and
  unconditional Gaussians at each step (STARFlow Prop. 2). Each shallow block decodes in its own temporal order with
  a fresh key/value cache. One **score-denoising (Tweedie) step** `x <- x + sigma^2 * grad_x log p(x | context)`
  refines the action proposal. Guided sampling also uses the conditional density for this correction.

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

The score `grad_x log p(x)` can be computed in two ways, selected by one option (`score_mode` in `manipulation/`,
`score=` in `g1/`); both are exact and agree to float precision:

* `full` (default): run the whole flow at the final `x` (shallow blocks, then the deep block on the cached context) and
  back-propagate through all of it once.
* `layerwise`: along the decode, each block hands `(sample, score)` to the next. Starting from the base score
  `s_z = -z`, a block with decoded output `x` and input-side score `s_y` returns

  ```
  s_x = J(x)^T s_y + grad_x log|det J(x)|,      J = dy/dx  of that block
  ```

  with one forward (re-encode its own output) and one backward (a vector-Jacobian product) of that block alone: first
  the deep block (`z -> u`), then the shallow blocks in reverse (`u -> x`). Guidance is not supported in this mode.

`manipulation/starVLA/examples/TarFlow/tools/check_layerwise_score.py` checks the recursion against the full score and
central differences in float64 (a few seconds on a CPU). Compute scores in float32: under bf16 autocast the two modes
differ by a few percent from each other and from the float32 score.
