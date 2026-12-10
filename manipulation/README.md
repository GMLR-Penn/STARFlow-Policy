# starflow-policy

A TARFlow action policy whose **deep block is Qwen3-VL-4B-Instruct**, trained by exact maximum
likelihood on RoboTwin 2.0. The VLM encodes the camera frames and the instruction with its own
vision tower and tokenizer, then autoregressively predicts the affine flow parameters of a
50-step, 14-D joint-space action chunk. Three small unconditioned flow blocks sit between the
actions and the VLM. No proprioception is used.

This directory is the starflow-policy repository at branch `lora` (commit `508f8bb`): the model, the
trainer, the RoboTwin and xArm7 data code, and the xArm7 deployment in `deploy-xarm/`, as they are there.
Two things were added here:

* `starflow_policy/lowmem.py`, which loads a full checkpoint on a computer with less memory than twice
  the checkpoint ([Loading on a small computer](#loading-on-a-small-computer));
* a second, single-arm policy on the same flow code, in which the VLM is a condition and the deep block
  is trained from scratch: nfvla's `context_nf`
  ([A second policy: the VLM as the condition](#a-second-policy-the-vlm-as-the-condition)).

## Model

```
a  normalised action chunk [H=50, D=14]  (+ N(0, 0.05^2) noise in training)
│
│  shallow flow: 3 blocks x 3 transformer layers, 1024 wide, unconditioned (113.5 M parameters)
│                each block is an autoregressive affine flow over the action tokens;
│                directions alternate  reversed -> forward -> reversed
u
│  deep block: Qwen3-VL-4B (4.44 B parameters: trained, or frozen under LoRA adapters), causal attention over
│
│     <|im_start|>user  [head cam][left wrist cam][right wrist cam]  instruction  <|im_end|>
│     <|im_start|>assistant  <sos>  deep_in(u_0)  deep_in(u_1)  ...  deep_in(u_{H-2})
│                              │        │                                  │
│                          deep_head deep_head                         deep_head
│                         (mu_0, s_0) (mu_1, s_1)        ...         (mu_{H-1}, s_{H-1})
z_j = (u_j - mu_j) / sigma_j                                loss = 0.5 z^2 - sum log|det|
```

* **Action tokens.** Token 0 after the prompt is a learnable `<sos>`; token `j` is `deep_in(u_{j-1})`
  (a linear layer). The VLM output at token `j` goes through `deep_head` (LayerNorm + zero-initialised
  linear) to give `(mu_j, sigma_j)` for `u_j`. Because the VLM is causal, these depend on the images,
  the instruction and `u_{<j}` only. Every action token is transformed, including `u_0`.
* **Shallow blocks** are standard TARFlow blocks: token `t` is transformed with parameters computed from
  tokens `< t` in the block's order, the first token is left unchanged, and consecutive blocks reverse
  the order. The deep block runs in temporal order, so the shallow block next to it is reversed.
* **Sampling** inverts the chain: `z ~ N(0, I)`, the VLM generates `u` one token at a time with a KV
  cache (one pass over the prompt, then 49 single-token steps), then the shallow blocks are inverted.
* Couplings use `sigma = softplus(raw + c)` with raw scale and shift soft-clipped to ±4
  (`use_softplus`, `soft_clip`; the settings of nfvla's `context_nf`), and are evaluated in float32
  under bf16 autocast.
* **LoRA.** With `use_lora: true` (`configs/train/qwen_starflow_lora_real.yaml`, rank 32; the other configs
  train the whole VLM) the pretrained VLM is frozen and a low-rank adapter is trained on each of its 356
  linear layers: the attention and MLP projections of the language model, the vision blocks and the
  mergers, 80.5 M parameters in all (peft; openvla-oft's recipe with `lora_alpha: 16`). `B` starts at
  zero, so training starts from the pretrained VLM. The shallow flow, `deep_in`, `<sos>` and `deep_head`
  are trained in full either way. `use_lora` is the only switch: while it is false (the default) every
  VLM weight is trained and `lora_rank`, `lora_alpha`, `lora_dropout` and `lora_vision` are not used;
  `lora_vision: false` keeps the adapters out of the vision tower.
* **Fine-tuning a checkpoint.** `finetune_from: <checkpoint directory>` starts a run from the VLM of
  another run's policy, and from its flow when the action dimension is the same; `null`, the default,
  starts from the pretrained VLM and a fresh flow. See
  [Fine-tuning a checkpoint](#fine-tuning-a-checkpoint).

Everything above is a config key (`configs/train/qwen_starflow.yaml`): `num_actions`, `shallow_blocks`,
`shallow_layers`, `shallow_hidden`, `noise_std`, `cameras`, `image_size`, ...

## Data and action normalisation

`scripts/prepare_robotwin.py` indexes the episodes under `../RoboTwin/data/{demo_clean,demo_randomized}`
(27,500 episodes, 6.1 M frames) and computes the statistics in one pass (3 s).

* **Sample**: the three camera frames at step `t` (240x320, resized to 256x320 = 80 tokens each), a random
  instruction from the episode's `seen` list, and the chunk `joint_action/vector[t+1 : t+51]`: the
  absolute joint targets that follow the observation, padded at the episode end by repeating the last one.
* **Normalisation** (`starflow_policy/normalize.py`), per action dimension
  `[left arm 6, left gripper, right arm 6, right gripper]`:
  1. arm joints are mapped to [-1, 1] with the dataset-wide min / max (`--joint_minmax global`: one scalar
     pair for all joints, the default; `per_dim`: one pair per joint); grippers are binarised to {0, 1} at 0.5;
  2. every dimension is z-scored with the mean / std of those values.

  At inference the gripper is decoded back to a hard {0, 1} command.
* **Augmentation** (training only, as in openvla-oft): a random crop of 90% of the image area and colour
  jitter. Inference uses the centre crop.

## Usage

```bash
conda activate nfvla                       # torch 2.15, transformers 5.22, peft 0.21; see requirements.txt
python scripts/prepare_robotwin.py --data_root ../RoboTwin/data      # -> data/metas, norm_stats

# full run on every visible GPU (accelerate / DDP, bf16)
bash scripts/train.sh configs/train/qwen_starflow.yaml
bash scripts/train.sh configs/train/qwen_starflow.yaml --resume_from runs/<run>/ckpt-20000
bash scripts/train.sh configs/train/qwen_starflow_lora_real.yaml      # xArm7 data with use_lora: true, on top of
                                                                     # the RoboTwin checkpoint in finetune_from
bash scripts/train.sh configs/train/qwen_starflow_lora_real.yaml --finetune_from ""   # ... of the pretrained VLM

# offline check of a checkpoint: flow round trip, sample error against the demonstrations, latency
python scripts/sample_check.py runs/<run>/ckpt-20000 --num_frames 64

# closed-loop benchmarks (benchmark/README.md): RoboTwin 2.0 for this policy, LIBERO for the context policy
bash benchmark/robotwin/setup_env.sh                      # once per machine: policy env + check of the setup
bash benchmark/robotwin/run.sh runs/<run>/ckpt-150000     # -> experiments/<run>/benchmark/ckpt-150000/

# the released checkpoints are on the Hugging Face Hub; their names go wherever a checkpoint directory goes
# and are downloaded on first use (Checkpoints, below)
python scripts/sample_check.py Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean --low_memory --precision bf16
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean
```

Any `train.py` flag can follow the config on the command line and overrides it. Inference:

```python
from starflow_policy.policy import StarFlowPolicy

# the released RoboTwin checkpoint, from the Hugging Face Hub (18 GB, downloaded once). On a 16 GB GPU:
# the VLM is stored in bf16 and the model is filled tensor by tensor
policy = StarFlowPolicy.from_checkpoint(
    "Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean", precision="bf16", low_memory=True
)
actions = policy.predict(                                              # [50, 14] absolute joint targets
    {"head_camera": head_rgb, "left_camera": left_rgb, "right_camera": right_rgb},   # (H, W, 3) uint8 RGB
    "stack the green block on the red block",
)

# a checkpoint directory of a run: full, or LoRA merged into the pretrained VLM; float32
policy = StarFlowPolicy.from_checkpoint("runs/<run>/ckpt-150000")
```

## Checkpoints

A checkpoint directory holds `model.safetensors`, `config.json`, `vlm_config.json`, `norm_stats.json`,
the tokenizer and the step.

* **LoRA** (`use_lora: true`): the weights file holds what was trained, the adapters and the flow
  (0.72 GiB), not the frozen VLM. Loading reads the pretrained VLM from `vlm_path` (the Hugging Face
  cache or a local directory) and puts the adapters on it. The file records a fingerprint of the VLM
  it was trained on, and loading on any other weights is refused.
  `QwenStarFlowPolicy.from_checkpoint(path)` keeps the adapters separate and trainable, which is what
  `--resume_from` uses; `StarFlowPolicy.from_checkpoint(path)` merges them into the VLM weights, so
  sampling costs what it does for a fully fine-tuned model. A merged model is an ordinary full model:
  `policy.model.save_checkpoint(directory)` writes it as a self-contained checkpoint.
* **Full** (`use_lora: false`, and every checkpoint written before LoRA): all weights, 17 GiB, loaded
  without the pretrained VLM.

### Released checkpoints: the Hugging Face Hub

The trained checkpoints are in the model repository
[`Rayykia/STARFlow-Policy`](https://huggingface.co/Rayykia/STARFlow-Policy), one folder each:

| name | policy | trained on | size |
|---|---|---|---|
| `Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean` | `QwenStarFlowPolicy`, full checkpoint | RoboTwin 2.0 `demo_clean`, 142,000 steps | 18.2 GB |
| `Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO` | `ContextStarFlowPolicy`, as nfvla wrote it plus its statistics ([below](#a-second-policy-the-vlm-as-the-condition)) | LIBERO, 200,000 steps | 3.2 GB |

A name `<user>/<repo>/<folder>` stands for a checkpoint directory everywhere in this repository:
`StarFlowPolicy`, `QwenStarFlowPolicy`, `ContextPolicy` and `ContextStarFlowPolicy.from_checkpoint`,
`load_low_memory`, `finetune_from`, `--resume_from`, `scripts/sample_check.py`, `scripts/convert_nfvla.py`, the
benchmark launchers and servers, `deploy-xarm/policy_server.py`. All of them go through
`starflow_policy/hub.py::resolve_checkpoint`:

* A directory of that name, if there is one, is taken as it is; only otherwise is the name looked up on the
  Hub. `hf://` in front names the Hub whatever is on the disk, and `@<revision>` at the end pins a branch, a
  tag or a commit: `hf://Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean@main`.
* The files of that one folder are downloaded into the Hub cache (`~/.cache/huggingface/hub`; `HF_HOME` or
  `HF_HUB_CACHE` move it) the first time and read from there afterwards, also with `HF_HUB_OFFLINE=1`. The
  low-memory loader maps the weights file from the cache as it does from a directory.
* `python scripts/download_checkpoint.py <name>` downloads ahead of time and prints the directory. For a
  copy outside the cache: `hf download Rayykia/STARFlow-Policy --include "QwenStarFlow_RoboTwin_clean/*"
  --local-dir runs` writes `runs/QwenStarFlow_RoboTwin_clean`, an ordinary checkpoint directory.
* While the repository is private, the computer has to be logged in to an account that may read it
  (`hf auth login`, or `HF_TOKEN`).

### Loading on a small computer

`QwenStarFlowPolicy.from_checkpoint` builds a randomly initialised model and then reads the weights
file into a second copy: for a full checkpoint that is about 36 GB of host memory, and 17 GiB of the
GPU in float32. `low_memory=True` (`StarFlowPolicy.from_checkpoint`, `scripts/sample_check.py
--low_memory`; `starflow_policy/lowmem.py`) builds the model without weights and fills it one tensor at
a time from the memory-mapped file, checking every name and shape against the model first. The process
then allocates under 1 GiB of host memory of its own; the mapped pages of the file are page cache, which
the system takes back when it needs the memory. The token-embedding table (1.45 GiB, lookups only) is
not moved to the GPU.

`precision` then also decides how the VLM is stored. With `bf16` the weights and biases of its Linear
and Conv layers are kept in bfloat16, the values bf16 autocast rounds them to at every call; the
shallow flow, `deep_in`, `<sos>`, `deep_head`, the norms and the couplings stay float32. The sampled
actions are those of `precision="bf16"` with the ordinary loader, and what
bf16 costs against float32 is described under [Memory and speed](#memory-and-speed). With `fp32`
nothing is rounded and the GPU holds all 17 GiB.

Measured on one RTX 4080 SUPER (16 GB) with 30 GB of host memory, for the RoboTwin checkpoint
`qwen_starflow_clean` at step 142,000 (4.55 B parameters, 18.2 GB): loaded in 3 s once the file is in
the page cache, 8.0 GiB of the GPU after loading and 8.2 GiB at the peak of sampling, 0.9 s per chunk at
batch 1. The sampled chunk is bit-identical to the one starflow-policy's own code gives for the same
frames, instruction and latent.

This is for full checkpoints. A LoRA checkpoint is refused: its adapters are merged into the pretrained
VLM in float32 first, which the ordinary loader does.

## Fine-tuning a checkpoint

`finetune_from` names a checkpoint of another run: a directory, or a checkpoint on the Hugging Face Hub
(`finetune_from: Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean`). The new run starts from that policy's
VLM instead of the pretrained one, and from its flow when that fits the new model.
`configs/train/qwen_starflow_lora_real.yaml` uses it to train LoRA adapters on the xArm7 demonstrations
over the VLM of the policy trained on RoboTwin:

```yaml
use_lora: true
finetune_from: runs/qwen_starflow_clean_20261111-224551/ckpt-142000   # null: pretrained VLM, fresh flow
```

* **Off** is `finetune_from: null`, a config without the key, or `--finetune_from ""` on the command
  line: the VLM is the pretrained one of `vlm_path` and the flow starts from scratch.
* **VLM.** The checkpoint's VLM takes the place of the pretrained one. With `use_lora: true` it is frozen
  and the adapters, which start at zero, are trained on it; with `use_lora: false` all of it is trained
  on. A LoRA checkpoint can be the source: its adapters are merged into its VLM first.
* **Flow** (shallow flow, `deep_in`, `<sos>`, `deep_head`). It is taken as a whole or not at all. When
  the checkpoint has all of it in the new model's shape, i.e. the same action dimension and flow sizes,
  it is copied and the run starts as the source policy. Otherwise it starts from scratch and only the
  VLM is taken: that is the case from RoboTwin (14-D actions) to the xArm7 (8-D), where the input and
  output layers have to be new. The training log says which. The cameras and the image size may differ
  (3 at 256 x 320 there, 2 at 256 x 256 here); no weight depends on them.
* It is a new run: step 0 and the whole schedule. `--resume_from` continues a run, a fine-tuning run
  included, and then reads everything from that run's checkpoint.
* **Checkpoints.** A LoRA checkpoint of a fine-tuned run holds the adapters and the flow, as always, and
  its `config.json` names the source. Loading it reads the VLM from the source checkpoint (not from
  `vlm_path`), so the source has to stay where it is; the fingerprint check refuses any other weights.
  The name is kept as written: a relative one is looked up from the working directory and then from
  the repository, so the checkpoint also loads from `deploy-xarm/`, and on another computer once the
  source is copied to the same place under the repository (17 GiB, once for all the checkpoints
  fine-tuned from it). A source named on the Hugging Face Hub needs no copy: every computer downloads it
  once. A full checkpoint (`use_lora: false`, or a merged model saved with
  `policy.model.save_checkpoint`) holds every weight and needs nothing else.

Why the flow is not copied in part. Between two action dimensions most flow tensors still fit: the
transformer layers of the shallow blocks, `<sos>`, the bias of `deep_in`, the norm of `deep_head`.
Copying them around the new input and output layers slows the start. Training loss of the xArm7 LoRA
config, 600 steps on one GPU at batch 16 with a 50-step warmup, one run each on the same batches:

| start | step 50 | 100 | 200 | 300 | mean of 300 - 575 |
|---|---|---|---|---|---|
| pretrained VLM, fresh flow (`finetune_from: null`) | -1.48 | -1.92 | -2.01 | -2.08 | -2.125 |
| RoboTwin VLM, fresh flow (`finetune_from`, as implemented) | -1.36 | -1.90 | -2.01 | -2.09 | -2.129 |
| RoboTwin VLM + `<sos>`, `deep_in` bias, `deep_head` norm | -1.02 | -1.89 | -1.99 | -2.04 | -2.091 |
| RoboTwin VLM + the shallow-flow tensors that fit | -0.15 | -1.29 | -1.81 | -1.95 | -2.068 |
| RoboTwin VLM + every flow tensor that fits | 0.55 | -0.43 | -1.36 | -1.83 | -1.968 |

The first two rows are equal within the noise of a batch. That is expected this early and says nothing
about the two VLMs: the likelihood of the first hundreds of steps is the flow learning how each action
follows from the previous ones (see [Training configuration](#training-configuration)). Whether the
RoboTwin VLM gives a better policy than the pretrained one shows in the sample error of a full run.

## A second policy: the VLM as the condition

`ContextStarFlowPolicy` (`starflow_policy/context_model.py`) is the policy of nfvla's `context_nf`, for a
single arm: the same exact-likelihood flow, built from the same layers, head, RoPE and couplings
(`flow.py`), but the VLM only encodes the observation and the deep block is a transformer trained from
scratch.

```
context = [ proprio_proj(state) ; vlm_proj(SmolVLM hidden states of [view 1 ; view 2 ; instruction]) ]

a  normalised action chunk [H=10, D=7]  (+ N(0, 0.05^2) noise in training)
│  5 flow blocks x 2 transformer layers, 1024 wide, alternating direction
u
│  deep block: one more block of the same kind, 14 layers
z
```

| | `QwenStarFlowPolicy` | `ContextStarFlowPolicy` |
|---|---|---|
| VLM | Qwen3-VL-4B, is the deep block | SmolVLM-500M, encodes the context |
| Deep block | the VLM | 14 layers trained from scratch, in reverse temporal order |
| Shallow blocks | 3 x 3 layers, unconditioned | 5 x 2 layers; read the context too (`shallow_context: true`) or not |
| First action token of the deep block | transformed, from `<sos>` | left unchanged, as in every block |
| Robot state | not used | one context token (8-D for LIBERO) |
| Actions | 50 x 14 absolute joint targets | 10 x 7 end-effector deltas + gripper |
| Normalisation | min-max, then z-score; binary grippers | z-score (`ZScoreNormalizer`) |

Each block is a `ContextFlowBlock`: its transformer runs over `[context ; action tokens]`, an action
token attends to the whole context and to the action tokens before it, and RoPE runs over the whole
sequence. Without a context it is the `ShallowFlowBlock` of the Qwen policy, with the same parameters.

```python
from starflow_policy.context_policy import ContextPolicy

# the LIBERO checkpoint, from the Hugging Face Hub (3.2 GB): nfvla's context_nf_context_all_20261003/ckpt-200000
# as nfvla wrote it, with its normalisation statistics next to it
policy = ContextPolicy.from_checkpoint("Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO")
actions = policy.predict(                                     # [10, 7], un-normalised
    {"agentview": agentview_rgb, "wrist": wrist_rgb},         # (H, W, 3) uint8 RGB; LIBERO frames rotated by 180 degrees
    "put the black bowl on the plate",
    state,                                                    # [8]: end-effector position, axis-angle, gripper joints
)
```

```bash
# once: a self-contained checkpoint (weights under this repository's names, statistics, tokenizer)
python scripts/convert_nfvla.py Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO runs/context_libero/ckpt-200000
```

nfvla wrote neither the statistics nor the tokenizer into its checkpoints. The Hub folder holds the statistics
as `norm_stats.json` (nfvla's `norm_stats/libero_norm.json`, also here as `norm_stats/libero.json`); the
tokenizer is SmolVLM's, read from the Hub. A directory written by nfvla loads the same way with the statistics
named: `ContextPolicy.from_checkpoint("<nfvla run>/ckpt-200000", norm_stats="norm_stats/libero.json")`, and
`--norm_stats norm_stats/libero.json` for the script.

**Loading an nfvla checkpoint is strict.** Every tensor of the file is placed in the model by a fixed
renaming, except `vlm.lm_head.weight` and `nf.var`, which no pass reads; anything else missing, extra or
of another shape is an error. Supported: `nf_model: context` with 1-D RoPE and `action_mode:
libero_joint`. `adaln`, `cross`, learned position tables, 3-D RoPE and the RoboTwin action modes of nfvla
are refused.

**What goes into the VLM is what nfvla trained with**, and is part of the model: frames resized to
384 x 384 (bicubic, PIL), scaled by 1/255 and normalised with the ImageNet mean and std (not SmolVLM's
own); no chat template; the instruction padded to 50 tokens, with the padding attended.

**Vision position ids do not depend on the installed transformers.** SmolVLM's vision tower has a
32 x 32 position table, and a 384 px frame has 24 x 24 patches, which transformers assigns to the table
by bucketing fractional coordinates. A coordinate exactly on a bucket boundary, every third row and
column here, goes to the lower bucket in transformers 4.57.0, which trained the nfvla checkpoints, and
to the upper one in 5.22.2: 287 of the 576 patches of a view get another position embedding, although
every weight has the same name and shape in both versions. The policy therefore computes the ids itself,
with the formula of 4.57.0 (`vision_position_ids`).

The policy runs on transformers 4.57 as well as on 5.x, and the weights are kept in float32 under
either (4.57 builds SmolVLM's vision and text models in bfloat16, the dtype in SmolVLM's config, even
when float32 is asked for; the loaders undo that). Run in nfvla's own environment (transformers 4.57.0,
torch 2.4.1), the flow is
bit-identical to nfvla's code given the same VLM features.

Measured on `context_nf_context_all_20261003/ckpt-200000` (811 M parameters in the file, 764 M in the
model; 2.9 GiB of the GPU, 0.06 s per chunk at batch 1 in float32 on an RTX 4080 SUPER), against nfvla's
own code at `e97376d` run in its own environment (transformers 4.57.0, torch 2.4.1) on the same frames,
tokens, state and latent, float32, cuDNN's TF32 convolutions off on both sides:

| | difference |
|---|---|
| VLM hidden states | 2.3e-6 relative |
| the flow alone, on nfvla's VLM features: `z`, log-det, sample | 2.3e-5, 3e-8, 4e-7 |
| end to end: `z` of a random chunk (up to 27 in magnitude), sample, un-normalised actions | 3.1e-5, 3.0e-6, 1.1e-6 |
| for contrast, with transformers 5.22.2's own position ids: VLM hidden states, sample | 0.36 relative, 0.28 |

Normalised units; the training noise is 0.05. With PyTorch's default, TF32 convolutions in cuDNN, the
patch embedding is computed in reduced precision and the two installations differ by 3.7e-4 (VLM hidden
states) and 4.6e-4 (sample); `torch.backends.cudnn.allow_tf32 = False` removes that.

**Score-based denoising** is part of this policy: `ContextStarFlowPolicy.denoise` applies one Tweedie step
with the model's own likelihood, `a = y + sigma^2 * grad_y log p(y | context)`, `sigma = noise_std`, and
`predict(..., denoise=True)` uses it. On the checkpoint above it equals nfvla's step, run by nfvla's code on
the same sample, to 9e-7.

**LIBERO benchmark**: `benchmark/libero/` (nfvla's client and launcher, the policy server on this policy;
[benchmark/libero/README.md](benchmark/libero/README.md)). A full run from there, in nfvla's environment and
executing the whole chunk of 10 actions per query, gave 97.9 % over the four suites (1958 / 2000; nfvla's own
server with 5 actions per query: 97.1 %). The defaults of `predict` (bicubic, float32, no
denoising) are the training-time inputs, not the configuration nfvla evaluated; the benchmark server's
defaults are that configuration: PIL's bilinear kernel on frames the client has already padded and resized
to 224, bf16 autocast, denoising on. bf16 moves a sampled chunk by 0.01 to 0.03 normalised units, and under
bf16 this policy's output layer runs in float32, where nfvla's ran in bf16, so the two agree there only to
that order.

Not here yet: training this policy (LIBERO dataset code, a config for `train.py`).

## Training configuration

| | value | source |
|---|---|---|
| Effective batch | 66 = 2 GPUs x 3 x 11 accumulation steps | openvla-oft: 8 GPUs x 8 = 64 |
| Steps / schedule | 150k; constant LR, x0.1 after 100k; 1k-step warmup from 10% | openvla-oft |
| LR | 1e-4 for the modules trained from scratch, 2e-5 for the VLM (`vlm_lr_coef: 0.2`) | nfvla; openvla-oft's 5e-4 is a LoRA rate |
| LoRA (`qwen_starflow_lora_real.yaml`) | rank 32, alpha 16, every linear layer of the VLM; adapters at 1e-4 (`vlm_lr_coef: 1.0`); 2 GPUs x 16 x 2 = 64 | openvla-oft, which trains LoRA at 5e-4 |
| Optimizer | AdamW, betas (0.9, 0.95), no weight decay, grad-norm clip 1.0 | nfvla |
| Precision | bf16 autocast, float32 weights and couplings | both |
| Image augmentation | 90% random crop + colour jitter | openvla-oft |
| Guard | an update whose loss is non-finite or above 1e4 is dropped | nfvla |

Logged every `log_interval` steps: the two loss terms (`latent` = `0.5 z^2`, `logdet`), gradient norm,
learning rates, seconds per step and peak GPU memory. Every `sample_interval` steps the model samples
chunks for four training frames and logs their joint error (rad) and gripper agreement against the
demonstration. Watch that number: the likelihood is dominated by how predictable each action is from
the previous ones and saturates early, while the sample error tracks how well the first action tokens
are read off the images.

## Memory and speed

Full fine-tuning of 4.55 B float32 parameters with AdamW is memory-bound. Measured per GPU:

| | GiB |
|---|---|
| weights + gradients + Adam moments | 17 + 17 + 34 |
| bf16 copies of the weights kept by autocast during a step | 7.4 |
| activations, per sample (≈340 tokens) | 3.4 |

With DDP or gradient accumulation the gradients persist between backward passes, so the peak is about
`75.4 + 3.4 x batch` GiB. A single process without accumulation frees them and peaks at about
`59 + 3.4 x batch` GiB.

Measured on 2x H100 NVL (93 GiB usable), 50 optimizer steps each:

| per-GPU batch x accumulation | checkpointing | s / optimizer step | peak allocated | nvidia-smi |
|---|---|---|---|---|
| 3 x 11 (default) | none | 2.8 | 86.1 GiB | 87.8 GiB |
| 4 x 8 | none | 2.5 | 89.5 GiB | 91.3 GiB |
| 4 x 8 | vision | 3.2 - 3.4 | 86.0 GiB | 87.9 GiB |
| 5 x 4 | none | out of memory | | |

The default therefore processes about 24 samples per second: 150k steps take roughly 4.8 days on this
machine. Step time is close to proportional to `gradient_accumulation_steps` (about 0.25 s per
accumulated batch of 3), so lowering it trades effective batch for time; on larger cards raise
`batch_size` and lower the accumulation. A checkpoint is 18 GB (`keep_last_ckpts`, `keep_every`), plus
36 GB for the optimizer state with `save_optimizer`.

**LoRA** (`use_lora: true`, rank 32). The frozen weights need no gradients or Adam moments. What stays is the
float32 weights (17.4 GiB resident), the bf16 copies autocast keeps of them during a step, and the
gradients and moments of the 194 M trained parameters: about `27.7 + 1.66 x batch` GiB per GPU on the
xArm7 config (2 cameras at 256 x 256) and `27.4 + 3.11 x batch` GiB on the RoboTwin configs
(3 cameras at 256 x 320), with or without DDP. Measured on the same machine:

| data | GPUs x per-GPU batch x accumulation | checkpointing | s / optimizer step | peak allocated |
|---|---|---|---|---|
| xArm7 | 2 x 16 x 2 (`qwen_starflow_lora_real.yaml`) | none | 0.99 | 54.0 GiB |
| xArm7, full fine-tuning for comparison | 2 x 4 x 8 | none | 1.9 | 84.8 GiB |
| RoboTwin | 2 x 16 x 2 | none | 1.6 | 76.7 GiB |
| xArm7 | 1 x 16 x 1 | none | 0.44 | 54.3 GiB |
| xArm7 | 1 x 16 x 1 | vision | 0.66 | 46.1 GiB |
| xArm7 | 1 x 16 x 1 | all | 0.96 | 23.0 GiB |
| xArm7 | 1 x 32 x 1 | none | 0.89 | 80.9 GiB |
| RoboTwin | 1 x 24 x 1 | none | out of memory | |

The xArm7 LoRA config processes about 65 samples per second, against 34 for full fine-tuning: 150k
steps take roughly 41 hours. A LoRA checkpoint is 0.72 GiB, plus 1.45 GiB for the optimizer state with
`save_optimizer`. Sampling with the adapters in place, as the training-time metrics do, takes 1.4 s per
chunk instead of 0.9 s; `StarFlowPolicy.from_checkpoint` merges them, which changes a sampled chunk by
about 1e-5 normalised units.

**Inference runs in float32** (`StarFlowPolicy(precision="fp32")`, the default). Sampling inverts 50
autoregressive steps and three shallow blocks, so rounding errors feed forward: in float32 the sampler
inverts the likelihood pass to 3e-4 and is bit-reproducible, while bf16 moved the sampled actions of a
60-step checkpoint by 0.017 normalised units on average and 0.57 (0.35 rad) at worst. The likelihood
pass used for training is barely affected (z changes by 0.004 on average). One chunk takes about
0.9 s at batch 1 in float32 (1.3 s under bf16, where the casts dominate). `precision="bf16"` remains
available; `scripts/sample_check.py --precision bf16` shows what it costs for a given checkpoint.

## Layout

```
train.py                      training entry point (YAML config + flag overrides, accelerate)
configs/train/                QwenStarFlow full fine-tuning and LoRA configurations
scripts/prepare_robotwin.py   episode index + normalisation statistics
scripts/train.sh              multi-GPU launcher
scripts/sample_check.py       offline checkpoint check
scripts/download_checkpoint.py   a checkpoint of the Hugging Face Hub -> the Hub cache; prints its directory
starflow_policy/
  flow.py                     couplings, causal attention + RoPE + KV cache, ShallowFlowBlock
  model.py                    QwenStarFlowPolicy: shallow flow + VLM deep block, likelihood and sampling,
                              LoRA injection / merging, checkpoints
  processor.py                prompt layout / tokenisation, image patchification for Qwen3-VL
  normalize.py                ActionNormalizer
  policy.py                   StarFlowPolicy (inference), action error metrics
  lowmem.py                   load_low_memory: a full checkpoint tensor by tensor, the VLM in bf16 or float32
  hub.py                      resolve_checkpoint: a checkpoint directory, or <user>/<repo>/<folder> on the
                              Hugging Face Hub, for every loader
  context_model.py            ContextStarFlowPolicy: SmolVLM as the condition, flow from scratch; score-based
                              denoising; nfvla checkpoints
  context_processor.py        its inputs: tokenisation to a fixed length, PIL resize
  context_policy.py           ContextPolicy (inference)
scripts/convert_nfvla.py      an nfvla context_nf checkpoint -> a checkpoint directory of this repository
  data/robotwin.py            dataset, collator, dataloader
  data/image_codec.py         RoboTwin JPEG buffers -> RGB (both stored byte formats)
deploy-xarm/                  xArm7 client, policy server (sampling + score-based denoising), cameras,
                              tracker, viewer; see its README
benchmark/robotwin/           RoboTwin 2.0 benchmark of the Qwen policy: server with score-based denoising,
                              eval client, seeds of the published episodes, checks
benchmark/libero/             LIBERO benchmark of the context policy: server, nfvla's client, launcher
```
