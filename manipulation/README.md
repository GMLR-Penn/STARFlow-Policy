# STARFlow Policy: Manipulation

The two vision-language-action policies of STARFlow Policy for robot arms, with training, closed-loop benchmarks and
real-robot deployment. Both sample a chunk of future actions from camera frames and a language instruction.

| | QwenStarFlow | ContextStarFlow |
|---|---|---|
| Design | the VLM is the deep flow block | the VLM encodes the observation; the flow is conditioned on it |
| VLM | Qwen3-VL-4B | SmolVLM-500M |
| Inputs | camera frames, instruction | camera frames, instruction, robot state |
| Action chunk | 50 steps of absolute joint targets (14-D bimanual, 8-D xArm7) | 10 steps of 7-D end-effector deltas |
| Evaluated on | RoboTwin 2.0, a real xArm7 | LIBERO |
| In this release | training, inference, benchmark, deployment | inference and benchmark |

This directory is self-contained. For the method and the results, see the paper; for the project as a whole, the
[top-level README](../README.md).

## Quick Start

All commands in this README run from `manipulation/`, in the repository environment:

```bash
source ../.venv/bin/activate
```

**QwenStarFlow**, from the released RoboTwin checkpoint (18 GB, downloaded on first use):

```python
from starflow_policy.policy import StarFlowPolicy

# precision="bf16" with low_memory=True fits a 16 GB GPU; the defaults load float32 weights (17 GiB)
policy = StarFlowPolicy.from_checkpoint(
    "Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean", precision="bf16", low_memory=True
)
actions = policy.predict(                                              # [50, 14] absolute joint targets
    {"head_camera": head_rgb, "left_camera": left_rgb, "right_camera": right_rgb},   # (H, W, 3) uint8 RGB
    "stack the green block on the red block",
)
```

**ContextStarFlow**, from the released LIBERO checkpoint (3.2 GB):

```python
from starflow_policy.context_policy import ContextPolicy

policy = ContextPolicy.from_checkpoint("Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO")
actions = policy.predict(                                     # [10, 7] end-effector deltas and gripper
    {"agentview": agentview_rgb, "wrist": wrist_rgb},         # (H, W, 3) uint8 RGB; LIBERO frames rotated by 180 degrees
    "put the black bowl on the plate",
    state,                                                    # [8]: end-effector position, axis-angle, gripper joints
)
```

## Installation

Either of:

* **The repository environment.** `uv sync` at the repository root, as in the
  [top-level README](../README.md#installation). It covers training, both policy servers and the G1 code.
* **This directory alone.** Any environment with Python ≥ 3.10: install the PyTorch build for your driver, then
  `pip install -r requirements.txt`. The policy servers also need `websockets` and `msgpack`.

The simulators and the robot client run in environments of their own: see
[RoboTwin](benchmark/robotwin/README.md#installation), [LIBERO](benchmark/libero/README.md#installation) and
[xArm7](deploy-xarm/README.md#installation).

## Model Checkpoints

The released checkpoints are in the model repository
[`Rayykia/STARFlow-Policy`](https://huggingface.co/Rayykia/STARFlow-Policy), one folder each:

| Name | Policy | Trained on | Size |
|---|---|---|---|
| `Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean` | QwenStarFlow, full fine-tuning | RoboTwin 2.0 `demo_clean`, 142,000 steps | 18.2 GB |
| `Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO` | ContextStarFlow | LIBERO, 200,000 steps | 3.2 GB |
* A **full** checkpoint holds every weight (about 18 GB) and needs nothing else.
* The LIBERO checkpoint is stored as the code base that trained it wrote it.
  `python scripts/convert_nfvla.py Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO runs/context_libero/ckpt-200000`
  writes it as a self-contained directory of this repository; both forms load the same way.

**Small GPUs.** `low_memory=True` (`--low_memory` in the scripts) loads a full QwenStarFlow checkpoint without
holding two copies in host memory, and with `precision="bf16"` it takes about 8 GiB of the GPU instead of 17 GiB.
(default Float32)

## Evaluation

**Offline check.** Without a simulator, `sample_check.py` compares sampled chunks with demonstrations and reports
the sampling time. It needs the RoboTwin episode index from [Training](#training):

```bash
python scripts/sample_check.py runs/<run>/ckpt-<step> --num_frames 64
python scripts/sample_check.py Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean --low_memory --precision bf16
```

**Closed-loop benchmarks:** 

```bash
# RoboTwin 2.0, QwenStarFlow
bash benchmark/robotwin/setup_env.sh                          # once per machine
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean

# LIBERO, ContextStarFlow
SERVER_PY=<python of the policy env> bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO
```

Setup and options are in [`benchmark/robotwin/`](benchmark/robotwin/README.md) and
[`benchmark/libero/`](benchmark/libero/README.md).

## Training

### Data

Each dataset is indexed once, which also computes the action normalisation statistics:

```bash
python scripts/prepare_robotwin.py --data_root <RoboTwin>/data      # -> data/metas/robotwin.json, norm_stats/robotwin.json
python scripts/prepare_xarm7.py --data_root <xArm7 dataset>         # -> data/metas/xarm7_cube.json, norm_stats/xarm7_cube.json
```

`--splits`, `--tasks`, `--meta_out` and `--stats_out` select a subset and name its files, for example
`--splits demo_clean --meta_out data/metas/robotwin_clean.json --stats_out norm_stats/robotwin_clean.json` for the
`demo_clean` configuration. The layout the xArm7 script expects is described at the top of
`scripts/prepare_xarm7.py`.

### Launching a run

```bash
bash scripts/train.sh configs/train/qwen_starflow.yaml                                       # all visible GPUs
bash scripts/train.sh configs/train/qwen_starflow.yaml --batch_size 6                        # any flag overrides the config
bash scripts/train.sh configs/train/qwen_starflow.yaml --resume_from runs/<run>/ckpt-20000   # continue a run
```

| Configuration | Data | Trains |
|---|---|---|
| `qwen_starflow.yaml` | RoboTwin 2.0, `demo_clean` and `demo_randomized` | the whole model |
| `qwen_starflow_clean.yaml` | RoboTwin 2.0, `demo_clean` | the whole model |
| `qwen_starflow_real.yaml` | xArm7 demonstrations | the whole model |
| `qwen_starflow_lora_real.yaml` | xArm7 demonstrations | LoRA adapters on the VLM and the flow, from the checkpoint in `finetune_from` |


### Fine-tuning from a checkpoint

`finetune_from` starts a new run from another policy instead of the pretrained VLM. It takes a checkpoint
directory or a Hub name:

```bash
bash scripts/train.sh configs/train/qwen_starflow_lora_real.yaml \
    --finetune_from Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean \
    --metas_path data/metas/xarm7_cube.json --norm_stats_path norm_stats/xarm7_cube.json
```

* `--finetune_from ""` starts from the pretrained VLM instead.
* `use_lora: true` freezes the VLM and trains low-rank adapters on it, together with the flow.

### Memory and speed

Measured on 2 × H100 NVL (93 GiB usable each), per GPU:

| Setup | Batch size × accumulation | Gradient checkpointing | Peak mem. | time per step |
|---|---|---|---|---|
| Full fine-tuning, RoboTwin, 2 GPUs | 4 × 8 | none | 89.5 GiB | 2.5 |
| LoRA, RoboTwin, 2 GPUs | 16 × 2 | none | 76.7 GiB | 1.6 |
| LoRA, xArm7, 2 GPUs | 16 × 2 | none | 54.0 GiB | 0.99 |
| LoRA, xArm7, 1 GPU | 32 × 1 | none | 80.9 GiB | 0.89 |
| LoRA, xArm7, 1 GPU | 16 × 1 | all | 23.0 GiB | 0.96 |

 A full checkpoint is 18 GB and a LoRA checkpoint 0.7 GiB; `save_optimizer` adds 36 GB and
  1.5 GiB.


## Real-world Deployment

[`deploy-xarm/`](deploy-xarm/README.md) runs a QwenStarFlow checkpoint on an xArm7: a policy server on the GPU, and
a client that owns the cameras and the arm. Fine-tune a checkpoint on your own demonstrations first
([Fine-tuning from a checkpoint](#fine-tuning-from-a-checkpoint)), then follow the bring-up steps there.
