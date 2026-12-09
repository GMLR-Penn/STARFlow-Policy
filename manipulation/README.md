# QwenTarFlow on starVLA

The VLM (Qwen3-VL-4B) is the deep block of an autoregressive flow over the action chunk; three shallow blocks and the
affine heads sit outside it. Everything else (data pipeline, trainer, policy server, benchmark clients) is starVLA's.

```
install.sh                     clone starVLA at the pinned commit, add the files below, apply the patch
starVLA/                       files added to the starVLA tree
  starVLA/model/framework/VLM4A/QwenTarFlow.py              the framework: prompt, training loss, sampling, score denoising
  starVLA/model/modules/action_model/TarFlow_ActionHeader.py  shallow blocks, affine heads, standardisation
  examples/TarFlow/configs/    gr1.yaml  robotwin_clean.yaml  robotwin_full.yaml  robodojo.yaml
  examples/TarFlow/norm/       per-dim statistics for GR1, clean RoboTwin, RoboDojo and the earlier 50-step RoboTwin recipe
  examples/TarFlow/tools/      action_norm.py (how norm/ was computed), check_layerwise_score.py
  examples/TarFlow/robodojo_labels/   prep.py -> name.py -> label.py: the per-frame reasoning labels
patches/starVLA.patch          RoboDojo training/serving and benchmark launcher changes (below)
patches/XPolicyLab.patch       RoboDojo eval client: carries the policy's memory between queries
patches/RoboTwin.patch         RoboTwin 2.0 eval client: checkpoint argument and configurable episode count
```

The installer applies the starVLA patch. The two simulator-specific patches are applied to their respective checkouts during evaluation.

## Install

```bash
bash install.sh                 # from manipulation/, create starVLA-work at commit 13d8ad4 with QwenTarFlow
cd starVLA-work
```

Python environment, base VLM (`playground/Pretrained_models/Qwen3-VL-4B-Instruct`), datasets and benchmark simulators:
as in the starVLA README and the README of each benchmark under `examples/simBenchmarks/` (transformers 4.57).

## Train

From the starVLA root, on N GPUs:

```bash
accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 8 \
  starVLA/training/train_starvla.py --config_yaml examples/TarFlow/configs/gr1.yaml
```

| config | data | chunk × dims | proprio state | global batch | steps | lr VLM / head |
|---|---|---|---|---|---|---|
| `gr1.yaml` | RoboCasa GR1 tabletop, 24 tasks × 1000 demos (`fourier_gr1_unified_1000`) | 16 × 29 | no | 128 | 100k | 1e-5 / 1e-4 |
| `robotwin_clean.yaml` | RoboTwin 2.0, 50 tasks × 50 clean demos (`robotwin`) | 16 × 14 | no | 64 | 100k | 1e-5 / 1e-4 |
| `robotwin_full.yaml` | RoboTwin 2.0, 50 tasks × (50 clean + 500 randomized) (`robotwin_all`) | 16 × 14 | no | 192 | 150k | 1e-5 / 1e-4 |
| `robodojo.yaml` | RoboDojo, 35 tasks × 100 demos (`robodojo`) + reasoning labels | 50 × 14 | as text | 128 | 150k | 1e-5 / 1e-4 |

All four configs use three shallow blocks with three layers of width 1024, standardised-action noise of 0.05,
instruction dropout of 0.05, and AdamW with betas (0.9, 0.95), 5k warm-up steps and cosine decay. The table assumes
eight GPUs. The RoboDojo recipe adds thought supervision and memory, uses min-max scaling for all 14 coordinates,
and trains for 150k steps. The upstream RoboDojo QwenOFT recipe uses q99 scaling and trains for 100k steps.

**Shallow scan order.** The four YAMLs explicitly use `framework.action_model.shallow_order: FRF` to reproduce
the original runs. For a fresh run, set it to `RFR` (the default when omitted) and choose a new `run_id`.
The letters specify forward or reverse time scans starting at the block next to the VLM. Likelihood training
traverses the same blocks from the action side. The server restores the original order for old checkpoint configs.

**Action statistics.** The flow standardises the loader's output per coordinate. RoboTwin uses min-max scaling for
joints and binary grippers. The additional means and standard deviations are stored in the checkpoint as buffers.
GR1, clean RoboTwin and RoboDojo ship their statistics. Before training the clean + randomized RoboTwin recipe, generate
its **16-step** statistics from both dataset splits at the installed starVLA root:

```bash
python examples/TarFlow/tools/action_norm.py episodes examples/TarFlow/norm/robotwin_full_h16.json \
  --chunk 16 --gripper binary --expect-datasets 100 \
  playground/Datasets/RoboTwin/Clean/* playground/Datasets/RoboTwin/Randomized/*
```

This computation uses the action columns only, including the loader's last-frame padding, with equal sampling
weight for each task/split dataset and for each trajectory within it. Keep the generated JSON with the run.
The supplied `robotwin_full.json` records 50-step statistics from the earlier clean + randomized preset.
That preset used `robotwin_all_50`. The new `robotwin_all` recipe selects offsets 0–15 in both splits and uses a
separate run directory. A historical checkpoint should be served with its original run config and statistics.
The original checkpoint and training log for the reported clean + randomized scores were unavailable for verification.

## Evaluate

For a standalone policy server, run the following at the installed starVLA root with a checkpoint under its original run directory (containing `config.yaml` and `dataset_statistics.json`):

```bash
python deployment/model_server/server_policy.py --ckpt_path results/Checkpoints/RUN/checkpoints/steps_100000_pytorch_model.pt --port 10093 --use_bf16
```

Options of the sampler, as `--config_override framework.action_model.KEY=VALUE` on the server:
`cfg_scale=1.5` (classifier-free guidance), `score_mode=layerwise` (block-by-block score, no guidance),
`decode_fp32=true` (whole decode in float32; start the server without `--use_bf16`), `tweedie=false`.

### RoboCasa GR1

The GR1 batch launcher starts its own policy servers and calls the official `simulation_env.py` client.
From the installed starVLA root, run the same checkpoint twice. Set the interpreters to the two environments
prepared according to the GR1 benchmark README. The final argument sets guidance on each policy server.
Each run writes task logs and videos in a separate `cfg_1.0` or `cfg_1.5` directory.

```bash
export STARVLA_PYTHON="$(conda run -n starVLA python -c 'import sys; print(sys.executable)')"
export ROBOCASA_PYTHON="$(conda run -n robocasa python -c 'import sys; print(sys.executable)')"
export GR1_NUM_GPUS=1  # use 8 for the upstream parallel schedule
CKPT="$PWD/results/Checkpoints/gr1_tarflow/checkpoints/steps_100000_pytorch_model.pt"
LAUNCHER=examples/simBenchmarks/Robocasa_tabletop/eval_files/batch_eval_args.sh
bash "$LAUNCHER" "$CKPT" 1 720 12 --args.no_send_state 1.0
bash "$LAUNCHER" "$CKPT" 1 720 12 --args.no_send_state 1.5
```

Each condition runs 24 tasks × 50 episodes using the ego RGB view and instruction with one environment per client.
The model predicts 16 commands, the client executes 12 per query, and the episode limit is 720 steps.
The paper reports 651/1,200 successes without CFG and 686/1,200 at CFG 1.5.

### RoboTwin 2.0

Use the benchmark's `stable_2.0` evaluator at commit `13c3c47ff4312dd62484bcd51be034af55c062d1` and its
simulator setup. Apply the included patch to that checkout once, in place of the checkpoint-argument patch in the
starVLA benchmark README. It also makes the benchmark's evaluation episode count configurable.

```bash
# ROBOTWIN_PATH points to the stable_2.0 checkout. RELEASE_ROOT points to this release.
git -C "$ROBOTWIN_PATH" apply "$RELEASE_ROOT/manipulation/patches/RoboTwin.patch"
```

From the installed starVLA root, set `CKPT` to an absolute checkpoint path and run both splits. Set
`ROBOTWIN_STARVLA_ENV` and `ROBOTWIN_ENV` to your policy and simulator conda environment names if needed.

```bash
export ROBOTWIN_PATH
export ROBOTWIN_TEST_EPISODES=10
CKPT="$PWD/results/Checkpoints/robotwin_clean_tarflow/checkpoints/steps_100000_pytorch_model.pt"
LAUNCHER=examples/simBenchmarks/Robotwin/eval_files/start_eval.sh
bash "$LAUNCHER" -m demo_clean      -n tarflow_easy -c "$CKPT" all
bash "$LAUNCHER" -m demo_randomized -n tarflow_hard -c "$CKPT" all
```

Repeat with the clean + randomized run to evaluate that policy. Each condition covers 50 tasks × 10 episodes.
The client sends head, left-wrist and right-wrist RGB images with the instruction. It reads the action horizon from
the server and executes all 16 absolute joint/gripper commands before requesting the next chunk.

### RoboDojo

Apply `patches/XPolicyLab.patch` to the benchmark's XPolicyLab checkout (commit `7e0fd28`).
Run the standalone policy server with `--config_override framework.action_model.decode_fp32=true` and omit
`--use_bf16`. For the benchmark adapter (`setup_policy_server.py --config_path policy/starVLA/deploy.yml --overrides ...`),
set `include_state=true unnorm_key=auto require_runtime_contract=false execute_horizon=16 "image_size=[224,224]" starvla_root=<installed starVLA>`.
The client sends the raw joint state and receives actions in simulator order. The server handles reordering and
normalisation using the `robodojo` data config.

## Reasoning (RoboDojo)

With `framework.action_model.reasoning: true` the prompt carries `Memory: <text>.` and the model writes
`<think>State: ... Done: ... Plan: ...</think>` before the action placeholders (cross-entropy on the thought tokens,
added to the flow NLL). The `Done:` line is the policy's memory: at test time the client keeps the one the model wrote
and sends it with the next query (16 steps later); in training the memory of a frame is the label's `Done:` line 16
frames earlier (`reasoning_stride`).

The labels come from the demonstrations alone, one per frame (`examples/TarFlow/robodojo_labels/`):

```bash
D=playground/Datasets/RoboDojo/RoboDojo_lerobot_v21_video; L=playground/Datasets/RoboDojo/labels
python examples/TarFlow/robodojo_labels/prep.py  $D $L            # gripper events + the camera frames to look at (CPU)
python examples/TarFlow/robodojo_labels/name.py  $L               # object names only, Qwen3.8-27B through vLLM (1 GPU)
python examples/TarFlow/robodojo_labels/label.py $D $L RoboDojo/Assets/Robots/x5/X5A.urdf playground/Datasets/RoboDojo/reasoning_labels.pkl
```

The label builder uses joint states, forward kinematics and gripper events to describe motion and infer training targets. For the cover-blocks task it reconstructs the initial colour layout from the later uncover order. These training labels use the complete demonstration. At evaluation the policy generates its thought from the current observation, instruction and carried memory.

## What `patches/starVLA.patch` changes

| file | change |
|---|---|
| `examples/simBenchmarks/Robocasa_tabletop/eval_files/batch_eval_args.sh` | forwards the requested CFG scale to each server, separates output by scale, and propagates client failures |
| `examples/simBenchmarks/Robotwin/eval_files/{run_policy_server,eval}.sh` | resolves the installed starVLA root for the server and simulator client |
| `starVLA/training/train_starvla.py` | includes thought cross-entropy, logs `text_loss` and restores the existing run's shallow order before training |
| `starVLA/model/framework/share_tools.py` | restores the original shallow order for older QwenTarFlow checkpoints |
| `starVLA/dataloader/gr00t_lerobot/datasets.py` | `reasoning_labels`: adds `thought` and `memory` to every sample |
| `starVLA/dataloader/gr00t_lerobot/data_config.py`, `mixtures.py` | data config and mixture `robodojo` (all 14 dims min-max normalised) |
| `starVLA/dataloader/gr00t_lerobot/video.py` | one decoder thread per video (AV1 videos, many loader workers) |
| `deployment/model_server/policy_wrapper.py`, `policy_norm_processor.py` | float32 serving (`decode_fp32`); raw env-order state in, env-order actions out for data configs with `env_vector_order`; returns the generated thoughts |
