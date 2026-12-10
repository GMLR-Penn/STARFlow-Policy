<p align="center">
  <img src="assets/starflow-policy-banner.png" alt="STARFlow Policy: Learning Robot Actions with Normalizing Flows" width="100%">
</p>

<!-- TODO: replace the arXiv and project page placeholder URLs -->
<p align="center">
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv paper"></a>
  <a href="https://huggingface.co/Rayykia/STARFlow-Policy"><img src="https://img.shields.io/badge/Hugging_Face-Weights-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="Weights on Hugging Face"></a>
  <a href="https://starflow-policy.github.io/"><img src="https://img.shields.io/badge/Project-Page-7C6CF0?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="License: MIT"></a>
</p>

<!-- <h3 align="center">Normalizing Flows are Capable World Models</h3>

<p align="center">
  <strong>Invertible representations. Stochastic futures. Planning in latent space.</strong>
</p> -->

<p align="center">
  <strong>Ruichen Deng</strong><sup>1</sup>, 
  <strong>Mutian Tong</strong><sup>1</sup>, 
  <strong>Qinyu Zhao</strong><sup>2</sup>, 
  <strong>Wanxi Dong</strong><sup>1</sup>, 
  <strong>Yong-Hyun Park</strong><sup>1</sup>, 
  <strong>Liang Zheng</strong><sup>2</sup>, 
  <strong>Lingjie Liu</strong><sup>1</sup>, 
  <strong>Jiatao Gu</strong><sup>1</sup><br>
  <sup>1</sup>University of Pennsylvania &nbsp; <sup>2</sup>Australian National University<br>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> | 
  <a href="#installation">Installation</a> | 
  <a href="#model-checkpoints">Checkpoints</a> | 
  <a href="#evaluation">Evaluation</a> | 
  <a href="#training">Training</a> | 
  <a href="#real-world-deployment">Deployment</a>
</p>
<p align="center">
  <img src="assets/starflow-policy-teaser-1440.gif" alt="STARFlow Policy rollouts on the xArm 7 and in simulation" width="100%">
</p>



## Overview

**STARFlow Policy** is a generative policy that uses autoregressive normalizing flows to learn conditional
distributions over continuous robot action sequences. It evaluates the exact likelihood of an action chunk in one
forward pass, then uses that density to learn from demonstrations, sample and refine actions, and fine-tune from
rewards. At inference, the policy can first roll out a textual plan and then sample an action chunk conditioned on
the plan.

<p align="center">
  <img src="assets/architecture.png" alt="The two STARFlow Policy designs: an encoder-conditioned flow, and a flow whose deep block is the VLM" width="100%">
</p>

This repository holds the code for both settings of the paper:

| Directory | Policies | Robots and benchmarks |
|---|---|---|
| [`manipulation/`](manipulation/README.md) | **QwenStarFlow**, where the VLM (Qwen3-VL-4B) is the deep flow block, and **ContextStarFlow**, a flow conditioned on a VLM encoder (SmolVLM-500M) | RoboTwin 2.0, LIBERO, a real xArm7 |
| [`g1/`](g1/README.md) | Whole-body policies for the Unitree G1 humanoid: 3-point tracking and text-to-motion | Simulation, on [SuperMimic](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) |

The two directories are independent, and each has its own README with the full instructions. See the paper for the
method and the results.

## Updates

* [2026/12] Initial release.

## Quick Start

Clone the repository with its submodule and create the environment:

```bash
git clone --recursive https://github.com/GMLR-Penn/STARFlow-Policy.git
cd STARFlow-Policy
uv sync
source .venv/bin/activate
```

Then sample an action chunk from the released RoboTwin checkpoint. It is downloaded from the Hugging Face Hub on
first use (18 GB), and this configuration fits a 16 GB GPU:

```python
# run from manipulation/
from starflow_policy.policy import StarFlowPolicy

policy = StarFlowPolicy.from_checkpoint(
    "Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean", precision="bf16", low_memory=True
)
actions = policy.predict(                                              # [50, 14] absolute joint targets
    {"head_camera": head_rgb, "left_camera": left_rgb, "right_camera": right_rgb},   # (H, W, 3) uint8 RGB
    "stack the green block on the red block",
)
```

## Installation

The repository uses one [uv](https://docs.astral.sh/uv/) environment for both directories. `uv sync` at the
repository root builds `.venv` from `uv.lock` and fetches Python 3.12 if the machine has none.

```bash
uv sync
source .venv/bin/activate
```

* **Submodule.** The environment and `g1/` need SuperMimic, a git submodule under `thirdparty/`. In a clone made
  without `--recursive`, run `git submodule update --init --recursive` first.
* **Only `manipulation/`?** It needs neither the submodule nor uv. Install a PyTorch build for your driver into any
  environment with Python ≥ 3.10, then run `pip install -r manipulation/requirements.txt`.
* **Simulators and real-world robot.** RoboTwin 2.0, LIBERO and the xArm7 client each run in an environment of their own, next
  to the policy. Their setup is in the [RoboTwin](manipulation/benchmark/robotwin/README.md#installation),
  [LIBERO](manipulation/benchmark/libero/README.md#installation) and
  [xArm7](manipulation/deploy-xarm/README.md#installation) READMEs. The G1 data and tracker setup is in the
  [G1 README](g1/README.md#installation).

## Model Checkpoints

The trained manipulation checkpoints are on the Hugging Face Hub, in
[`Rayykia/STARFlow-Policy`](https://huggingface.co/Rayykia/STARFlow-Policy):

| Name | Policy | Trained on | Size |
|---|---|---|---|
| `Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean` | QwenStarFlow | RoboTwin 2.0 `demo_clean` | 18.2 GB |
| `Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO` | ContextStarFlow | LIBERO | 3.2 GB |

Every loader and script in `manipulation/` takes one of these names wherever it takes a checkpoint directory, and
downloads the checkpoint on first use. To download ahead of time:

```bash
python manipulation/scripts/download_checkpoint.py Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean
```

More in [Model Checkpoints](manipulation/README.md#model-checkpoints) of the manipulation README. The G1 policies
are trained with the commands in the [G1 README](g1/README.md#training); no G1 checkpoint is released.

## Evaluation

Both manipulation benchmarks run the policy and the simulator as two processes. Install the simulator first, then
run from `manipulation/`:

```bash
# RoboTwin 2.0: QwenStarFlow on 50 bimanual tasks, clean and randomized
bash benchmark/robotwin/setup_env.sh                 # once per machine
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean

# LIBERO: ContextStarFlow on the four suites
SERVER_PY=<python of the policy env> bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO
```

| Benchmark | Policy | Instructions |
|---|---|---|
| RoboTwin 2.0 | QwenStarFlow | [`manipulation/benchmark/robotwin/`](manipulation/benchmark/robotwin/README.md) |
| LIBERO | ContextStarFlow | [`manipulation/benchmark/libero/`](manipulation/benchmark/libero/README.md) |
| Unitree G1, closed loop in simulation | 3-point tracking, text-to-motion | [`g1/`](g1/README.md#evaluation) |

## Training

QwenStarFlow trains on RoboTwin 2.0 demonstrations, in full or with LoRA adapters on the VLM. From `manipulation/`:

```bash
python scripts/prepare_robotwin.py --data_root <RoboTwin>/data     # episode index and action statistics
bash scripts/train.sh configs/train/qwen_starflow.yaml             # all visible GPUs
bash scripts/train.sh configs/train/qwen_starflow_lora_real.yaml   # LoRA fine-tuning on real-world demonstrations
```

The configurations, fine-tuning from a released checkpoint and the memory each setup needs are in
[Training](manipulation/README.md#training) of the manipulation README. The G1 policies have their own data pipeline and trainers: see the
[G1 README](g1/README.md#training).

## Repository Structure

```
STARFlow-Policy/
├── manipulation/               QwenStarFlow and ContextStarFlow
│   ├── starflow_policy/        models, inference wrappers, data loading
│   ├── configs/train/          training configurations
│   ├── scripts/                data preparation, training launcher, checkpoint tools
│   ├── benchmark/              RoboTwin 2.0 and LIBERO closed-loop evaluation
│   └── deploy-xarm/            xArm7 client and policy server
├── g1/                         policies for the Unitree G1
│   ├── starflow_g1/            models and data
│   └── scripts/                data generation, captioning, training, evaluation
├── thirdparty/                 SuperMimic (git submodule)
├── assets/                     figures of this README
└── pyproject.toml, uv.lock     the shared environment
```

## Real-world Deployment

`manipulation/deploy-xarm/` runs a QwenStarFlow checkpoint on a UFACTORY xArm7 with a ZED 2i and a wrist GoPro. The
policy server holds the model on a GPU; the client owns the cameras and the arm, and the two talk over a websocket.

```bash
python policy_server.py --checkpoint <checkpoint>                         # GPU side
python client.py --instruction "put the blue cube on the cabinet"         # robot side
```
Before
moving the arm, go through the bring-up steps in the [deployment README](manipulation/deploy-xarm/README.md), which
check the cameras and the arm path one at a time.

## Acknowledgements

This work builds on the following projects, and we thank their authors:

* [TARFlow](https://github.com/apple/ml-tarflow) and [STARFlow](https://github.com/apple/ml-starflow), the
  autoregressive normalizing flows this policy is based on.
* [SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real), the simulator, tracker and
  motion data behind the G1 policies.
* [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) and
  [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), the manipulation benchmarks.
* [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and
  [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct), the pretrained vision-language models.

## License

This code is released under the [MIT License](LICENSE). Third-party components keep
their own terms: SuperMimic under `thirdparty/` has its own license, and the pretrained vision-language models are
subject to the licenses on their model cards.

<!-- Citation is hidden for now. To restore: replace the arXiv placeholder, remove the two comment markers,
     and add the Citation link back to the navigation row under the authors.

## Citation

```bibtex
@article{deng2026starflowpolicy,
  title   = {STARFlow Policy: Learning Robot Actions with Normalizing Flows},
  author  = {Deng, Ruichen and Tong, Mutian and Zhao, Qinyu and Dong, Wanxi and Park, Yong-Hyun and
             Zheng, Liang and Liu, Lingjie and Gu, Jiatao},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
-->
