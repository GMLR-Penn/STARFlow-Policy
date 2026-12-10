# LIBERO benchmark

Closed-loop evaluation of a context-policy checkpoint (`ContextStarFlowPolicy`: SmolVLM as the condition, flow
trained from scratch) on the four LIBERO suites (`libero_spatial`, `libero_object`, `libero_goal`,
`libero_10`), with score-based (Tweedie) denoising at inference time.

This is nfvla's benchmark of `runs/context_nf_context_all_20261003/ckpt-200000`
(`experiments/context_all_20261003/benchmark` at `e97376d`). The client, the launcher and the summary are
nfvla's; the policy server runs this repository's port of the policy instead of nfvla's `models/`.

## Published numbers

`context_nf_context_all_20261003/ckpt-200000`, 50 rollouts per task, 2026-10-05, **produced by nfvla's own
server** (nfvla code, conda env `simvla`):

| suite | success | rate | 95% CI (Wilson) |
|---|---|---|---|
| libero_spatial | 489/500 | 97.8% | [96.1, 98.8] |
| libero_object | 496/500 | 99.2% | [98.0, 99.7] |
| libero_goal | 488/500 | 97.6% | [95.9, 98.6] |
| libero_10 | 470/500 | 94.0% | [91.6, 95.8] |
| **mean** | 1943/2000 | **97.1%** | |

Wall time 2 h 11 min on one RTX 4080 SUPER with two suites concurrent.

## Run from this directory

The same checkpoint, 50 rollouts per task, 2026-12-09, with **this server**: the port, in nfvla's environment
(transformers 4.57.0, torch 2.4.1), default recipe (bilinear resize, bf16, denoising on). One thing differs
from the published run: **all 10 actions of a chunk were executed** per query
(`CLIENT_ARGS="--replan_steps 10"`), where the published run executed 5.

| suite | success | rate | 95% CI (Wilson) | published, 5 per query |
|---|---|---|---|---|
| libero_spatial | 492/500 | 98.4% | [96.9, 99.2] | 97.8% |
| libero_object | 495/500 | 99.0% | [97.7, 99.6] | 99.2% |
| libero_goal | 491/500 | 98.2% | [96.6, 99.1] | 97.6% |
| libero_10 | 480/500 | 96.0% | [93.9, 97.4] | 94.0% |
| **mean** | 1958/2000 | **97.9%** | [97.2, 98.4] | 97.1% |

No client or server error in the 2000 episodes. Wall time 1 h 20 min on one RTX 4080 SUPER with two suites
concurrent (31,000 inferences at 79 ms). The weakest tasks are those of the published run: libero_10 "put
both moka pots on the stove" 39/50 (published 41/50) and "pick up the book and place it in the back
compartment of the caddy" 45/50 (46/50); every other task is at 47/50 or better.

No suite differs significantly from the published run (Fisher's exact test: p >= 0.19 per suite, 0.15 for the
2000 episodes together). The two runs differ in two things at once, the server and the number of actions
executed per query, so this says that the port with full-chunk execution does as well as nfvla's server
with 5; it does not separate the two effects. A run with 5 actions per query was started first and stopped
after 150 episodes of `libero_spatial` and `libero_object`, 149 of them successful.

Other checks made from here, on the same checkpoint:

* the offline check (`check_policy.py`): the Tweedie step moves the sampled chunk by 0.027 per element and
  lowers the NLL per element from -1.72 to -1.98 (nfvla's check of its server, another latent: 0.022, -1.78
  to -1.98); 78 ms per inference, 4.4 GiB of the GPU at the peak;
* in float32 the port equals nfvla's code stage by stage, the Tweedie step included (the denoised chunk to
  9e-7 normalised units; `manipulation/README.md`). Run in nfvla's environment, the flow is bit-identical
  to nfvla's given the same VLM features.

## Setup

1. **LIBERO** with its conda env (its own README; here `~/Projects/LIBERO`, env `libero`: robosuite 1.4.0,
   MuJoCo 2.3.7). The client needs a few more packages in that env:
   `pip install openpi-client json_numpy imageio imageio-ffmpeg requests tqdm`.
2. **Policy env**: an env that runs this repository (torch, transformers, pillow) plus `websockets` and
   `msgpack`. `benchmark/robotwin/setup_env.sh` creates one (transformers >= 5, which the Qwen policy needs).
   The context policy also runs on transformers 4.57, the version its nfvla checkpoints were trained with:
   nfvla's own env works as the policy env (`SERVER_PY=~/miniconda3/envs/simvla/bin/python`).
3. **A checkpoint**: a directory of this repository (`scripts/convert_nfvla.py`), or one written by nfvla
   together with its normalisation statistics (`NORM_STATS=norm_stats/libero.json`, which is nfvla's
   `norm_stats/libero_norm.json`). The checkpoint of the numbers above is on the Hugging Face Hub as nfvla
   wrote it, with those statistics next to it: `Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO`. That name
   goes where a directory goes, is downloaded on first use (3.2 GB) and needs no `NORM_STATS`.

## Running

```bash
export SERVER_PY=<python of the policy env>           # default: python; LIBERO_PY defaults to ~/miniconda3/envs/libero/bin/python
bash benchmark/libero/run_all.sh runs/<run>/ckpt-<step>                # 2 suites concurrently, 50 trials per task
bash benchmark/libero/run_all.sh runs/<run>/ckpt-<step> 2 50           # the same, spelled out: PARALLEL, NUM_TRIALS
bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO                 # the released checkpoint, from the Hub
NORM_STATS=norm_stats/libero.json bash benchmark/libero/run_all.sh <nfvla run>/ckpt-200000      # the same checkpoint as nfvla wrote it
OUT_PREFIX=smoke/ SUITES=libero_spatial bash benchmark/libero/run_all.sh <ckpt> 1 1     # smoke test: 10 episodes
SERVER_ARGS="--no-score-denoise" OUT_PREFIX=nodenoise/ bash benchmark/libero/run_all.sh <ckpt>   # ablation
CLIENT_ARGS="--replan_steps 10" OUT=<dir> bash benchmark/libero/run_all.sh <ckpt>       # execute the whole chunk of 10
python benchmark/libero/check_policy.py --checkpoint <ckpt> [--norm-stats <json>]       # offline, no simulator
```

Output of `run_all.sh` for `runs/<run>/<ckpt>` (`OUT` overrides the directory):

```
experiments/<run>/benchmark/<ckpt>/libero/
    logs/                 server_<tag>.log, summary_<tag>.log, server.pid
    results/<suite>.txt   client log per suite: per-episode [OK]/[FAIL] lines, per-task and total success rates
    videos/<suite>/       agent-view mp4 per episode
    summary.md / .json    per-task table, raw counts
```

Monitor with `tail -f <out>/results/*.txt`; a re-run skips the suites whose log already has a
`Total success rate` line. Throughput on one RTX 4080 SUPER in nfvla's run: 47 - 48 min per suite for
spatial / object / goal and 83 min for `libero_10`, two suites concurrent.

## Inference recipe

`serve_policy.py`, on `starflow_policy.context_policy.ContextPolicy`:

1. Observation (from `libero_client.py`): agent-view and wrist RGB rotated by 180 degrees and
   resized-with-pad to 224 x 224 by the client, then resized to 384 x 384 by the server with PIL's bilinear
   kernel; ImageNet normalisation. The state is the 8-D `[eef_pos(3), axis_angle(3), gripper_qpos(2)]`,
   z-scored with the `state` statistics; the instruction is tokenised to 50 ids.
2. The flow is inverted for `z ~ N(0, I)`: a normalised 10 x 7 chunk.
3. **Score-based denoising**: one Tweedie step `a = y + strength * sigma^2 * grad_y log p(y | context)` in
   normalised action space, `sigma = noise_std = 0.05` read from the checkpoint's config, `strength = 1`.
4. Un-normalisation with the `actions` statistics; the client executes the first 5 of the 10 delta actions
   (`--replan_steps 5`), then queries again.

Flags: `--no-score-denoise`, `--denoise-strength`, `--noise-std`, `--temperature`, `--precision fp32`,
`--interpolation bicubic` (the kernel of training).

**Against nfvla's server.** The recipe is the same; two things in the numerics are not. nfvla built SmolVLM
in bfloat16 when it loaded a checkpoint, so its VLM ran on weights rounded to bf16, and its flow's output
layers ran in bf16 under autocast. Here the weights stay float32, bf16 autocast casts the matmul weights at
every call, and the output layers run in float32. Under `--precision bf16` (the default, as evaluated) a
chunk therefore differs from the one nfvla's server gives for the same latent by 0.02 normalised units,
before and after the Tweedie step. That is the size of what bf16 costs either implementation against its own
float32 (0.013 here, 0.034 for nfvla's server); the training noise is 0.05. In float32 the two agree to 1e-6.

## Protocol

| item | value |
|---|---|
| suites | libero_spatial, libero_object, libero_goal, libero_10 (10 tasks each) |
| rollouts per task | **50** (official LIBERO protocol, one per init state) |
| init states | task init state `ep % 50`, client seed 7 |
| episode cap | 800 steps (900 for libero_10) + 10 settle steps, as in `libero_client.py` (openvla uses 220/280/300/520) |
| control | 7-dim delta end-effector actions, chunk 10; the client executes the first 5 and queries again (published run), or all 10 with `--replan_steps 10` (the run from this directory) |
| simulator | LIBERO / robosuite 1.4.0 / MuJoCo 2.3.7, EGL off-screen rendering at 256 x 256, conda env `libero` |
| policy | one server process on one GPU, `PARALLEL` suites evaluated concurrently (inference serialized) |
| latents | request `n` of a server uses `torch.Generator().manual_seed(seed * 1_000_003 + n)`; with suites in parallel the order of requests, and so a rollout, is not reproducible |

## Files

| file | purpose |
|---|---|
| `serve_policy.py` | websocket policy server (policy env); prints `READY` when listening and a `ready:` line with the resolved settings |
| `check_policy.py` | offline check of the server's inference on a checkpoint (policy env) |
| `run_all.sh` | server -> 4 suites (`PARALLEL` at a time) -> summary; resumable |
| `libero_client.py` | eval client (libero env): nfvla's `evaluation/libero/libero_client.py`, unchanged |
| `summarize.py` | builds `summary.md` / `summary.json` from `results/<suite>.txt` (libero env for task names); nfvla's, unchanged |
