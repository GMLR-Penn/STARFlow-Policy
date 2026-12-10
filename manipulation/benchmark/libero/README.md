# LIBERO Benchmark

Closed-loop evaluation of a ContextStarFlow checkpoint on the four LIBERO suites: `libero_spatial`, `libero_object`,
`libero_goal` and `libero_10`, 10 tasks each.

All commands run from `manipulation/`. Everything a run writes goes to `experiments/<run>/benchmark/<ckpt>/libero/`.

## Installation

1. **LIBERO**, with its conda environment, following its
   [own README](https://github.com/Lifelong-Robot-Learning/LIBERO). The published results were produced with
   robosuite 1.4.0 and MuJoCo 2.3.7. The evaluation client needs a few more packages in that environment:
   `pip install openpi-client json_numpy imageio imageio-ffmpeg requests tqdm`.
2. **Policy environment**: one that runs this repository, such as the repository environment or the one created by
   `benchmark/robotwin/setup_env.sh`, with `websockets` and `msgpack`. Pass its python as `SERVER_PY`.
3. **A checkpoint.** current release `Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO`

## Evaluation

```bash
export SERVER_PY=<python of the policy env>           # default: python
bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO         # 2 suites at a time, 50 trials per task
bash benchmark/libero/run_all.sh <ckpt> 2 50                                            # the same, spelled out: PARALLEL, NUM_TRIALS
OUT_PREFIX=smoke/ SUITES=libero_spatial bash benchmark/libero/run_all.sh <ckpt> 1 1     # smoke test: 10 episodes
CLIENT_ARGS="--replan_steps 10" OUT=<dir> bash benchmark/libero/run_all.sh <ckpt>       # execute the whole chunk of 10
SERVER_ARGS="--no-score-denoise" OUT_PREFIX=nodenoise/ bash benchmark/libero/run_all.sh <ckpt>   # without denoising
python benchmark/libero/check_policy.py --checkpoint <ckpt>                             # offline, no simulator
```

`run_all.sh` starts the policy server, runs the suites against it and writes the summary.

### Options

Set as environment variables:

| Variable | Default | |
|---|---|---|
| `SERVER_PY` | `python` | python of the policy environment |
| `LIBERO_PY` | `~/miniconda3/envs/libero/bin/python` | python of the simulator environment |
| `GPU`, `PORT` | `0`, `8102` | GPU index and port of the policy server |
| `SUITES` | all four | suites to run |
| `SEED` | `7` | seed of the client |
| `OUT`, `OUT_PREFIX` | | output directory; a sub-directory of it for a side run, e.g. `smoke/` |
| `SERVER_ARGS` | | flags of the policy server, see [Inference options](#inference-options) |
| `CLIENT_ARGS` | | flags of the client, e.g. `--replan_steps 10`, `--no_video` |
| `NORM_STATS` | | normalisation statistics, for a checkpoint directory that holds none: `norm_stats/libero.json` |

### Inference options

| Flag | Default | |
|---|---|---|
| `--no-score-denoise` | off | turn off the score-based denoising step after sampling |
| `--denoise-strength` | `1` | strength of that step |
| `--precision` | `bf16` | `fp32` for float32 |
| `--interpolation` | `bilinear` | resize kernel of the camera frames; `bicubic` is the one used in training |
| `--temperature` | `1` | standard deviation of the latent |

### Outputs

```
experiments/<run>/benchmark/<ckpt>/libero/
    logs/                 server and summary logs
    results/<suite>.txt   client log per suite: per-episode [OK]/[FAIL] lines, per-task and total success rates
    videos/<suite>/       agent-view mp4 per episode
    summary.md / .json    per-task table, raw counts
```

### Protocol

| | |
|---|---|
| Suites | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` (10 tasks each) |
| Rollouts per task | 50, one per initial state (the official LIBERO protocol) |
| Episode cap | 800 steps, 900 for `libero_10` |
| Control | 7-D end-effector deltas in chunks of 10; the client executes the first 5 and queries again, or all 10 with `--replan_steps 10` |
| Simulator | LIBERO, robosuite 1.4.0, MuJoCo 2.3.7, off-screen rendering at 256 × 256 |
| Policy | one server on one GPU; `PARALLEL` suites run against it at the same time |

With suites in parallel, the order of the requests, and so a single rollout, is not reproducible.

