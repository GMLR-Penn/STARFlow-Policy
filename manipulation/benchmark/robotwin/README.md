# RoboTwin 2.0 Benchmark

Closed-loop evaluation of a QwenStarFlow checkpoint on the 50 RoboTwin 2.0 tasks, in the two settings of the
leaderboard.

| Setting | Task config | What changes at test time |
|---|---|---|
| clean → clean ("easy") | `demo_clean` | nothing: no domain randomization, seen instructions |
| clean → randomized ("hard") | `demo_randomized` | cluttered table, unseen background textures, random light and table height, unseen instructions |

All commands run from `manipulation/`. Everything a run writes goes to `experiments/<run>/benchmark/<ckpt>/`, which
is not tracked.

## Installation

1. [`RoboTwin-Platform/RoboTwin`](https://github.com/RoboTwin-Platform/RoboTwin). The
   evaluation client needs a few more packages in that environment:
   `pip install msgpack websockets imageio imageio-ffmpeg pyyaml`.
2. **Paths.** The defaults are a `RoboTwin` checkout next to the STARFlow-Policy checkout, the conda environment
   `RoboTwin`, and `benchmark/robotwin/env` for the policy. Anything else goes into `benchmark/robotwin/local.env`
   (`cp benchmark/robotwin/local.env.example benchmark/robotwin/local.env`).
3. **Policy environment and check.**
   ```bash
   bash benchmark/robotwin/setup_env.sh            # creates benchmark/robotwin/env, then checks everything
   bash benchmark/robotwin/setup_env.sh --check    # check only
   ```
   An environment that already runs this repository works too: set `SERVER_PY` to its python, and add `msgpack`
   and `websockets` if it lacks them. `TORCH_INDEX_URL=...` picks a PyTorch build for the machine's driver.
4. **A checkpoint**: current release `Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean`

## Evaluation

```bash
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean      # both settings, 50 episodes per task
bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step>                                   # a checkpoint of your own run
setsid nohup bash benchmark/robotwin/run.sh <ckpt> > /dev/null 2>&1 &                   # detached; progress in run.log
STAGES=10 bash benchmark/robotwin/run.sh <ckpt>                                         # 10 episodes per task only
SETTINGS=demo_clean TASKS="adjust_bottle click_bell" bash benchmark/robotwin/run.sh <ckpt>
TASK_CONFIG=demo_randomized bash benchmark/robotwin/run_benchmark.sh <ckpt>             # one setting, no queue, no checks
python benchmark/robotwin/summarize.py experiments/<run>/benchmark/<ckpt>/demo_clean --num 10   # the first 10 per task, at any time
```

`run.sh` waits for a free GPU, checks the checkpoint, runs every setting and compares the result with the other
checkpoints of the run. Everything is resumable: a re-run skips what is done.

### Options

Set as environment variables, or in `local.env`:

| Variable | Default | |
|---|---|---|
| `STAGES` | `50` | episodes per task. The first 10 of a task are the episodes of the published results, so `summarize.py --num 10` on a 50-episode run is comparable with them. Several values, e.g. `10 50`, run one pass per value |
| `SETTINGS` | `demo_clean demo_randomized` | |
| `TASKS` | the 50 of `env_cfg/eval/all_tasks.yml` | |
| `GPU`, `PORT` | `0`, `8330` | GPU index and port of the policy server |
| `WORKERS` | `1` | simulators next to the policy, about 3 GB each; the policy answers one query at a time |
| `SCAN_PAR`, `SCAN_MAX` | `2`, `2000` | parallel expert-check scans (about 4.8 GB each) and seeds tried per task |
| `QUEUE`, `GPU_FREE_MIB` | `1`, `13000` | wait until no other benchmark runs on the machine and this much GPU memory is free; `QUEUE=0` to run next to another one, with its own `GPU` and `PORT` |
| `CHECKS` | `1` | pre-run checks of the checkpoint |
| `EXEC_STEPS` | `50` | actions executed per query |
| `EXTRA_SERVER_ARGS` | | flags of the policy server, see [Inference options](#inference-options) |
| `OUT_ROOT`, `COMPARE_WITH`, `SEEDS_FROM` | | output directory; further benchmark directories to compare with; seed records to start from |

### Inference options

The defaults of the policy server are the configuration of the published results. `EXTRA_SERVER_ARGS` changes
them (`python benchmark/robotwin/serve_starflow_robotwin.py --help`):

| Flag | Default | |
|---|---|---|
| `--denoise_strength` | `1` | strength of the score-based denoising step after sampling; `0` turns it off |
| `--vlm_precision` | `bf16` | `fp32` needs 18 GB of GPU memory |
| `--interpolation` | `linear` | resize kernel of the camera frames; `cubic` is the one used in training |

### Outputs

```
experiments/<run>/benchmark/<ckpt>/
    run.log                          what ran and when
    smoke/                           pre-run checks of the checkpoint
    demo_clean/, demo_randomized/    seeds/  results/<task>_w<k>.jsonl  videos/<task>/*.mp4  logs/run.log
                                     summary_first<NUM>.md / .json    per-task table, per-episode list
    comparison.md / .json            against the other ckpt-* directories next to it
```

## Checks

`smoke/` holds the checks of the benchmark itself. Before every benchmark, `run.sh` runs the server's `--selftest`,
and `teacher_forced.py` when the demonstrations are there.

| | Needs | What |
|---|---|---|
| `unit_checks.py` | CPU | the benchmark's sampler and image path against the repository's, on a tiny random model |
| `serve_starflow_robotwin.py --selftest` | GPU, checkpoint | loading, timing, peak memory, reproducibility |
| `teacher_forced.py` | GPU, checkpoint, demonstrations under `$ROBOTWIN/data/demo_clean` | likelihood and sample error on demonstrated chunks |
| `run_smoke.sh <ckpt> [task] [n]` | GPU, checkpoint, simulator | server and client on a few episodes |
| `replay_demo.py`, `planner_check.py`, `precision_check.py` | | action format, simulator configuration, bf16 against float32 |

