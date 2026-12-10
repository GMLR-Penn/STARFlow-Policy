# RoboTwin 2.0 benchmark

Closed-loop evaluation of a starflow-policy checkpoint (`runs/<run>/ckpt-<step>`) on the 50 RoboTwin 2.0
tasks, in the two settings of the leaderboard. The checkpoints are trained on `demo_clean` only.

| setting | task config | what changes at test time |
|---|---|---|
| clean -> clean ("easy") | `demo_clean` | nothing: no domain randomization, seen instructions |
| clean -> randomized ("hard") | `demo_randomized` | cluttered table, unseen background textures, random light and table height, unseen instructions |

The code is tracked here; everything a run writes goes to `experiments/<run>/benchmark/<ckpt>/`, which is
not tracked.

This is starflow-policy's `benchmark/` (branch `main`, `33af5b4`), moved to `benchmark/robotwin/`: the paths
of the scripts follow the new place, and `starflow_infer.load_model` is `starflow_policy.lowmem.load_low_memory`
(the loader that was written here first). It evaluates `QwenStarFlowPolicy` checkpoints only; the LIBERO
benchmark of the context policy is in `../libero/`.

## Setup on a new machine

1. **RoboTwin 2.0** with its conda env and assets (its own README). The published numbers were produced
   with `RoboTwin-Platform/RoboTwin` at `ea8b211` (submodule `XPolicyLab` at `fa431ec`). The eval client
   needs a few more packages in that env:
   `pip install msgpack websockets imageio imageio-ffmpeg pyyaml`.
2. **Paths.** The defaults are a `RoboTwin` checkout next to the STARFlow-Policy checkout, the conda env `RoboTwin`, and
   `benchmark/robotwin/env` for the policy. Anything else goes into `benchmark/robotwin/local.env`
   (`cp benchmark/robotwin/local.env.example benchmark/robotwin/local.env`; not tracked).
3. **Policy env and check.**
   ```
   bash benchmark/robotwin/setup_env.sh            # creates benchmark/robotwin/env (python 3.11 + requirements.txt), then checks everything
   bash benchmark/robotwin/setup_env.sh --check    # check only
   ```
   An env that already trains this repository works as the policy env too: add `msgpack` and `websockets`
   and set `SERVER_PY` to its python. `TORCH_INDEX_URL=...` picks a torch build for the machine's driver.
4. **A checkpoint**: a directory with `model.safetensors`, `config.json`, `vlm_config.json`, `norm_stats.json`,
   `tokenizer/`, or the name of one on the Hugging Face Hub. The released checkpoint is
   `Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean` (step 142,000): the launchers download it into the Hub
   cache on first use (18 GB, `scripts/download_checkpoint.py`) and write to
   `experiments/STARFlow-Policy/benchmark/QwenStarFlow_RoboTwin_clean/`.

## Running

```
bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step>                                   # both settings, 50 episodes per task
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean      # the same, for the released checkpoint
setsid nohup bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step> > /dev/null 2>&1 &   # detached; progress in run.log
STAGES=10 bash benchmark/robotwin/run.sh <ckpt>                                         # 10 episodes per task only
SETTINGS=demo_clean TASKS="adjust_bottle click_bell" bash benchmark/robotwin/run.sh <ckpt>
TASK_CONFIG=demo_randomized bash benchmark/robotwin/run_benchmark.sh <ckpt>             # one setting, no queue, no checks
python benchmark/robotwin/summarize.py experiments/<run>/benchmark/<ckpt>/demo_clean --num 10   # the first 10 per task, at any time
```

`run.sh` waits for a free GPU, checks the checkpoint, then runs `run_benchmark.sh` for every setting and
compares the result with the other checkpoints of the run. Everything is resumable: a re-run skips the
seeds, episodes and checks that are done.

| variable | default | |
|---|---|---|
| `STAGES` | `50` | episodes per task (`NUM` of `run_benchmark.sh`). The first 10 of a task are the episodes of the published numbers, so `summarize.py --num 10` on a 50-episode run is comparable with them. Several values, e.g. `10 50`, run one pass per value |
| `SETTINGS` | `demo_clean demo_randomized` | |
| `TASKS` | the 50 of `env_cfg/eval/all_tasks.yml` | |
| `GPU`, `PORT` | `0`, `8330` | GPU index and port of the policy server |
| `WORKERS` | `1` | simulators next to the policy, about 3 GB each; the policy answers one query at a time |
| `SCAN_PAR`, `SCAN_MAX` | `2`, `2000` | parallel expert-check scans (about 4.8 GB each) and seeds tried per task |
| `QUEUE`, `GPU_FREE_MIB` | `1`, `13000` | wait until no other benchmark runs on the machine and this much GPU memory is free; `QUEUE=0` to run next to another one (own `GPU` and `PORT`) |
| `CHECKS` | `1` | pre-run checks of the checkpoint (`smoke/selftest.log`, `smoke/teacher_forced.log`) |
| `EXTRA_SERVER_ARGS` | | e.g. `--denoise_strength 0`, `--interpolation cubic`, `--vlm_precision fp32` (see `serve_starflow_robotwin.py --help`) |
| `EXEC_STEPS` | `50` | actions executed per query |
| `OUT_ROOT`, `COMPARE_WITH`, `SEEDS_FROM` | | output directory; further benchmark directories for `compare.py`; scan records to start from |

Output of `run.sh` for `runs/<run>/<ckpt>`:

```
experiments/<run>/benchmark/<ckpt>/
    run.log                          what ran and when
    smoke/                           pre-run checks of the checkpoint
    demo_clean/, demo_randomized/    seeds/  results/<task>_w<k>.jsonl  videos/<task>/*.mp4  logs/run.log
                                     summary_first<NUM>.md / .json    per-task table, per-episode list
    comparison.md / .json            against the other ckpt-* directories next to it (paired, exact McNemar)
```

Cost on the machine the benchmark was written on (one RTX 4080 SUPER, 16 GB): the policy takes 8.7 GB
(bf16) and one simulator about 3 GB, so one benchmark at a time with `WORKERS=1`; 0.9 s per query; 10
episodes per task took 5.1 h (`demo_clean`) and 7.9 h (`demo_randomized`), so expect about five times
that for the default 50, plus the expert-check scan for episodes 10 - 49. A larger GPU takes more
`WORKERS` and `SCAN_PAR`.

## Episodes

The official protocol evaluates the seeds 100000, 100001, ... that the scripted expert solves.
`benchmark/robotwin/seeds/<setting>/` holds the expert-check records (`scan_seeds.py`) behind every published
number: for each of the 50 tasks the seeds from 100000 up to the 10th expert-successful one, with the
instruction the official loop draws for it. A run copies them first, so on any machine the first 10
episodes per task are the same seeds and instructions and nothing is scanned.

For the other episodes of a task (10 - 49 with the default of 50) the scan continues after the last
recorded seed (in the run's own `seeds/`), under the task config of the setting. To make further episodes the common ones, copy
`<out>/seeds/<task>_1*.jsonl` of a finished run into `benchmark/robotwin/seeds/<setting>/` and commit them.
`SEEDS_FROM=""` scans from scratch.

The records pin seeds and instructions, not the simulator: the scene of a seed is rebuilt by the local
RoboTwin checkout, and rollouts on another GPU or driver have not been compared episode by episode with
the published ones.

## Protocol

The policy half of the official RoboTwin 2.0 eval loop
(`RoboTwin/scripts/eval_policy_xpolicylab.py::eval_remote_policy`, `action_type` joint), with the policy
in its own process behind a websocket.

* aloha-agilex, D435 head and wrist cameras at 320 x 240, `eval_mode`, `is_test=True`, the step limits of
  `_eval_step_limit.yml` (400 - 1700 `take_action` calls).
* The instruction of the task config's `eval_instruction` set (`seen` for `demo_clean`, `unseen` for
  `demo_randomized`), `test_num` 100.
* Each query: the raw frames of `head_camera`, `left_camera`, `right_camera` and the instruction go to the
  server, which returns `[50, 14]` absolute joint targets `[left arm 6, left gripper, right arm 6, right
  gripper]`. All 50 are executed, one `take_action(row, "qpos")` each, then the client observes and
  queries again. No proprioception. Success is `env.eval_success`; an episode ends at success or at the
  step limit.
* The latent of query `q` of an episode is `torch.Generator().manual_seed(seed * 1000 + q)`, so every
  episode is reproducible on its own, whatever ran before it and with any number of workers.
* The simulator is built without the curobo planners, which joint-space control never calls, and every
  episode runs in a fresh process. Both only save GPU memory (`smoke/planner_check.py`: bit-identical
  frames and joint states).

## Inference

`starflow_infer.py`, served by `serve_starflow_robotwin.py`:

1. Every frame takes the JPEG round trip of the stored demonstrations (`cv2.imencode(".jpg", rgb)`), the
   centre crop of 90 % of the area and the resize to 256 x 320.
2. `z ~ N(0, I)`; the flow is inverted: Qwen3-VL deep block with a KV cache, then the shallow blocks.
3. **Score-based denoising** (TARFlow, Zhai et al. 2024): the flow models actions + N(0, 0.05^2) noise, so
   the sample `y` is denoised with one Tweedie step, `a = y + sigma^2 * grad_y log p(y | images, instruction)`,
   `sigma = noise_std`, with the model's own likelihood. `--denoise_strength 0` turns it off.
4. Un-normalisation with the checkpoint's `norm_stats.json`; grippers are hard {0, 1}.

Where this differs from `starflow_policy.policy.StarFlowPolicy`:

* **Loading and precision.** The checkpoint is 18.2 GB in float32. It is loaded tensor by tensor; the
  weights of the VLM's Linear / Conv layers are stored in bf16 and the VLM runs under bf16 autocast, the
  flow and all couplings in float32. For the VLM that is the forward pass of training (bf16 autocast over
  float32 weights). `--vlm_precision fp32` needs 18 GB of GPU memory; the published numbers use bf16.
* **Resize kernel.** After the crop the 228 x 304 frame is enlarged to 256 x 320. Training
  (`starflow_policy.data.robotwin.prepare_images`) uses bicubic there; the benchmark uses bilinear, because
  it was written before that module was in the repository. On `ckpt-28000` the likelihood of the
  demonstrated chunks was the same for both kernels to 1e-4 nats per dimension (`smoke/teacher_forced.py`),
  and the default is kept so that new numbers stay comparable with the published ones.
  `EXTRA_SERVER_ARGS="--interpolation cubic"` is the training kernel (`smoke/unit_checks.py`, check 7:
  identical to the repository's function byte for byte).
* **Score-based denoising** is implemented here only.

## Checks (`smoke/`)

| | env | needs | what |
|---|---|---|---|
| `unit_checks.py` | policy | CPU | `starflow_infer.py` against the repository's sampler, likelihood and autograd score on a tiny random model; the loader; the image path |
| `serve_starflow_robotwin.py --selftest` | policy | GPU, checkpoint | load, timing, peak memory, same seed twice, effect of the score step (`run.sh` runs it first) |
| `teacher_forced.py` | policy | GPU, checkpoint, demonstrations under `$ROBOTWIN/data/demo_clean` | likelihood of demonstrated chunks under variants of the image path, sample error, round trip (`run.sh` runs it when the demonstrations are there) |
| `run_smoke.sh <ckpt> [task] [n]` | both | GPU, checkpoint | server + client on a few episodes, GPU memory per process |
| `replay_demo.py`, `planner_check.py`, `precision_check.py` | | | action format (demonstration replayed through the client), simulator without curobo, bf16 against float32 |

## Published numbers

`qwen_starflow_clean_20261111-224551`, 50 tasks x 10 episodes per setting, 50 actions per query, score-based
denoising, bf16, bilinear resize, RoboTwin `ea8b211`:

| checkpoint | `demo_clean` | `demo_randomized` |
|---|---|---|
| `ckpt-28000` | 64.0 % (320 / 500) | 23.8 % (119 / 500) |
| `ckpt-94000` | 78.6 % (393 / 500) | 38.6 % (193 / 500) |

These numbers were produced by starflow-policy's benchmark in its own repository. Run from this directory,
on `ckpt-142000`: `smoke/unit_checks.py`, the server's `--selftest`, a sample bit-identical to the original
code's (`QwenStarFlowPolicy.sample` and `StarFlowRunner.sample`, same frames, instruction and latent), and one
closed-loop episode through `smoke/run_smoke.sh` (`demo_clean`, `adjust_bottle`, seed 100001: success after
107 steps, 14.2 GB of the GPU at the peak with one simulator). No full benchmark has been run from here.

On that machine the results of `ckpt-28000` lie directly in `experiments/<run>/benchmark/<setting>/`:
`python benchmark/robotwin/compare.py experiments/<run>/benchmark/<ckpt> --against ckpt-28000=experiments/<run>/benchmark`.

## Files

| | |
|---|---|
| `run.sh` | one checkpoint, both settings: queue, checks, stages, comparison |
| `run_benchmark.sh` | one setting: seeds, scan, merge, policy server, one task after the other, summary |
| `setup_env.sh`, `requirements.txt` | policy env and the check of the machine |
| `common.sh`, `local.env.example` | paths of the machine (`ROBOTWIN`, `CLIENT_PY`, `SERVER_PY`) |
| `starflow_infer.py`, `serve_starflow_robotwin.py` | checkpoint loading, image path, sampler, score-based denoising; websocket + msgpack server (policy env) |
| `eval_robotwin.py` | eval client (simulator env): one simulator process per episode |
| `scan_seeds.py`, `merge_seeds.py`, `seeds/` | expert check of seeds; the first N expert-successful ones; the records of the published episodes |
| `summarize.py`, `compare.py` | per-setting summary; paired comparison between checkpoints |
| `smoke/` | checks |
