# Benchmarks

Closed-loop evaluation of the two policies of this directory, each in the simulator its checkpoints were
trained for. Each benchmark runs the policy in its own process (the policy env) behind a websocket and the
simulator in its own conda env; everything a run writes goes to `experiments/<run>/benchmark/<ckpt>/`, which
is not tracked.

| | policy | simulator | actions per query | score-based denoising |
|---|---|---|---|---|
| [`robotwin/`](robotwin/README.md) | `QwenStarFlowPolicy` (the VLM is the deep block) | RoboTwin 2.0, 50 bimanual tasks, clean and randomized | 50 x 14 joint targets, all executed | `robotwin/starflow_infer.py` |
| [`libero/`](libero/README.md) | `ContextStarFlowPolicy` (the VLM is the condition) | LIBERO, 4 suites of 10 single-arm tasks | 10 x 7 end-effector deltas, 5 or all 10 executed | `ContextStarFlowPolicy.denoise` |

```bash
bash benchmark/robotwin/setup_env.sh                          # once per machine: policy env + check of the setup
bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step>         # -> experiments/<run>/benchmark/<ckpt>/

SERVER_PY=<python of the policy env> bash benchmark/libero/run_all.sh runs/<run>/ckpt-<step>   # -> .../<ckpt>/libero/

# the released checkpoints, by their names on the Hugging Face Hub (downloaded on first use; <run> = STARFlow-Policy)
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean
SERVER_PY=<python of the policy env> bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO
```

`robotwin/` is starflow-policy's `benchmark/` (branch `main`, `33af5b4`), moved here; `libero/` is nfvla's
benchmark of `context_nf_context_all_20261003/ckpt-200000` (`e97376d`) with its policy server rewritten on
this repository's context policy. The published numbers in the two READMEs were produced by the original
code bases; what was run from here is stated in each. For LIBERO that includes a full run: 97.9 % over the
four suites (1958 / 2000), executing the whole chunk, against the published 97.1 % with 5 actions per query.
