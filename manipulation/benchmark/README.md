# Benchmarks

Closed-loop evaluation of the two manipulation policies, each in the simulator its checkpoint was trained for.

| Benchmark | Policy | Simulator | Actions per query |
|---|---|---|---|
| [`robotwin/`](robotwin/README.md) | QwenStarFlow | RoboTwin 2.0: 50 bimanual tasks, clean and randomized | 50 × 14 joint targets, all executed |
| [`libero/`](libero/README.md) | ContextStarFlow | LIBERO: 4 suites of 10 single-arm tasks | 10 × 7 end-effector deltas, 5 or all 10 executed |

In both, the policy runs in its own process behind a websocket and the simulator in its own conda environment.
Everything a run writes goes to `experiments/<run>/benchmark/<ckpt>/`.

## Quick Start

From `manipulation/`, with the simulator installed (see each README):

```bash
# RoboTwin 2.0
bash benchmark/robotwin/setup_env.sh                          # once per machine: policy env and a check of the setup
bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean

# LIBERO
SERVER_PY=<python of the policy env> bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO
```
