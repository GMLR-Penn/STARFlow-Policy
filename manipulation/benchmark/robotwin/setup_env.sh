#!/bin/bash
# =============================================================================
# Sets up and checks what the RoboTwin benchmark needs on this machine.
#
#   bash benchmark/robotwin/setup_env.sh            create the policy env benchmark/robotwin/env when SERVER_PY points to nothing
#                                          (conda prefix env with python 3.11, else a venv; pip install -r
#                                          benchmark/robotwin/requirements.txt), then check everything
#   bash benchmark/robotwin/setup_env.sh --check    check only, nothing is installed
#   env: TORCH_INDEX_URL (e.g. https://download.pytorch.org/whl/cu124) for a torch build matching the driver;
#        ROBOTWIN, CLIENT_PY, SERVER_PY (common.sh, local.env)
#
# Not set up here: RoboTwin 2.0 itself (checkout, assets and its conda env, see its README) and the few
# packages the eval client needs in that env; the check prints the pip command when they are missing.
# The check starts no simulator and puts nothing on the GPU.
# =============================================================================
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
ROBOTWIN_REF="ea8b211"   # RoboTwin-Platform/RoboTwin commit the published numbers were produced with

if [ "${1:-}" != "--check" ] && [ ! -x "$SERVER_PY" ]; then
    ENV_DIR="$BENCH_DIR/env"
    echo "=== creating the policy env $ENV_DIR"
    if command -v conda > /dev/null 2>&1; then
        conda create -y -p "$ENV_DIR" python=3.11 pip || exit 1
    else
        python3 -m venv "$ENV_DIR" || exit 1
    fi
    "$ENV_DIR/bin/python" -m pip install --upgrade pip || exit 1
    if [ -n "${TORCH_INDEX_URL:-}" ]; then "$ENV_DIR/bin/python" -m pip install --index-url "$TORCH_INDEX_URL" torch || exit 1; fi
    "$ENV_DIR/bin/python" -m pip install -r "$BENCH_DIR/requirements.txt" || exit 1
    export SERVER_PY="$ENV_DIR/bin/python"
fi

FAILED=0
ok() { echo "  ok    $*"; }
bad() { echo "  FAIL  $*"; FAILED=1; }
note() { echo "  note  $*"; }

echo "=== paths"
echo "  repository  $REPO"
echo "  ROBOTWIN    ${ROBOTWIN:-(not set)}"
echo "  CLIENT_PY   ${CLIENT_PY:-(not set)}"
echo "  SERVER_PY   ${SERVER_PY:-(not set)}"
[ -f "$BENCH_DIR/local.env" ] && echo "  (benchmark/robotwin/local.env is read)"

echo "=== policy env (SERVER_PY)"
if [ -x "$SERVER_PY" ]; then
    if out="$(cd "$REPO" && "$SERVER_PY" - <<'EOF' 2>&1
import sys
import torch, transformers, accelerate, safetensors, cv2, msgpack, websockets, numpy
assert int(transformers.__version__.split(".")[0]) >= 5, f"transformers {transformers.__version__} < 5.0 (no Qwen3-VL)"
sys.path.insert(0, "benchmark/robotwin")
import starflow_infer  # imports starflow_policy from the repository
print(f"python {sys.version.split()[0]}, torch {torch.__version__} (cuda available: {torch.cuda.is_available()}), "
      f"transformers {transformers.__version__}, accelerate {accelerate.__version__}, safetensors {safetensors.__version__}, "
      f"cv2 {cv2.__version__}, websockets {websockets.__version__}, numpy {numpy.__version__}")
assert torch.cuda.is_available(), "torch does not see a GPU"
EOF
    )"; then ok "$out"; else bad "$(echo "$out" | tail -3)"; echo "        -> $SERVER_PY -m pip install -r benchmark/robotwin/requirements.txt"; fi
    for extra in h5py pytest; do
        "$SERVER_PY" -c "import $extra" 2> /dev/null || note "$extra is not installed in the policy env: only the smoke checks that use it are affected"
    done
else
    bad "no python at SERVER_PY: run bash benchmark/robotwin/setup_env.sh, or point SERVER_PY to an env that can import torch and transformers >= 5"
fi

echo "=== simulator env (CLIENT_PY)"
if [ -x "$CLIENT_PY" ]; then
    if out="$("$CLIENT_PY" - <<'EOF' 2>&1
import sys
import sapien, mplib, numpy, yaml, msgpack, imageio, imageio_ffmpeg
from websockets.sync.client import connect
print(f"python {sys.version.split()[0]}, sapien {sapien.__version__}, numpy {numpy.__version__}, imageio {imageio.__version__}")
EOF
    )"; then ok "$out"; else bad "$(echo "$out" | tail -2)"; echo "        -> $CLIENT_PY -m pip install msgpack websockets imageio imageio-ffmpeg pyyaml   (sapien, mplib: RoboTwin's own install)"; fi
else
    bad "no python at CLIENT_PY: the python of the conda env RoboTwin 2.0 was installed into"
fi

echo "=== RoboTwin 2.0 (ROBOTWIN)"
if [ -n "$ROBOTWIN" ] && [ -d "$ROBOTWIN" ]; then
    missing=""
    for f in scripts/eval_policy_xpolicylab.py envs/robot/planner.py env_cfg/eval/all_tasks.yml env_cfg/task_config/demo_clean.yml \
             env_cfg/task_config/demo_randomized.yml env_cfg/task_config/_eval_step_limit.yml; do
        [ -e "$ROBOTWIN/$f" ] || missing="$missing $f"
    done
    if [ -z "$missing" ]; then ok "checkout with the XPolicyLab eval loop and both task configs"; else bad "missing in $ROBOTWIN:$missing"; fi
    head="$(git -C "$ROBOTWIN" rev-parse --short=7 HEAD 2> /dev/null || echo unknown)"
    if [ "$head" = "$ROBOTWIN_REF" ]; then ok "commit $head, the one of the published numbers"
    else note "commit $head; the published numbers were produced with $ROBOTWIN_REF (other versions may give other scenes or instructions for a seed)"; fi
    if ls "$ROBOTWIN"/data/demo_clean/*/aloha_agilex/data/episode_*.hdf5 > /dev/null 2>&1; then ok "demonstrations under data/demo_clean (smoke/teacher_forced.py, smoke/replay_demo.py)"
    else note "no demonstrations under data/demo_clean: smoke/teacher_forced.py and smoke/replay_demo.py cannot run (the benchmark does not need them)"; fi
else
    bad "no RoboTwin 2.0 checkout at ROBOTWIN"
fi

echo "=== episodes (benchmark/robotwin/seeds)"
if [ -x "$CLIENT_PY" ] && [ -f "$ROBOTWIN/env_cfg/eval/all_tasks.yml" ]; then
    for cfg in demo_clean demo_randomized; do
        if out="$("$CLIENT_PY" - "$ROBOTWIN/env_cfg/eval/all_tasks.yml" "$BENCH_DIR/seeds/$cfg" <<'EOF' 2>&1
import glob, json, os, sys, yaml
tasks = yaml.safe_load(open(sys.argv[1]))["tasks"]
fewest, short = None, []
for task in tasks:
    recs = {}
    for path in sorted(glob.glob(os.path.join(sys.argv[2], f"{task}_*.jsonl"))):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                recs[r["seed"]] = r
    seed, n = 100000, 0
    while seed in recs:
        n += bool(recs[seed]["ok"])
        seed += 1
    fewest = n if fewest is None else min(fewest, n)
    if n < 10:
        short.append(task)
print(f"{len(tasks)} tasks, at least {fewest} expert-checked episodes per task without a scan")
sys.exit(1 if short else 0)
EOF
        )"; then ok "$cfg: $out"; else bad "$cfg: $out (fewer than 10 for some tasks: they will be scanned)"; fi
    done
else
    note "not checked (needs CLIENT_PY and ROBOTWIN)"
fi

echo "=== tools and GPU"
for tool in flock ss nvidia-smi; do
    command -v "$tool" > /dev/null 2>&1 || bad "$tool is not on the PATH"
done
if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader | sed 's/^/  gpu   /'
    echo "  (policy 8.7 GB in bf16 + about 3 GB per simulator; a seed scan takes about 4.8 GB)"
fi

if [ $FAILED -eq 0 ]; then echo "=== ready: bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step>"; else echo "=== not ready: see FAIL above"; fi
exit $FAILED
