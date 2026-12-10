#!/bin/bash
# End-to-end check before a benchmark: policy server + eval client on a few episodes.
#   [TASK_CONFIG=demo_clean] bash benchmark/robotwin/smoke/run_smoke.sh <checkpoint> [task] [episodes]
#   <checkpoint>: a directory, or a checkpoint on the Hugging Face Hub (<user>/<repo>/<folder>, see common.sh)
#   defaults: TASK_CONFIG=demo_randomized, adjust_bottle, 2 episodes, PORT=8331, GPU=0
# Output in <repo>/experiments/<run>/benchmark/<ckpt>/smoke/<TASK_CONFIG>/ (SMOKE_OUT overrides); logs the GPU
# memory of every process once a second to logs/gpu_memory.log there.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
bench_require robotwin client server || exit 2
CKPT="$(bench_checkpoint "${1:-${CKPT:-}}")" || {
    echo "usage: bash benchmark/robotwin/smoke/run_smoke.sh <checkpoint dir | <user>/<repo>/<folder> on the Hugging Face Hub> [task] [episodes]"; exit 2; }
TASK_CONFIG=${TASK_CONFIG:-demo_randomized}
TASK=${2:-adjust_bottle}; NUM=${3:-2}; PORT=${PORT:-8331}; GPU=${GPU:-0}
SMOKE="${SMOKE_OUT:-$REPO/experiments/$(bench_run_name "$CKPT")/benchmark/$(basename "$CKPT")/smoke/$TASK_CONFIG}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
mkdir -p "$SMOKE/seeds" "$SMOKE/logs"
SMOKE="$(cd "$SMOKE" && pwd)"
cd "$BENCH_DIR"
if [ ! -e "$SMOKE/seeds/$TASK.json" ] || [ "$("$CLIENT_PY" -c "import json;print(len(json.load(open('$SMOKE/seeds/$TASK.json'))['episodes']))")" -lt "$NUM" ]; then
    for f in "$BENCH_DIR/seeds/$TASK_CONFIG/${TASK}"_1*.jsonl; do
        [ -e "$f" ] && cp --update=none "$f" "$SMOKE/seeds/"
    done
    CUDA_VISIBLE_DEVICES=$GPU "$CLIENT_PY" -u scan_seeds.py --task "$TASK" --task_config "$TASK_CONFIG" --start 100000 --count 400 --stop_after_ok "$NUM" \
        --out "$SMOKE/seeds/${TASK}_100000.jsonl" > "$SMOKE/logs/scan_$TASK.log" 2>&1
    "$CLIENT_PY" merge_seeds.py --task "$TASK" --num "$NUM" --seeds_dir "$SMOKE/seeds"
fi
CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$SERVER_PY" -u serve_starflow_robotwin.py \
    --checkpoint "$CKPT" --port "$PORT" --log_every 5 ${EXTRA_SERVER_ARGS:-} > "$SMOKE/logs/server.log" 2>&1 &
SERVER=$!
( while kill -0 $SERVER 2>/dev/null; do
      echo "$(date +%T) total $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | head -1) | $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';')"
      sleep 1
  done > "$SMOKE/logs/gpu_memory.log" ) &
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do
    "$CLIENT_PY" -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', $PORT))==0 else 1)" 2>/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -5 "$SMOKE/logs/server.log"; exit 1; }
    sleep 2
done
echo "server pid $SERVER ready"
CUDA_VISIBLE_DEVICES=$GPU "$CLIENT_PY" -u eval_robotwin.py --task "$TASK" --task_config "$TASK_CONFIG" --seeds "$SMOKE/seeds/$TASK.json" --out_dir "$SMOKE" \
    --port "$PORT" --max_episodes "$NUM" ${EXTRA_CLIENT_ARGS:-} 2>&1 | tee -a "$SMOKE/logs/eval_$TASK.log" | grep -v "Warp\|^$"
echo "server pid $SERVER: peak GPU MiB $(grep -o "$SERVER, [0-9]*" "$SMOKE/logs/gpu_memory.log" | awk '{print $2}' | sort -n | tail -1); other processes peak: $(tr ';' '\n' < "$SMOKE/logs/gpu_memory.log" | grep -o '[0-9]*, [0-9]*' | grep -v "^$SERVER," | awk '{print $2}' | sort -n | tail -1) MiB; total peak $(awk '{print $3}' "$SMOKE/logs/gpu_memory.log" | sort -n | tail -1) MiB"
echo "output: $SMOKE"
