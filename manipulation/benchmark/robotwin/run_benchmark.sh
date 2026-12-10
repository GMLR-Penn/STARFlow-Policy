#!/bin/bash
# =============================================================================
# RoboTwin 2.0 benchmark of one starflow-policy checkpoint in ONE setting (run.sh runs both), official
# RoboTwin eval protocol (seeds from 100000 with expert check, instructions of the task config's
# eval_instruction, step limits of _eval_step_limit.yml), NUM episodes per task, EXEC_STEPS actions per
# policy query.
#
# TASK_CONFIG picks the setting; the checkpoints are trained on demo_clean only:
#   demo_clean (default)       clean -> clean, "easy": no domain randomization, seen instructions
#   demo_randomized            clean -> randomized, "hard": cluttered table, random unseen background
#                              textures, random light and table height, unseen instructions
# Everything a run produces goes to OUT, by default
#   <repo>/experiments/<run>/benchmark/<ckpt>/<TASK_CONFIG>/     (experiments/ is not tracked)
# for the checkpoint <repo or elsewhere>/runs/<run>/<ckpt>, or <user>/<run>/<ckpt> on the Hugging Face Hub
# (Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean; downloaded on first use, see common.sh).
#
# Phases (all resumable; re-running skips what is done):
#   0. seeds  the scan records of SEEDS_FROM (default: the tracked benchmark/robotwin/seeds/<TASK_CONFIG>, the first
#             10 episodes per task of every published number) are copied to OUT/seeds and not re-scanned
#   1. scan   scan_seeds.py per task from seed 100000 until NUM expert-successful seeds, SCAN_PAR at a time
#   2. merge  merge_seeds.py -> seeds/<task>.json (the first NUM expert-successful seeds)
#   3. eval   policy server (SERVER_PY) + eval_robotwin.py per task (CLIENT_PY); errored episodes get one more pass
#   4. summarize.py -> summary_first<NUM>.md / .json
# Files under OUT: seeds/, results/<task>_w<k>.jsonl, videos/<task>/*.mp4, logs/, summary_first<NUM>.*
#
# Usage: bash benchmark/robotwin/run_benchmark.sh runs/<run>/ckpt-<step>                       (or CKPT=...)
#        TASK_CONFIG=demo_randomized TASKS="adjust_bottle click_bell" bash benchmark/robotwin/run_benchmark.sh <ckpt>
#        The progress goes to stdout (run.sh appends it to OUT/logs/run.log).
#   env: TASK_CONFIG (demo_clean), NUM (50), EXEC_STEPS (50), TASKS (the 50 tasks of
#        $ROBOTWIN/env_cfg/eval/all_tasks.yml), OUT, PORT (8330), GPU (0),
#        SCAN_PAR (2; a scan takes ~4.8 GB of GPU memory), SCAN_MAX (2000 seeds per task),
#        WORKERS (1; an eval env takes ~3 GB next to the 9 GB policy), EXTRA_SERVER_ARGS
#        (e.g. "--denoise_strength 0"), EXTRA_CLIENT_ARGS, TITLE, SCAN_ONLY=1,
#        SEEDS_FROM="<dir> ..." (scan records of the same task config to start from; "" for a fresh scan),
#        ROBOTWIN, CLIENT_PY, SERVER_PY (common.sh, local.env)
# =============================================================================
set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bench_require robotwin client server || exit 2

CKPT="$(bench_checkpoint "${1:-${CKPT:-}}")" || {
    echo "usage: bash benchmark/robotwin/run_benchmark.sh <checkpoint dir | <user>/<repo>/<folder> on the Hugging Face Hub>"; exit 2; }
RUN="$(bench_run_name "$CKPT")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore

NUM=${NUM:-50}
EXEC_STEPS=${EXEC_STEPS:-50}
PORT=${PORT:-8330}
GPU=${GPU:-0}
SCAN_PAR=${SCAN_PAR:-2}
SCAN_MAX=${SCAN_MAX:-2000}
WORKERS=${WORKERS:-1}
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
OUT=${OUT:-$REPO/experiments/$RUN/benchmark/$(basename "$CKPT")/$TASK_CONFIG}
SEED_START=100000
TASKS=${TASKS:-$("$CLIENT_PY" -c "import yaml; print(' '.join(yaml.safe_load(open('$ROBOTWIN/env_cfg/eval/all_tasks.yml'))['tasks']))")}
SEEDS_FROM="${SEEDS_FROM-$BENCH_DIR/seeds/$TASK_CONFIG}"
TITLE="${TITLE:-RoboTwin 2.0 benchmark: $RUN / $(basename "$CKPT") ($TASK_CONFIG, $NUM episodes per task, $EXEC_STEPS actions per query, score-based denoising)}"

mkdir -p "$OUT/logs" "$OUT/results" "$OUT/videos" "$OUT/seeds"
OUT="$(cd "$OUT" && pwd)"
exec 9> "$OUT/.run.lock"
if ! flock -n 9; then echo "another run_benchmark.sh is running on $OUT"; exit 2; fi
cd "$BENCH_DIR"

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | head -1; }
echo "RoboTwin benchmark: $CKPT"
echo "   task config: $TASK_CONFIG | $(echo $TASKS | wc -w) tasks | episodes/task: $NUM | exec_steps: $EXEC_STEPS | workers: $WORKERS | port/gpu: $PORT/$GPU | out: $OUT"
echo "   robotwin: $ROBOTWIN | simulator python: $CLIENT_PY | policy python: $SERVER_PY"
echo "   started: $(date); gpu memory in use: $(gpu_used) MiB"
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then echo "port $PORT busy"; exit 2; fi

# GPU memory in use, every 5 s, for the whole run: scans and rollouts must never run into the GPU's limit
( while true; do echo "$(date '+%F %T') $(gpu_used)"; sleep 5; done >> "$OUT/logs/gpu_memory.log" ) 9>&- &
GPU_LOG_PID=$!
trap 'kill $GPU_LOG_PID 2>/dev/null || true' EXIT
gpu_peak() { awk -v since="$1" '($1 " " $2) >= since && $3 > m { m = $3 } END { print m + 0 }' "$OUT/logs/gpu_memory.log"; }
PHASE_START="$(date '+%F %T')"

# --- 0: scan records to start from (same RoboTwin version, same protocol) ------------------------------
for dir in $SEEDS_FROM; do
    [ -d "$dir" ] || continue
    for task in $TASKS; do
        for f in "$dir/${task}"_1[0-9]*.jsonl; do
            [ -e "$f" ] && [ ! -e "$OUT/seeds/$(basename "$f")" ] && cp "$f" "$OUT/seeds/" && echo "   reusing scan record $f"
        done
    done
done

# --- 1 + 2: expert-check scans until every task has NUM successful seeds -----------------------------
merged_count() { "$CLIENT_PY" -c "
import json, os, sys
p = '$OUT/seeds/$1.json'
print(len(json.load(open(p))['episodes']) if os.path.exists(p) else 0)"; }
merge_task() { "$CLIENT_PY" merge_seeds.py --task "$1" --num "$NUM" --seeds_dir "$OUT/seeds" --start $SEED_START 2>&1 | tail -1 || true; }

echo "=== scan: $(date)"
SCAN_PIDS=""
# number of scans still running; `wait -n <pids>` is not usable for this, it returns at once as soon as one
# of the listed pids has already exited
live_scans() { local n=0 p; for p in $SCAN_PIDS; do if kill -0 "$p" 2>/dev/null; then n=$((n + 1)); fi; done; echo "$n"; }
for task in $TASKS; do
    [ -n "$(ls "$OUT/seeds/${task}"_1*.jsonl 2>/dev/null)" ] && merge_task "$task" > /dev/null
    if [ "$(merged_count "$task")" -ge "$NUM" ]; then continue; fi
    (
        CUDA_VISIBLE_DEVICES=$GPU "$CLIENT_PY" -u "$BENCH_DIR/scan_seeds.py" --task "$task" --start $SEED_START \
            --task_config "$TASK_CONFIG" --count "$SCAN_MAX" --stop_after_ok "$NUM" --out "$OUT/seeds/${task}_${SEED_START}.jsonl" \
            > "$OUT/logs/scan_${task}.log" 2>&1 9>&- || true
        echo "   $(date '+%T') $(merge_task "$task")"
    ) &
    SCAN_PIDS="$SCAN_PIDS $!"
    while [ "$(live_scans)" -ge "$SCAN_PAR" ]; do sleep 2; done
done
for p in $SCAN_PIDS; do wait "$p" 2>/dev/null || true; done
for task in $TASKS; do
    merge_task "$task" >> "$OUT/logs/merge.log"
    n=$(merged_count "$task")
    if [ "$n" -lt "$NUM" ]; then echo "$task: only $n of $NUM expert-successful seeds, see $OUT/logs/scan_${task}.log"; exit 3; fi
done
echo "=== seeds ready: $(date); peak gpu memory during the scan: $(gpu_peak "$PHASE_START") MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$GPU" | head -1)"
PHASE_START="$(date '+%F %T')"
if [ -n "${SCAN_ONLY:-}" ]; then echo "SCAN_ONLY: done"; exit 0; fi

# --- 3: policy server + eval ---------------------------------------------------------------------------
SERVER_PID=""
start_server() {
    CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$SERVER_PY" -u \
        serve_starflow_robotwin.py --checkpoint "$CKPT" --port "$PORT" ${EXTRA_SERVER_ARGS:-} >> "$OUT/logs/server.log" 2>&1 9>&- &
    SERVER_PID=$!
    echo "waiting for the server (pid $SERVER_PID) on port $PORT ..."
    for _ in $(seq 1 120); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "server died, see $OUT/logs/server.log"; return 1; fi
        if "$CLIENT_PY" -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', $PORT))==0 else 1)" 2>/dev/null; then
            echo "server ready; gpu memory in use: $(gpu_used) MiB"; return 0
        fi
        sleep 5
    done
    echo "server did not come up"; return 1
}
CLIENT_PIDS=""
cleanup() {
    kill $GPU_LOG_PID 2>/dev/null || true
    for p in $CLIENT_PIDS; do kill "$p" 2>/dev/null || true; done
    if [ -n "$SERVER_PID" ]; then echo "stopping policy server (pid $SERVER_PID)"; kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
start_server

run_task() {  # one task, WORKERS clients; returns non-zero when an episode errored
    local task=$1 status=0
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "policy server is gone, restarting it"; start_server; }
    CLIENT_PIDS=""
    for w in $(seq 0 $((WORKERS - 1))); do
        CUDA_VISIBLE_DEVICES=$GPU "$CLIENT_PY" -u "$BENCH_DIR/eval_robotwin.py" --task "$task" --seeds "$OUT/seeds/$task.json" \
            --out_dir "$OUT" --task_config "$TASK_CONFIG" --port "$PORT" --worker "$w" --num_workers "$WORKERS" --exec_steps "$EXEC_STEPS" \
            --max_episodes "$NUM" ${EXTRA_CLIENT_ARGS:-} >> "$OUT/logs/eval_${task}_w${w}.log" 2>&1 9>&- &
        CLIENT_PIDS="$CLIENT_PIDS $!"
        [ "$WORKERS" -gt 1 ] && sleep 20
    done
    for p in $CLIENT_PIDS; do wait "$p" || status=1; done
    CLIENT_PIDS=""
    return $status
}

RETRY=""
for task in $TASKS; do
    echo "=== $task: $(date '+%F %T'); gpu memory in use: $(gpu_used) MiB"
    run_task "$task" || RETRY="$RETRY $task"
    "$CLIENT_PY" summarize.py "$OUT" --num "$NUM" --title "$TITLE" | grep "^| $task " || true
done
STATUS=0
for task in $RETRY; do
    echo "=== $task (second pass for errored episodes): $(date '+%F %T')"
    run_task "$task" || { echo "$task still has errored episodes, see $OUT/logs/eval_${task}_w*.log"; STATUS=1; }
done

# --- 4: summary ------------------------------------------------------------------------------------------
echo "=== summary: $(date); peak gpu memory during the rollouts: $(gpu_peak "$PHASE_START") MiB"
"$CLIENT_PY" summarize.py "$OUT" --num "$NUM" --tasks $TASKS --title "$TITLE"
echo "=== done: $(date), status $STATUS"
exit $STATUS
