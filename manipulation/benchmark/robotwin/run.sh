#!/bin/bash
# =============================================================================
# RoboTwin 2.0 benchmark of one starflow-policy checkpoint in both settings:
#   demo_clean        clean -> clean, "easy"
#   demo_randomized   clean -> randomized, "hard"
# 50 actions per query, score-based denoising (the server default), run_benchmark.sh per setting.
#
#   bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step>
#   bash benchmark/robotwin/run.sh Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean         (from the Hugging Face Hub:
#                                                    downloaded on first use; <run> = STARFlow-Policy, see common.sh)
#   setsid nohup bash benchmark/robotwin/run.sh runs/<run>/ckpt-<step> > /dev/null 2>&1 &        (detached)
#
# Output: OUT_ROOT = <repo>/experiments/<run>/benchmark/<ckpt>/   (experiments/ is not tracked)
#   run.log                         what this script did and when
#   smoke/selftest.log, ...         pre-run checks of the checkpoint
#   <setting>/                      seeds/, results/, videos/, logs/run.log, summary_first<NUM>.md / .json
#   comparison.md / .json           against the other checkpoints benchmarked next to this one
#
# Order (everything resumable: re-running skips what is done):
#   0. queue: wait until no other benchmark runs on this machine and GPU_FREE_MIB of GPU memory are free
#      (QUEUE=0 skips the wait, e.g. for a second benchmark on another GPU with its own PORT)
#   1. pre-run checks of the checkpoint (CHECKS=0 skips them): the server's --selftest (stops the run if the
#      checkpoint does not load) and, when $ROBOTWIN/data/demo_clean holds demonstrations, teacher_forced.py
#   2. for setting in SETTINGS: run_benchmark.sh with STAGES episodes per task (default 50). The first 10
#      episodes of a task are those of the published numbers (seeds and instructions from the tracked
#      benchmark/robotwin/seeds); for the others the expert-check scan continues after the last recorded seed.
#      STAGES may list several values, e.g. "10 50": one pass over the settings per value, the later passes
#      only run the episodes that are still missing.
#   3. compare.py: this checkpoint against the others under experiments/<run>/benchmark/ on the episodes
#      they share
#
#   env: STAGES ("50"), SETTINGS ("demo_clean demo_randomized"), OUT_ROOT, QUEUE (1), GPU_FREE_MIB (13000),
#        CHECKS (1), COMPARE_WITH ("[label=]dir ..." further benchmark directories for compare.py);
#        GPU, PORT, WORKERS, SCAN_PAR, SCAN_MAX, TASKS, EXTRA_SERVER_ARGS, ... as in run_benchmark.sh;
#        ROBOTWIN, CLIENT_PY, SERVER_PY (common.sh, local.env)
# =============================================================================
set -uo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bench_require robotwin client server || exit 2

CKPT="$(bench_checkpoint "${1:-${CKPT:-}}")" || {
    echo "usage: bash benchmark/robotwin/run.sh <checkpoint dir | <user>/<repo>/<folder> on the Hugging Face Hub>"; exit 2; }
export CKPT
RUN="$(bench_run_name "$CKPT")"
NAME="$(basename "$CKPT")"
OUT_ROOT="${OUT_ROOT:-$REPO/experiments/$RUN/benchmark/$NAME}"
mkdir -p "$OUT_ROOT/smoke"
OUT_ROOT="$(cd "$OUT_ROOT" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
export GPU="${GPU:-0}"
STAGES="${STAGES-50}"
SETTINGS="${SETTINGS-demo_clean demo_randomized}"
GPU_FREE_MIB=${GPU_FREE_MIB:-13000}   # policy 8.6 GB + one simulator up to 3.8 GB

log() { echo "$(date '+%F %T') $*" >> "$OUT_ROOT/run.log"; }
exec 8> "$OUT_ROOT/.run.lock"
if ! flock -n 8; then echo "another benchmark/robotwin/run.sh is running on $OUT_ROOT"; exit 2; fi
log "run.sh started (pid $$): $CKPT, stages \"$STAGES\", settings \"$SETTINGS\", gpu $GPU"

# --- 0: one benchmark at a time ------------------------------------------------------------------------
# Two policies do not fit one 16 GB GPU, so a new benchmark queues behind a running one. benchmark/robotwin/run.sh
# instances take turns on a lock; processes of a benchmark started in another way (run_benchmark.sh, the
# server, eval and scan processes, the ckpt-*/run.sh wrappers of experiments/<run>/benchmark) are waited for.
others() {
    ps -eo pid=,ppid=,args= | awk -v self="$$" '
        $1 == self || $2 == self { next }
        $3 ~ /(^|\/)(bash|sh|python[0-9.]*)$/ {
            s = ($4 == "-u") ? $5 : $4
            if (s ~ /(^|\/)(run_benchmark\.sh|serve_starflow_robotwin\.py|eval_robotwin\.py|scan_seeds\.py|teacher_forced\.py|run_smoke\.sh)$/) print $1
            else if (s ~ /(^|\/)ckpt-[0-9]+\/run\.sh$/) print $1
        }' | tr '\n' ' '
}
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | head -1; }
if [ "${QUEUE:-1}" != 0 ]; then
    mkdir -p "$REPO/experiments"
    exec 7> "$REPO/experiments/.benchmark_gpu$GPU.lock"
    if ! flock -n 7; then log "queued behind another benchmark/robotwin/run.sh on gpu $GPU"; flock 7; fi
    ok=0; waited=0
    while [ $ok -lt 2 ]; do  # two consecutive polls: a benchmark has a gap between its settings
        o="$(others)"; free="$(gpu_free)"
        if [ -z "$o" ] && [ "$free" -ge "$GPU_FREE_MIB" ]; then ok=$((ok + 1)); else ok=0; fi
        if [ $ok -eq 0 ] && [ $((waited % 1800)) -eq 0 ]; then log "waiting: other benchmark processes [${o:-none}], gpu memory free $free MiB (need $GPU_FREE_MIB)"; fi
        if [ $ok -lt 2 ]; then sleep 30; waited=$((waited + 30)); fi
    done
    log "gpu free ($(gpu_free) MiB) after ${waited}s of waiting"
fi

# --- 1: pre-run checks of the checkpoint ---------------------------------------------------------------
cd "$BENCH_DIR"
check() {  # name, marker of a complete log, command...
    local name=$1 marker=$2; shift 2
    if grep -q "$marker" "$OUT_ROOT/smoke/$name.log" 2>/dev/null; then return 0; fi
    CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$@" > "$OUT_ROOT/smoke/$name.log" 2>&1 7>&- 8>&-
    local rc=$?
    if [ $rc -ne 0 ] || ! grep -q "$marker" "$OUT_ROOT/smoke/$name.log"; then log "smoke/$name.log: FAILED (exit $rc)"; return 1; fi
    log "smoke/$name.log: done"
}
if [ "${CHECKS:-1}" != 0 ]; then
    check selftest "selftest request path" "$SERVER_PY" -u serve_starflow_robotwin.py --checkpoint "$CKPT" --selftest ${EXTRA_SERVER_ARGS:-} \
        || { log "the checkpoint does not load or does not run: stopping"; exit 4; }
    if ls "$ROBOTWIN"/data/demo_clean/*/aloha_agilex/data/episode_*.hdf5 > /dev/null 2>&1; then
        check teacher_forced "^peak GPU memory allocated" "$SERVER_PY" -u smoke/teacher_forced.py --checkpoint "$CKPT" \
            || log "teacher-forced check incomplete; the benchmark goes on"
    else
        log "smoke/teacher_forced.log: skipped, no demonstrations under $ROBOTWIN/data/demo_clean"
    fi
fi

# --- 2: the benchmark ----------------------------------------------------------------------------------
STATUS=0
for num in $STAGES; do
    for cfg in $SETTINGS; do
        mkdir -p "$OUT_ROOT/$cfg/logs"
        log "$cfg, $num episodes per task: started"
        NUM="$num" TASK_CONFIG="$cfg" OUT="$OUT_ROOT/$cfg" bash "$BENCH_DIR/run_benchmark.sh" "$CKPT" >> "$OUT_ROOT/$cfg/logs/run.log" 2>&1 7>&- 8>&-
        rc=$?
        log "$cfg, $num episodes per task: run_benchmark.sh exit $rc"
        [ $rc -eq 0 ] || STATUS=$rc
    done
done

# --- 3: paired comparison with the other checkpoints on the episodes they share ------------------------
last="${STAGES##* }"
if [ -n "$last" ]; then
    "$CLIENT_PY" "$BENCH_DIR/compare.py" "$OUT_ROOT" --num "$last" --settings $SETTINGS ${COMPARE_WITH:+--against $COMPARE_WITH} \
        > /dev/null 2>> "$OUT_ROOT/run.log" 7>&- 8>&- || log "compare.py failed"
fi
log "run.sh finished, status $STATUS"
exit $STATUS
