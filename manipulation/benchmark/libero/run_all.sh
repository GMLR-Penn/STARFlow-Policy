#!/bin/bash
# LIBERO benchmark of a context-policy checkpoint (score-based denoising on): start the policy server (policy
# env), run the four LIBERO suites with libero_client.py (libero env, PARALLEL suites at a time against the one
# server), then write summary.md / summary.json. nfvla's run_all.sh with the checkpoint as an argument.
#
#   bash benchmark/libero/run_all.sh <checkpoint dir> [PARALLEL=2] [NUM_TRIALS=50]
#
#   <checkpoint dir>  a checkpoint of this repository (scripts/convert_nfvla.py), or one written by nfvla
#                     together with NORM_STATS=norm_stats/libero.json. Instead of a directory: a checkpoint on
#                     the Hugging Face Hub, downloaded on first use (3.2 GB), with <run> = its repository; the
#                     released one holds its statistics and needs no NORM_STATS:
#                       bash benchmark/libero/run_all.sh Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO
#   Env overrides: SERVER_PY (python of the policy env; default: python), LIBERO_PY (python of the simulator
#                  env; default: ~/miniconda3/envs/libero/bin/python), GPU (0), PORT (8102),
#                  SUITES ("libero_spatial libero_object libero_goal libero_10"), SEED (7),
#                  OUT (default: <repo>/experiments/<run>/benchmark/<ckpt>/libero; experiments/ is not tracked),
#                  OUT_PREFIX ("" -> results/ videos/ summary.*; "smoke/" -> smoke/results ...),
#                  SERVER_ARGS (extra serve_policy.py flags, e.g. "--no-score-denoise", "--precision fp32"),
#                  CLIENT_ARGS (extra libero_client.py flags, e.g. "--no_video")
#
# Everything is written under OUT; the client runs with cwd there, so none of its relative outputs land in
# the worktree. Safe to re-run: suites whose client log already has a "Total success rate" line are skipped.
set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${BENCH_DIR}/../.." && pwd)"   # benchmark/libero -> the directory that holds starflow_policy

CKPT="${1:-${CKPT:-}}"
SERVER_PY="${SERVER_PY:-python}"
usage() { echo "usage: bash benchmark/libero/run_all.sh <checkpoint dir | <user>/<repo>/<folder> on the Hugging Face Hub> [PARALLEL=2] [NUM_TRIALS=50]" >&2; exit 2; }
[[ -n "${CKPT}" ]] || usage
if [[ -d "${CKPT}" ]]; then
    CKPT="$(cd "${CKPT}" && pwd)"
    RUN="$(basename "$(dirname "${CKPT}")")"
else   # not a directory: a checkpoint on the Hugging Face Hub, into the Hub cache (.../models--<user>--<repo>/snapshots/<commit>/<folder>)
    command -v "${SERVER_PY}" > /dev/null || { echo "no policy python at SERVER_PY='${SERVER_PY}'" >&2; exit 2; }
    CKPT="$("${SERVER_PY}" "${REPO}/scripts/download_checkpoint.py" "${CKPT}")" || usage
    RUN="${CKPT%/snapshots/*}"; RUN="${RUN##*/models--}"; RUN="${RUN#*--}"   # the repository
fi
PARALLEL="${2:-2}"          # suites evaluated concurrently (one simulator each; inference is serialized in the server)
NUM_TRIALS="${3:-50}"       # official LIBERO protocol: 50 rollouts per task (one per init state)
NORM_STATS="${NORM_STATS:-}"
LIBERO_PY="${LIBERO_PY:-${HOME}/miniconda3/envs/libero/bin/python}"
GPU="${GPU:-0}"
PORT="${PORT:-8102}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
SEED="${SEED:-7}"
OUT_PREFIX="${OUT_PREFIX:-}"
SERVER_ARGS="${SERVER_ARGS:-}"
CLIENT_ARGS="${CLIENT_ARGS:-}"
NAME="$(basename "${CKPT}")"
OUT="${OUT:-${REPO}/experiments/${RUN}/benchmark/${NAME}/libero}"
RUN_TAG="$(echo "${OUT_PREFIX}" | tr '/' '_')$(date +%Y%m%d_%H%M%S)"

command -v "${SERVER_PY}" > /dev/null || { echo "no policy python at SERVER_PY='${SERVER_PY}'" >&2; exit 2; }
[[ -x "${LIBERO_PY}" ]] || { echo "no simulator python at LIBERO_PY='${LIBERO_PY}' (the LIBERO conda env)" >&2; exit 2; }
if [[ -n "${NORM_STATS}" ]]; then NORM_STATS="$(cd "$(dirname "${NORM_STATS}")" && pwd)/$(basename "${NORM_STATS}")"; fi

mkdir -p "${OUT}"
cd "${OUT}"
mkdir -p logs "${OUT_PREFIX}results" "${OUT_PREFIX}videos"
SERVER_LOG="logs/server_${RUN_TAG}.log"
: > logs/server.pid

cleanup() {
    if [[ -s logs/server.pid ]]; then
        echo "[run_all] stopping policy server"
        while read -r pid; do kill "${pid}" 2>/dev/null || true; done < logs/server.pid
    fi
}
trap cleanup EXIT

echo "[run_all] ckpt=${CKPT} trials=${NUM_TRIALS} parallel=${PARALLEL} suites=${SUITES} out=${OUT}/${OUT_PREFIX} ($(date))"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONDONTWRITEBYTECODE=1 nohup "${SERVER_PY}" "${BENCH_DIR}/serve_policy.py" \
    --checkpoint "${CKPT}" ${NORM_STATS:+--norm-stats "${NORM_STATS}"} --port "${PORT}" --seed 0 ${SERVER_ARGS} \
    > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" >> logs/server.pid
echo "[run_all] policy server pid=${SERVER_PID} port=${PORT} log=${OUT}/${SERVER_LOG}"

for ((t = 0; t < 600; t++)); do
    if grep -q '^READY' "${SERVER_LOG}" 2>/dev/null; then break; fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "[run_all] policy server died; see ${OUT}/${SERVER_LOG}" >&2
        tail -3 "${SERVER_LOG}" >&2 || true
        exit 1
    fi
    sleep 2
done
grep -q '^READY' "${SERVER_LOG}" || { echo "[run_all] server not ready after 20 min" >&2; exit 1; }
grep '^READY\|ready:' "${SERVER_LOG}"

# Headless MuJoCo rendering through EGL on the GPU (robosuite picks EGL when MUJOCO_GL is unset
# and no display is attached; pin it so a remote-desktop session cannot switch it to GLFW).
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

run_suite() {
    local suite="$1"
    local log="${OUT_PREFIX}results/${suite}.txt"
    if grep -q "Total success rate" "${log}" 2>/dev/null; then
        echo "[run_all] ${suite}: done already, skipping (${log})"
        return 0
    fi
    echo "[run_all] ${suite}: start ($(date)) -> ${log}"
    CUDA_VISIBLE_DEVICES="${GPU}" PYTHONDONTWRITEBYTECODE=1 "${LIBERO_PY}" -u "${BENCH_DIR}/libero_client.py" \
        --host 127.0.0.1 --port "${PORT}" --client_type websocket \
        --task_suite "${suite}" --num_trials "${NUM_TRIALS}" --seed "${SEED}" \
        --video_out "${OUT_PREFIX}videos" ${CLIENT_ARGS} > "${log}" 2>&1 \
        || echo "[run_all] ${suite}: client exited with status $? (see ${log})"
    echo "[run_all] ${suite}: finished ($(date)): $(grep 'Total success rate' "${log}" || echo 'no total line')"
}

# Wait only on the suite jobs: a bare `wait` would also block on the policy server, which is a
# background child of this script and never exits on its own (bash >= 5.1 for `wait -n -p`).
suite_pids=()
for suite in ${SUITES}; do
    run_suite "${suite}" &
    suite_pids+=("$!")
    if (( ${#suite_pids[@]} >= PARALLEL )); then
        done_pid=""
        wait -n -p done_pid "${suite_pids[@]}" || true   # whichever suite finishes first frees the slot
        if [[ -z "${done_pid:-}" ]]; then
            suite_pids=()                                 # none of them is a live child any more
        else
            for i in "${!suite_pids[@]}"; do
                [[ "${suite_pids[$i]}" == "${done_pid}" ]] && unset 'suite_pids[i]'
            done
            suite_pids=("${suite_pids[@]}")
        fi
    fi
done
for pid in "${suite_pids[@]}"; do wait "${pid}" || true; done

"${LIBERO_PY}" "${BENCH_DIR}/summarize.py" --results-dir "${OUT_PREFIX}results" --out "${OUT_PREFIX}summary" \
    --num-trials "${NUM_TRIALS}" --title "LIBERO benchmark: ${RUN} / ${NAME} (score-based denoising, ${NUM_TRIALS} rollouts per task)" \
    | tee "logs/summary_${RUN_TAG}.log"
echo "[run_all] done ($(date)); output: ${OUT}/${OUT_PREFIX}"
