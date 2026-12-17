# Sourced by run.sh, run_benchmark.sh, setup_env.sh and smoke/run_smoke.sh: where things are on this machine.
#
# Sets BENCH_DIR (this directory) and REPO, defines bench_require, bench_checkpoint and bench_run_name, and exports
#   ROBOTWIN    RoboTwin 2.0 checkout                    default: RoboTwin next to the STARFlow-Policy checkout
#   CLIENT_PY   python of the simulator env              default: the conda env "RoboTwin"
#   SERVER_PY   python of the policy env                 default: benchmark/robotwin/env (benchmark/robotwin/setup_env.sh)
# Precedence for these and for every other variable of the scripts (GPU, WORKERS, ...):
#   1. the environment of the call;
#   2. benchmark/robotwin/local.env (not tracked, see local.env.example): KEY=VALUE lines;
#   3. the defaults.

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$(dirname "$BENCH_DIR")")"   # benchmark/robotwin -> the directory that holds starflow_policy

if [ -f "$BENCH_DIR/local.env" ]; then
    while IFS= read -r _line || [ -n "$_line" ]; do
        _line="${_line#"${_line%%[![:space:]]*}"}"      # leading blanks
        _line="${_line%"${_line##*[![:space:]]}"}"      # trailing blanks
        _line="${_line#export }"
        case "$_line" in '' | '#'*) continue ;; esac
        case "$_line" in *=*) ;; *) continue ;; esac
        _key="${_line%%=*}"
        _value="${_line#*=}"
        case "$_key" in '' | [0-9]* | *[!A-Za-z0-9_]*) continue ;; esac
        case "$_value" in \"*\") _value="${_value#\"}"; _value="${_value%\"}" ;; \'*\') _value="${_value#\'}"; _value="${_value%\'}" ;; esac
        case "$_value" in "~/"*) _value="$HOME/${_value#\~/}" ;; esac
        _value="${_value//\$HOME/$HOME}"
        [ -n "${!_key+x}" ] || export "$_key=$_value"   # the environment of the call wins
    done < "$BENCH_DIR/local.env"
    unset _line _key _value
fi

if [ -z "${ROBOTWIN:-}" ] && [ -d "$REPO/../../RoboTwin" ]; then
    ROBOTWIN="$(cd "$REPO/../../RoboTwin" && pwd)"
fi
if [ -z "${CLIENT_PY:-}" ]; then
    for _base in "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" /opt/conda; do
        if [ -n "$_base" ] && [ -x "$_base/envs/RoboTwin/bin/python" ]; then CLIENT_PY="$_base/envs/RoboTwin/bin/python"; break; fi
    done
    unset _base
fi
if [ -z "${SERVER_PY:-}" ] && [ -x "$BENCH_DIR/env/bin/python" ]; then
    SERVER_PY="$BENCH_DIR/env/bin/python"
fi
export ROBOTWIN="${ROBOTWIN:-}" CLIENT_PY="${CLIENT_PY:-}" SERVER_PY="${SERVER_PY:-}"

# bench_require robotwin|client|server ...: fail with a pointer to the setup when something is not there
bench_require() {
    local missing=0 what
    for what in "$@"; do
        case "$what" in
            robotwin)
                [ -f "$ROBOTWIN/scripts/eval_policy_xpolicylab.py" ] || {
                    echo "no RoboTwin 2.0 checkout at ROBOTWIN='$ROBOTWIN' (scripts/eval_policy_xpolicylab.py not found)" >&2; missing=1; } ;;
            client)
                [ -x "$CLIENT_PY" ] || { echo "no simulator python at CLIENT_PY='$CLIENT_PY' (the RoboTwin conda env)" >&2; missing=1; } ;;
            server)
                [ -x "$SERVER_PY" ] || { echo "no policy python at SERVER_PY='$SERVER_PY' (bash benchmark/robotwin/setup_env.sh creates benchmark/robotwin/env)" >&2; missing=1; } ;;
        esac
    done
    [ $missing -eq 0 ] || echo "set the path in benchmark/robotwin/local.env (see benchmark/robotwin/local.env.example); bash benchmark/robotwin/setup_env.sh --check tests the setup" >&2
    return $missing
}

# bench_checkpoint <checkpoint>: print the absolute directory of a checkpoint. <checkpoint> is a directory, or a
# checkpoint on the Hugging Face Hub (<user>/<repo>/<folder>, e.g. Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean),
# which scripts/download_checkpoint.py downloads into the Hub cache the first time (18 GB) and finds there
# afterwards. Fails with a message when there is no model.safetensors at either place.
bench_checkpoint() {
    local ref="${1:-}" dir
    if [ -z "$ref" ]; then echo "no checkpoint given" >&2; return 1; fi
    if [ -d "$ref" ]; then
        dir="$(cd "$ref" && pwd)"
    else
        [ -x "$SERVER_PY" ] || { echo "no directory '$ref'; looking it up on the Hugging Face Hub needs the policy python (SERVER_PY='$SERVER_PY')" >&2; return 1; }
        dir="$("$SERVER_PY" "$REPO/scripts/download_checkpoint.py" "$ref")" || return 1
    fi
    [ -f "$dir/model.safetensors" ] || { echo "no model.safetensors in '$dir'" >&2; return 1; }
    echo "$dir"
}

# bench_run_name <checkpoint directory>: the <run> of experiments/<run>/benchmark/<ckpt>. The directory above
# the checkpoint; for a checkpoint in the Hugging Face cache (.../models--<user>--<repo>/snapshots/<commit>/<folder>)
# the repository, so that the output folder does not change with the commit.
bench_run_name() {
    local run
    case "$1" in
        */models--*--*/snapshots/*) run="${1%/snapshots/*}"; run="${run##*/models--}"; echo "${run#*--}" ;;
        *) basename "$(dirname "$1")" ;;
    esac
}
