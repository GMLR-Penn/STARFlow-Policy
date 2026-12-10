#!/bin/bash
# Multi-GPU launcher. Hyperparameters live in a YAML config; extra train.py flags override it.
#
#   bash scripts/train.sh configs/train/qwen_starflow.yaml
#   bash scripts/train.sh configs/train/qwen_starflow.yaml --batch_size 6 --noise_std 0.03
#   bash scripts/train.sh configs/train/qwen_starflow.yaml --resume_from runs/<run>/ckpt-20000
#   bash scripts/train.sh configs/train/qwen_starflow_real.yaml          # xArm7 real-world demonstrations
#   bash scripts/train.sh configs/train/qwen_starflow_lora_real.yaml     # the same with LoRA on the VLM, fine-tuning
#                                                                       # the checkpoint in its finetune_from
#
# Env: CUDA_VISIBLE_DEVICES (default: all GPUs), RUN_NAME (default: <config stem>_<timestamp>),
#      MAIN_PROCESS_PORT, WANDB_API_KEY / WANDB_PROJECT / WANDB_ENTITY (or put them in configs/wandb.env),
#      ROBOTWIN_DATA / XARM7_DATA (dataset roots, read only when an index has to be built)
set -e

CONFIG=${1:?usage: bash scripts/train.sh <config.yaml> [--flag value ...]}
shift
cd "$(dirname "$0")/.."

if [ -z "${CUDA_VISIBLE_DEVICES}" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
fi
export CUDA_VISIBLE_DEVICES
NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l)

if [ -f configs/wandb.env ]; then
    set -a; . configs/wandb.env; set +a
fi
RUN_NAME=${RUN_NAME:-$(basename "${CONFIG}" .yaml)_$(date +%Y%m%d-%H%M%S)}
export WANDB_NAME=${WANDB_NAME:-${RUN_NAME}}
OUTPUT_DIR=runs/${RUN_NAME}

case " $* " in *" --help "* | *" -h "*) exec python train.py --help ;; esac

# the episode index and normalisation statistics this run reads: config, then command-line overrides
DATA_FILES=$(python -c 'import sys; from train import parse_args; args = parse_args(sys.argv[1:]); print(args.metas_path, args.norm_stats_path)' --config "${CONFIG}" "$@")
read -r METAS STATS <<< "${DATA_FILES}"

# index the episodes and compute the normalisation statistics on first use. Only the default
# files of each dataset can be built here; any other pair comes from running its prepare script by hand
if [ ! -f "${METAS}" ] || [ ! -f "${STATS}" ]; then
    case "${METAS} ${STATS}" in
        "data/metas/robotwin.json norm_stats/robotwin.json")
            python scripts/prepare_robotwin.py --data_root "${ROBOTWIN_DATA:-../RoboTwin/data}" ;;
        "data/metas/xarm7_cube.json norm_stats/xarm7_cube.json")
            python scripts/prepare_xarm7.py --data_root "${XARM7_DATA:-../rw_data/xarm7-teleop-cube-tasks}" ;;
        *)
            echo "missing ${METAS} or ${STATS}: run scripts/prepare_robotwin.py or scripts/prepare_xarm7.py with these output paths" >&2
            exit 1 ;;
    esac
fi

echo "config=${CONFIG} overrides=${*:-none} output_dir=${OUTPUT_DIR} gpus=${CUDA_VISIBLE_DEVICES}"
LAUNCH_ARGS=(--mixed_precision bf16 --num_processes "${NUM_GPUS}" --main_process_port "${MAIN_PROCESS_PORT:-29517}")
if [ "${NUM_GPUS}" -gt 1 ]; then
    LAUNCH_ARGS+=(--multi_gpu)
fi

# --output_dir comes before "$@" so a user-supplied --output_dir wins
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
accelerate launch "${LAUNCH_ARGS[@]}" train.py --config "${CONFIG}" --output_dir "${OUTPUT_DIR}" "$@"
