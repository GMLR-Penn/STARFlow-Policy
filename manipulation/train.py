"""Train the Qwen3-VL TARFlow policy on RoboTwin 2.0 or on the xArm7 real-world demonstrations.

    python train.py --config configs/train/qwen_starflow.yaml [--flag value ...]
    bash scripts/train.sh configs/train/qwen_starflow.yaml            # multi-GPU through accelerate
    bash scripts/train.sh configs/train/qwen_starflow_real.yaml       # xArm7

Every key of the YAML config is a flag below; flags given on the command line
override the config. The dataset follows the episode index (``metas_path``): an
index written by ``scripts/prepare_xarm7.py`` is read by ``XArm7Dataset``, one
written by ``scripts/prepare_robotwin.py`` by ``RoboTwinDataset``; cameras, image
size and action dimension come from the config and have to match it.
The VLM (deep block) is trained at ``learning_rate * vlm_lr_coef``: all of it
by default, its LoRA adapters over frozen pretrained weights with ``use_lora``.
Everything trained from scratch (shallow flow, ``deep_in``, ``<sos>``,
``deep_head``) is trained at ``learning_rate``.
``finetune_from`` names a checkpoint of another run to fine-tune: the run starts
from its VLM, and from its flow when the action dimension is the same. Left
unset, the run starts from the pretrained VLM and a fresh flow.
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from accelerate import Accelerator, DistributedDataParallelKwargs

from starflow_policy import ActionNormalizer, QwenStarFlowPolicy, StarFlowPolicyConfig
from starflow_policy.data import build_dataset, build_train_dataloader, load_metas
from starflow_policy.hub import resolve_checkpoint
from starflow_policy.policy import TOKENIZER_DIR, action_errors, build_processor

MODEL_KEYS = [
    "vlm_path", "gradient_checkpointing", "use_lora", "lora_rank", "lora_alpha", "lora_dropout", "lora_vision",
    "finetune_from", "action_dim", "num_actions", "shallow_blocks", "shallow_layers", "shallow_hidden", "shallow_heads",
    "shallow_use_rope", "use_softplus", "soft_clip", "noise_std", "cameras", "image_size", "prompt_template",
]  # fmt: skip


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("TARFlow policy training", add_help=False)
    flag = argparse.BooleanOptionalAction
    parser.add_argument("--config", type=str, default=None, help="YAML file whose keys are the flags below")

    # I/O
    parser.add_argument("--output_dir", type=str, default="runs/debug")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="checkpoint to continue from (weights, step and, if saved, optimizer state): a directory, "
                             "or <user>/<repo>/<folder> on the Hugging Face Hub")

    # Model (stored in the checkpoint; ignored when resuming)
    parser.add_argument("--vlm_path", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--gradient_checkpointing", type=str, default="none", choices=["none", "vision", "all"],
                        help="recompute activations in the backward pass: 'vision' checkpoints the vision tower "
                             "(-1 GiB per sample, ~30%% slower), 'all' also the language model (~1.9x slower)")
    parser.add_argument("--use_lora", action=flag, default=False,
                        help="freeze the pretrained VLM and train LoRA adapters on its linear layers; checkpoints "
                             "then hold the adapters and the flow only (--no-use_lora, the default: train every "
                             "VLM weight; the lora_* flags are then unused)")
    parser.add_argument("--lora_rank", type=int, default=32, help="adapter rank, with --use_lora")
    parser.add_argument("--lora_alpha", type=int, default=16, help="adapter updates are scaled by alpha / rank")
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_vision", action=flag, default=True,
                        help="adapters in the vision tower too (--no-lora_vision: language model only)")
    parser.add_argument("--finetune_from", type=str, default=None,
                        help="checkpoint directory of another run to fine-tune, in a new run from step 0: its VLM "
                             "replaces the pretrained one (frozen under the adapters with --use_lora), and its flow "
                             "is taken too when the action dimension is the same. Unset, null in the config or '' "
                             "here: start from the pretrained VLM and a fresh flow")
    parser.add_argument("--action_dim", type=int, default=14)
    parser.add_argument("--num_actions", type=int, default=50, help="H: action tokens per chunk")
    parser.add_argument("--shallow_blocks", type=int, default=3)
    parser.add_argument("--shallow_layers", type=int, default=3, help="transformer layers per shallow block")
    parser.add_argument("--shallow_hidden", type=int, default=1024)
    parser.add_argument("--shallow_heads", type=int, default=16)
    parser.add_argument("--shallow_use_rope", action=flag, default=True,
                        help="1D RoPE in the shallow blocks (--no-shallow_use_rope: learned position table)")
    parser.add_argument("--use_softplus", action=flag, default=True,
                        help="sigma = softplus(raw + c) (--no-use_softplus: sigma = exp(raw))")
    parser.add_argument("--soft_clip", type=float, default=4.0,
                        help="bound raw scale and shift with c * tanh(out / c); 0 disables")
    parser.add_argument("--noise_std", type=float, default=0.05,
                        help="std of the Gaussian noise added to normalised actions during training")
    parser.add_argument("--cameras", type=str, nargs="+", default=["head_camera", "left_camera", "right_camera"])
    parser.add_argument("--image_size", type=int, nargs=2, default=[256, 320], help="H W, multiples of 32")
    parser.add_argument("--prompt_template", type=str, default="{instruction}")

    # Data
    parser.add_argument("--metas_path", type=str, default="data/metas/robotwin.json",
                        help="episode index written by scripts/prepare_robotwin.py or scripts/prepare_xarm7.py; "
                             "it decides which dataset reads the episodes")
    parser.add_argument("--norm_stats_path", type=str, default="norm_stats/robotwin.json")
    parser.add_argument("--splits", type=str, nargs="*", default=None, help="e.g. demo_clean demo_randomized")
    parser.add_argument("--tasks", type=str, nargs="*", default=None, help="restrict to these tasks")
    parser.add_argument("--image_aug", action=flag, default=True,
                        help="random 90%%-area crop + colour jitter (centre crop at test time)")
    parser.add_argument("--num_workers", type=int, default=8, help="dataloader workers per process")

    # Optimisation
    parser.add_argument("--batch_size", type=int, default=3, help="per process")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="LR of the modules trained from scratch")
    parser.add_argument("--vlm_lr_coef", type=float, default=0.2,
                        help="LR of the VLM weights, or of their LoRA adapters, = learning_rate * vlm_lr_coef")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="0 disables clipping")
    parser.add_argument("--freeze_vlm_steps", type=int, default=0,
                        help="hold the VLM at LR 0 for the first N steps")
    parser.add_argument("--skip_loss_above", type=float, default=1e4,
                        help="drop the update when |loss| exceeds this or is not finite (0 disables)")

    # Schedule
    parser.add_argument("--iters", type=int, default=150_000, help="optimizer steps")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="linear warmup from 10%% to 100%% of the LR")
    parser.add_argument("--lr_schedule", type=str, default="multistep", choices=["multistep", "cosine", "constant"])
    parser.add_argument("--num_steps_before_decay", type=int, default=100_000,
                        help="multistep: the LR drops by 10x after this many steps")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="cosine: final LR / peak LR")

    # Logging / checkpoints
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--sample_interval", type=int, default=1000,
                        help="every N steps, sample action chunks for part of the batch and log their error (0: off)")
    parser.add_argument("--sample_batch", type=int, default=4)
    parser.add_argument("--save_interval", type=int, default=10_000)
    parser.add_argument("--keep_last_ckpts", type=int, default=0,
                        help="keep only the newest N checkpoints (0 keeps all; a checkpoint is ~18 GB, "
                             "~0.8 GB with LoRA)")
    parser.add_argument("--keep_every", type=int, default=0,
                        help="never prune checkpoints whose step is a multiple of this")
    parser.add_argument("--save_optimizer", action=flag, default=False,
                        help="also write optimizer.pt (~36 GB, ~1.6 GB with LoRA) to the newest checkpoint for "
                             "exact resumption")
    parser.add_argument("--wandb_project", type=str, default="starflow-policy")

    # System
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "bf16"])
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    """Parse flags; values from --config act as defaults that explicit flags override."""
    parser = argparse.ArgumentParser("TARFlow policy training", parents=[get_args_parser()])
    config_path = parser.parse_known_args(argv)[0].config
    if config_path:
        config = yaml.safe_load(Path(config_path).read_text()) or {}
        unknown = set(config) - set(vars(parser.parse_args([])))
        if unknown:
            parser.error(f"unknown keys in {config_path}: {sorted(unknown)}")
        parser.set_defaults(**config)
    return parser.parse_args(argv)


def get_logger(output_dir: Path, is_main: bool) -> logging.Logger:
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if is_main and not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
        for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "train.log", mode="a")):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    elif not logger.handlers:
        logger.addHandler(logging.NullHandler())  # other ranks stay silent
    return logger


def lr_factor(step: int, args: argparse.Namespace) -> float:
    """Multiplier on the base LR at an optimizer step."""
    if step < args.warmup_steps:
        return 0.1 + 0.9 * step / args.warmup_steps
    if args.lr_schedule == "multistep":
        return 0.1 if step >= args.num_steps_before_decay else 1.0
    if args.lr_schedule == "cosine":
        progress = (step - args.warmup_steps) / max(1, args.iters - args.warmup_steps)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return 1.0


def set_learning_rates(optimizer: torch.optim.Optimizer, step: int, args: argparse.Namespace) -> dict[str, float]:
    factor = lr_factor(step, args)
    rates = {
        "flow": args.learning_rate * factor,
        "vlm": 0.0 if step < args.freeze_vlm_steps else args.learning_rate * args.vlm_lr_coef * factor,
    }
    for group in optimizer.param_groups:
        group["lr"] = rates[group["name"]]
    return rates


def prune_checkpoints(output_dir: Path, args: argparse.Namespace, logger: logging.Logger) -> None:
    """Keep the newest ``keep_last_ckpts`` checkpoints, every multiple of ``keep_every`` and the final one."""
    if args.keep_last_ckpts <= 0:
        return
    steps = sorted(int(p.name[5:]) for p in output_dir.glob("ckpt-*") if p.is_dir() and p.name[5:].isdigit())
    protected = set(steps[-args.keep_last_ckpts :]) | {args.iters}
    if args.keep_every > 0:
        protected |= {s for s in steps if s % args.keep_every == 0}
    for step in steps:
        if step not in protected:
            logger.info(f"pruning superseded checkpoint ckpt-{step}")
            shutil.rmtree(output_dir / f"ckpt-{step}", ignore_errors=True)


def save_checkpoint(model, processor, optimizer, norm_stats, step, output_dir, args, logger) -> None:
    save_dir = output_dir / f"ckpt-{step}"
    logger.info(f"saving checkpoint to {save_dir}")
    model.save_checkpoint(save_dir, norm_stats=norm_stats)
    processor.tokenizer.save_pretrained(save_dir / TOKENIZER_DIR)
    (save_dir / "state.json").write_text(json.dumps({"global_step": step}))
    if args.save_optimizer:
        torch.save(optimizer.state_dict(), save_dir / "optimizer.pt")
        for old in output_dir.glob("ckpt-*/optimizer.pt"):  # only the newest checkpoint keeps its optimizer
            if old.parent != save_dir:
                old.unlink()
    prune_checkpoints(output_dir, args, logger)


@torch.no_grad()
def sample_metrics(model, batch, normalizer, count: int) -> dict[str, float]:
    """Sample action chunks for the first ``count`` items and compare them with the demonstrated actions.

    Runs in float32, like inference: sampling is far more sensitive to bf16 rounding than the likelihood pass.
    """
    was_training = model.training
    model.eval()
    start = time.time()
    with torch.autocast(batch["images"].device.type, enabled=False):
        predicted = model.sample(batch["input_ids"][:count], batch["attention_mask"][:count], batch["images"][:count])
    metrics = action_errors(predicted, batch["actions"][:count], normalizer)
    metrics["sample_seconds_per_chunk"] = (time.time() - start) / max(1, min(count, len(predicted)))
    model.train(was_training)
    return metrics


def main(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="wandb" if use_wandb else None,
        project_dir=str(output_dir),
        # every trained parameter receives a gradient, and with all 4.5 B parameters trained a second
        # copy of the gradients in DDP's communication buckets would cost another 17 GiB per GPU
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False, gradient_as_bucket_view=True)],
    )
    is_main = accelerator.is_main_process
    logger = get_logger(output_dir, is_main)
    torch.manual_seed(args.seed + accelerator.process_index)
    np.random.seed(args.seed + accelerator.process_index)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    world = accelerator.num_processes
    effective_batch = args.batch_size * world * args.gradient_accumulation_steps
    logger.info(f"args: {vars(args)}")

    # ---- model -----------------------------------------------------------------
    start_step = 0
    if args.resume_from:
        logger.info(f"resuming from {args.resume_from}")
        resume_dir = resolve_checkpoint(args.resume_from)  # the directory itself, or the copy of a Hub checkpoint
        model = QwenStarFlowPolicy.from_checkpoint(resume_dir)
        state_path = resume_dir / "state.json"
        if state_path.is_file():
            start_step = int(json.loads(state_path.read_text())["global_step"])
        changed = {k: (getattr(model.config, k), getattr(args, k)) for k in MODEL_KEYS
                   if getattr(model.config, k) != getattr(args, k) and k != "gradient_checkpointing"}  # fmt: skip
        if changed:
            logger.warning(f"model flags differ from the checkpoint and are ignored (checkpoint, flag): {changed}")
        model.set_gradient_checkpointing(args.gradient_checkpointing)
    else:
        model = QwenStarFlowPolicy(StarFlowPolicyConfig(**{k: getattr(args, k) for k in MODEL_KEYS}))
        if model.config.finetune_from:
            logger.info(
                f"fine-tuning {model.config.finetune_from}: starting from its VLM and "
                + ("its flow" if model.flow_from_source else "a fresh flow (its flow has another shape, "
                   "e.g. another action_dim, and is not used)")
            )  # fmt: skip
    config = model.config
    summary = model.parameter_summary()
    logger.info("parameters: " + ", ".join(f"{k}={v / 1e6:.1f}M" for k, v in summary.items()))
    logger.info(
        f"vlm: LoRA, rank {config.lora_rank}, alpha {config.lora_alpha}, "
        f"{'all linear layers' if config.lora_vision else 'language model only'}"
        if config.use_lora
        else "vlm: full fine-tuning"
    )

    # ---- data ------------------------------------------------------------------
    norm_stats = json.loads(Path(args.norm_stats_path).read_text())
    normalizer = ActionNormalizer(norm_stats)
    if normalizer.action_dim != config.action_dim:
        raise ValueError(f"norm stats are {normalizer.action_dim}-D but the model predicts {config.action_dim}-D")
    processor = build_processor(model)
    episodes = load_metas(args.metas_path, splits=args.splits, tasks=args.tasks)
    dataset = build_dataset(
        episodes, normalizer, config.cameras, config.image_size, config.num_actions,
        training=True, image_aug=args.image_aug,
    )  # fmt: skip
    dataloader = build_train_dataloader(
        dataset, processor, args.batch_size, args.num_workers, seed=args.seed + 1000 * accelerator.process_index
    )
    logger.info(
        f"data: {type(dataset).__name__}, {len(episodes)} episodes, {len(dataset)} frames, "
        f"{len(config.cameras)} cameras"
    )

    # ---- optimizer -------------------------------------------------------------
    model.to(accelerator.device)  # before the optimizer: fused AdamW wants its parameters on the device
    groups = model.param_groups()
    optimizer = torch.optim.AdamW(
        [{"name": name, "params": params, "lr": 0.0} for name, params in groups.items()],
        betas=tuple(args.betas), weight_decay=args.weight_decay, fused=torch.cuda.is_available(),
    )  # fmt: skip
    optimizer_path = resume_dir / "optimizer.pt" if args.resume_from else None
    if optimizer_path is not None and optimizer_path.is_file():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
        logger.info("restored optimizer state")
    model, optimizer = accelerator.prepare(model, optimizer)
    raw_model = accelerator.unwrap_model(model)
    # In full fine-tuning the gradients are 17 GiB. When they have to persist between backward
    # passes anyway (accumulation, or DDP, whose communication buckets double as the .grad tensors),
    # zero them in place: setting them to None makes the next backward allocate a second 17 GiB copy
    # next to the buckets. A single process without accumulation frees them instead, which leaves
    # room for a larger batch. With LoRA the gradients are under 1 GiB and either way works.
    free_grads = world == 1 and args.gradient_accumulation_steps == 1

    if is_main:
        hparams = {"args": vars(args), "model_config": config.to_dict(), "parameters": summary,
                   "num_processes": world, "effective_batch_size": effective_batch}  # fmt: skip
        (output_dir / f"hparams_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(hparams, indent=2))
        if use_wandb:
            accelerator.init_trackers(
                os.environ.get("WANDB_PROJECT", args.wandb_project),
                config=hparams,
                init_kwargs={"wandb": {"name": os.environ.get("WANDB_NAME", output_dir.name)}},
            )

    # ---- training loop ---------------------------------------------------------
    logger.info(
        f"training for {args.iters} steps from step {start_step}: {world} process(es) x batch {args.batch_size} "
        f"x accumulation {args.gradient_accumulation_steps} = effective batch {effective_batch}"
    )
    model.train()
    step, skipped, micro_skipped = start_step, 0, False
    train_seconds, timed_steps, tick = 0.0, 0, time.time()  # optimizer-step time, excluding sampling / saving
    for batch in dataloader:
        batch = {k: v.to(accelerator.device, non_blocking=True) for k, v in batch.items()}
        with accelerator.accumulate(model):
            rates = set_learning_rates(optimizer, step, args)
            with accelerator.autocast():
                losses = model(**batch)
            loss = sum(v for k, v in losses.items() if not k.startswith("log_"))
            accelerator.backward(loss)

            # Divergence guard. The -logdet term is unbounded, so one bad batch can push the
            # scales far enough that every later step bakes the damage in; dropping the update
            # leaves the weights at their last good value. All ranks must agree, so the flag is
            # reduced first; clearing the gradients also discards the rest of an accumulation cycle.
            bad = torch.zeros((), device=accelerator.device)
            if args.skip_loss_above and (not torch.isfinite(loss) or loss.detach().abs() > args.skip_loss_above):
                bad += 1
            if accelerator.reduce(bad, reduction="sum").item() > 0:
                raw_model.zero_grad(set_to_none=free_grads)
                micro_skipped = True
                skipped += 1
                logger.warning(f"[{step}] dropped a batch: loss={loss.item():.4e} (total dropped: {skipped})")
            if accelerator.sync_gradients:
                grad_norm = torch.zeros(())
                if not micro_skipped and args.max_grad_norm:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=free_grads)
                micro_skipped = False
        if not accelerator.sync_gradients:
            continue
        train_seconds, timed_steps = train_seconds + time.time() - tick, timed_steps + 1

        if step % args.log_interval == 0:
            logs = {k: v.detach().float().item() for k, v in losses.items()}
            logs.update(loss_total=loss.item(), grad_norm=float(grad_norm), lr_flow=rates["flow"], lr_vlm=rates["vlm"])
            if is_main:
                elapsed, train_seconds, timed_steps = train_seconds / timed_steps, 0.0, 0
                logs["seconds_per_step"] = elapsed
                logs["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                logger.info(
                    f"[{step}/{args.iters}] loss={logs['loss_total']:.4f} latent={logs['latent_loss']:.4f} "
                    f"logdet={logs['logdet_loss']:.4f} grad_norm={logs['grad_norm']:.2f} "
                    f"lr_flow={rates['flow']:.2e} lr_vlm={rates['vlm']:.2e} "
                    f"({elapsed:.2f}s/step, peak {logs['gpu_peak_gib']:.1f} GiB)"
                    + (f" dropped={skipped}" if skipped else "")
                )
            accelerator.log(logs, step=step)

        step += 1
        if is_main and args.sample_interval and step % args.sample_interval == 0:
            metrics = sample_metrics(raw_model, batch, normalizer, args.sample_batch)
            logger.info(f"[{step}] " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
            accelerator.log(metrics, step=step)
        if is_main and (step == args.iters or step % args.save_interval == 0):
            save_checkpoint(raw_model, processor, optimizer, norm_stats, step, output_dir, args, logger)
        if step >= args.iters:
            break
        tick = time.time()

    accelerator.end_training()
    logger.info("training finished")


if __name__ == "__main__":
    main(parse_args())
