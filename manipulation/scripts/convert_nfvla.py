"""Convert an nfvla ``context_nf`` checkpoint into a checkpoint directory of this repository.

    python scripts/convert_nfvla.py Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO runs/context_libero/ckpt-200000
    python scripts/convert_nfvla.py <nfvla run>/ckpt-200000 runs/context_libero/ckpt-200000 --norm_stats norm_stats/libero.json

The source is a directory nfvla wrote, which needs ``--norm_stats``, or a checkpoint on the Hugging Face Hub
(``starflow_policy/hub.py``); the LIBERO checkpoint there holds its statistics as ``norm_stats.json``.

The result holds the weights under this repository's names, the model and VLM configs, the normalisation
statistics and the tokenizer: ``ContextPolicy.from_checkpoint(<output>)`` then needs neither nfvla nor the
Hugging Face hub. The load is strict (``ContextStarFlowPolicy.from_nfvla_checkpoint``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starflow_policy.context_model import NFVLA_DROPPED, ContextStarFlowPolicy  # noqa: E402
from starflow_policy.context_policy import TOKENIZER_DIR  # noqa: E402
from starflow_policy.context_processor import ContextProcessor  # noqa: E402
from starflow_policy.hub import resolve_checkpoint  # noqa: E402
from starflow_policy.model import NORM_STATS_NAME  # noqa: E402
from starflow_policy.normalize import ZScoreNormalizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="nfvla checkpoint (config.json + model.safetensors): a directory, or <user>/<repo>/<folder> on the Hugging Face Hub")
    parser.add_argument("output", help="directory to write")
    parser.add_argument("--norm_stats", default=None,
                        help=f"the normalisation statistics the run was trained with; default: {NORM_STATS_NAME} in the checkpoint")
    args = parser.parse_args()

    source, output = resolve_checkpoint(args.checkpoint), Path(args.output)
    if args.norm_stats is None:
        args.norm_stats = source / NORM_STATS_NAME
        if not args.norm_stats.is_file():
            raise SystemExit(f"{source} holds no {NORM_STATS_NAME}: pass --norm_stats <the JSON the run was trained with>")
    model = ContextStarFlowPolicy.from_nfvla_checkpoint(source)
    normalizer = ZScoreNormalizer.load(args.norm_stats)
    config = model.config
    if (normalizer.action_dim, normalizer.state_dim) != (config.action_dim, config.proprio_dim):
        raise SystemExit(
            f"{args.norm_stats} is for {normalizer.action_dim}-D actions and a {normalizer.state_dim}-D state; "
            f"the checkpoint has {config.action_dim} and {config.proprio_dim}"
        )
    model.save_checkpoint(output, norm_stats=normalizer.stats)
    ContextProcessor.from_pretrained(config.vlm_path, config.max_text_tokens).save_pretrained(output / TOKENIZER_DIR)
    if (source / "state.json").is_file():
        shutil.copy(source / "state.json", output / "state.json")
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{source} -> {output}: {parameters / 1e6:.1f} M parameters, left out {list(NFVLA_DROPPED)}")


if __name__ == "__main__":
    main()
