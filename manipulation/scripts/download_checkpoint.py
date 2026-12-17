"""Download a checkpoint from the Hugging Face Hub and print the directory it is in.

    python scripts/download_checkpoint.py Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean     # 18.2 GB
    python scripts/download_checkpoint.py Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO          # 3.2 GB

The files go to the Hugging Face cache (``HF_HOME``), once; a second call only prints the directory. Nothing
has to be downloaded by hand: every loader and script of this repository takes these names where it takes a
checkpoint directory and does the same thing (``starflow_policy/hub.py``, which also describes ``hf://`` and
``@<revision>``). The benchmark launchers call this script, which prints nothing but the directory on stdout;
a directory given as the name is printed as an absolute path.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starflow_policy.hub import resolve_checkpoint  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="<user>/<repo>/<folder>[@<revision>], optionally with hf:// in front; or a directory")
    args = parser.parse_args()
    try:
        directory = resolve_checkpoint(args.checkpoint)
    except (FileNotFoundError, ValueError) as error:
        print(f"download_checkpoint: {error}", file=sys.stderr)
        return 1
    print(directory.absolute())
    return 0


if __name__ == "__main__":
    sys.exit(main())
