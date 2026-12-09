#!/usr/bin/env bash
# Build a starVLA tree with QwenTarFlow: the pinned upstream commit + the new files + the patch.
# Usage: bash install.sh [TARGET_DIR] (default: ./starVLA-work)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TARGET=${1:-starVLA-work}
COMMIT=13d8ad43eb4128554c57227507055ecf9c3a62a2

git clone https://github.com/starVLA/starVLA.git "$TARGET"
cd "$TARGET"
git checkout -q "$COMMIT"
cp -r "$HERE/starVLA/." .                      # QwenTarFlow, the flow head, examples/TarFlow (configs, norm stats, tools)
git apply "$HERE/patches/starVLA.patch"
# Replace the upstream machine-specific checkout default without shipping it in the patch.
EVAL_SCRIPT=examples/simBenchmarks/Robotwin/eval_files/eval.sh
sed -i.bak 's|^ROBOTWIN_PATH=.*|: "${ROBOTWIN_PATH:?Set ROBOTWIN_PATH to the absolute path of the RoboTwin checkout}"|' "$EVAL_SCRIPT"
rm -- "$EVAL_SCRIPT.bak"
echo "starVLA @ ${COMMIT:0:7} + QwenTarFlow ready in $TARGET"
