#!/usr/bin/env bash
# Build in a private scratch workspace, including the bus tripwires.
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")/../.."
root=$PWD
mkdir -p target
work=$(mktemp -d "$root/target/select.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp -r blood workspace.blood "$work/"
cd "$work"
if [[ ! -f ../haunted_wave2_rl.so || "${1:-}" == --rebuild ]]; then
    blood/build_rl.sh
    mv blood/gbxcule_cuda/csrc/libgbxcule_rl.so ../haunted_wave2_rl.so
fi
PYTHONPATH="$root" "$root/.venv/bin/python" -m tools.haunted_neural_rl.guard
blood/build_cuda.sh
blood load .
blood build gbxcule_cli.main --opt 3 --lto thin -o "$root/target/neural_cpu"
