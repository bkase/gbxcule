#!/usr/bin/env bash
# Offline builds. Leave the shared source tree and Wave 1 executables alone.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
mkdir -p target
root=$PWD
work=$(mktemp -d "$root/target/haunted_wave2_build.XXXXXX")
trap 'rm -rf "$work"' EXIT
cp -r workspace.blood blood "$work"
cd "$work"
blood/build_rl.sh
mv blood/gbxcule_cuda/csrc/libgbxcule_rl.so ../haunted_wave2_rl.so
mkdir select.cpu
mv workspace.blood blood select.cpu/
cd select.cpu
"$root"/.venv/bin/python "$root"/tools/haunted_wave1/instrument.py
blood/build_cuda.sh
blood load .
blood build gbxcule_cli.main --opt 3 --lto thin -o "$root"/target/haunted_wave2_cpu
