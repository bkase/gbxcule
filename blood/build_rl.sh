#!/usr/bin/env bash
# Standalone PyTorch bridge. No libtorch, Python headers or changes to the CLI build.
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cd "$(dirname "$0")/.."
source blood/sm83_build.sh
cd blood/gbxcule_cuda/csrc
nvcc -std=c++17 -O3 -arch=sm_121 --maxrregcount="${GBXCULE_REGISTERS:-80}" \
    -DGBXCULE_RL -Xcompiler -fPIC --shared --cudart shared "${sm83_flags[@]}" "$@" \
    gbxcule_cuda.cu gbxcule_rl.cu gbxcule_dyna.cu gbxcule_kanto.cu gbxcule_haunted.cu -o libgbxcule_rl.so.tmp
mv libgbxcule_rl.so.tmp libgbxcule_rl.so
