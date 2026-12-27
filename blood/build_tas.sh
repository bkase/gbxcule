#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
cd "$(dirname "$0")/gbxcule_cuda/csrc"
nvcc -std=c++17 -O3 -arch=sm_121 --shared -Xcompiler -fPIC "$@" \
    gbxcule_tas.cu -o libgbxcule_tas.so.tmp
mv libgbxcule_tas.so.tmp libgbxcule_tas.so
