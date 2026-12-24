#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cd "$(dirname "$0")/gbxcule_cuda/csrc"
nvcc -std=c++17 --maxrregcount="${GBXCULE_REGISTERS:-112}" -O3 -arch=sm_121 -Xcompiler -fPIC -Xptxas=-v "$@" \
    -c gbxcule_cuda.cu -o gbxcule_cuda.o
ar rcs libgbxcule_cuda.a gbxcule_cuda.o
# Blood 0.0.21 restricts lib_dirs to the package. The loader resolves the
# SONAME via the system CUDA installation at runtime.
cp -L /usr/local/cuda/lib64/libcudart.so libcudart.so
