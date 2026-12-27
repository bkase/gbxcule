#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cd "$(dirname "$0")/.."
source blood/sm83_build.sh
src=blood/gbxcule_cuda/csrc
lib=blood/gbxcule_rl_native/csrc
mkdir -p "$lib" target
# The FFI package providing the state encoder also links the regular CLI archive.
[[ -f "$src/libgbxcule_cuda.a" ]] || blood/build_cuda.sh
nvcc -std=c++17 --maxrregcount=80 -O3 -arch=sm_121 -DGBXCULE_RL -Xcompiler -fPIC \
    "${sm83_flags[@]}" "$@" -c "$src/gbxcule_ppo_native.cu" -o "$lib/native.o"
ar rcs "$lib/libgbxcule_ppo_native.a" "$lib/native.o"
# Blood restricts library directories to the package. Point LLD at the
# installed CUDA SONAMEs without vendoring the large cuBLAS binaries.
for name in cudart cublas cublasLt; do
    printf 'INPUT ( /usr/local/cuda/lib64/lib%s.so )\n' "$name" > "$lib/lib$name.so"
done
blood load .
blood check
blood lint
blood build gbxcule_rl_native.main --opt 3 --lto thin -o "${GB_PPO_OUT:-target/gb-ppo}"
