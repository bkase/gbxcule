#!/usr/bin/env bash
# Build separately, then run from the repository root. Each shape starts
# a fresh process. Both hosts yield the inherited lock during long rollouts.
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=1 GBXCULE_SKIP_WARP_WARMUP=1 GB_PPO_GUARD=1
control=(uv run --no-sync python tools/bench_native_ppo.py)
native=(target/gb-ppo --weights target/ppo_weights.bin)

run_ppo() {
    flock /tmp/t3-gb10-gpu.lock bash -c '
        export GB_PPO_START_NS=$(date +%s%N)
        exec "$@"
    ' -- "$@"
}

verify_batch() {
    local prefix=$1
    shift
    run_ppo "${control[@]}" reference "$@"
    run_ppo "${native[@]}" --fixture "target/${prefix}_batch.bin" --dump "target/${prefix}_native.bin"
    CUDA_VISIBLE_DEVICES="" "${control[@]}" compare "$@"
}

trace_ppo() {
    local output="target/$1-profile"
    shift
    run_ppo env GB_PPO_PROFILE=1 nsys profile --force-overwrite=true --trace=cuda,nvtx \
        --cuda-memory-usage=true --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
        -o "$output" "$@"
    nsys export --force-overwrite=true --type sqlite --output "$output.sqlite" "$output.nsys-rep"
    sqlite3 "$output.sqlite" < blood/gbxcule_rl_native/profile.sql
}

if [[ ${1:-} != torch ]]; then
    # The benchmark pins NVIDIA's BLAS libraries to the control's version.
    export LD_LIBRARY_PATH="$PWD/target/cublas-13.0${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ ! -f target/cublas-13.0/libcublasLt.so.13 ]]; then
        echo 'Run tools/bench_native_ppo.py prepare first' >&2
        exit 2
    fi
fi

case "${1:-}" in
    torch) command_line=("${control[@]}" control)
           diverged=(--diverged) ;;
    native) command_line=("${native[@]}")
            diverged=(--snapshot target/ppo_diverged.bin) ;;
    verify)
        verify_batch ppo
        verify_batch ppo_live --live
        exit ;;
    trace)
        trace_ppo native target/gb-ppo --max-steps 3
        trace_ppo torch "${control[@]}" control
        exit ;;
    *) echo 'Expected torch, native, verify or trace' >&2; exit 2 ;;
esac
case "${2:-all}" in
    live|isolated|all) ;;
    *) echo 'Expected live, isolated or all' >&2; exit 2 ;;
esac
for n in ${ENVS:-1024 4096 16384 32768}; do
    common=("${command_line[@]}" --num-envs "$n")
    if [[ ${2:-all} != isolated ]]; then
        segment=1
        if (( n <= 4096 )); then segment=4; fi
        run_ppo "${common[@]}" --segment-steps "$segment"
        run_ppo "${common[@]}" --segment-steps "$segment" "${diverged[@]}"
    fi
    if [[ ${2:-all} != live ]]; then
        for t in 16 32; do
            run_ppo "${common[@]}" --isolated --steps "$t" --warmup 1 --iterations 3
        done
    fi
done
