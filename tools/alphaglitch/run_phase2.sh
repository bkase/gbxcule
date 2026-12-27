#!/usr/bin/env bash
# Reproduce from the project root. Only CUDA commands take the shared GPU lock.
set -euo pipefail
cd "$(dirname "$0")/../.."

gpu_burst() {
    local code=0
    flock /tmp/t3-gb10-gpu.lock timeout -k 2s 54s "$@" || code=$?
    sleep 2
    return "$code"
}

python_cmd=(uv run --no-sync python)
cpu_replay() {
    CUDA_VISIBLE_DEVICES='' "${python_cmd[@]}" tools/alphaglitch/verify_routes.py "$@"
}

case "${1:-search}" in
    tests)
        gpu_burst blood/build_tas.sh
        CUDA_VISIBLE_DEVICES='' "${python_cmd[@]}" tools/alphaglitch/test_parity.py --suite reference
        for suite in unit parity benchmark; do
            gpu_burst "${python_cmd[@]}" tools/alphaglitch/test_parity.py --suite "$suite"
        done
        ;;
    search|verify)
        gpu_burst blood/build_tas.sh
        if [[ ${1:-search} == search ]]; then
            for stage in title names save atlas extend reboot; do
                gpu_burst "${python_cmd[@]}" tools/alphaglitch/sweep_save_atlas.py "$stage"
            done
            for stage in walk party bag door ending evolve; do
                gpu_burst "${python_cmd[@]}" tools/alphaglitch/discover_hof.py "$stage"
            done
            cpu_replay prepare
        else
            cpu_replay recheck
        fi
        cpu_replay atlas
        gpu_burst "${python_cmd[@]}" tools/alphaglitch/verify_routes.py parity
        if [[ ${1:-search} == search ]]; then
            cpu_replay publish
        fi
        ;;
    *)
        echo "Usage: $0 [search|verify|tests]" >&2
        exit 2
        ;;
esac
