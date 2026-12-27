#!/usr/bin/env bash
# One command per shared-device burst. PyBoy always runs outside flock.
set -euo pipefail
cd "$(dirname "$0")/../.."
python_cmd=(uv run --no-sync python)
gpu_burst() {
    local status=0
    flock /tmp/t3-gb10-gpu.lock timeout -k 1s 44s "$@" || status=$?
    sleep 2
    return "$status"
}
gpu_stage() {
    local program=$1
    shift
    gpu_burst "${python_cmd[@]}" "tools/alphaglitch/$program.py" "$@"
}
cpu_stage() {
    local program=$1
    shift
    CUDA_VISIBLE_DEVICES='' "${python_cmd[@]}" "tools/alphaglitch/$program.py" "$@"
}
case "${1:-verify}" in
    verify)
        cpu_stage verify_phase3 recheck
        cpu_stage unguided_qd recheck
        gpu_stage verify_phase3 parity
        ;;
    search)
        # Reuse completed checkpoints. Never repeat a stage on resume.
        dir=target/alphaglitch/search/phase3
        for stage in title names save_cut reboot menu_party menu_bag door_and_oak \
                     evolve evolve_tail cuts; do
            if [[ ! -s "$dir/$stage.json" ]]; then
                gpu_stage optimize_speedrun "$stage"
            fi
        done
        for mode in clean rebooted; do
            if [[ ! -s "$dir/qd_$mode.json" ]]; then
                gpu_stage unguided_qd "$mode"
            fi
        done
        cpu_stage unguided_qd verify
        cpu_stage verify_phase3 prepare
        gpu_stage verify_phase3 parity
        cpu_stage verify_phase3 publish
        cpu_stage render_speedrun
        ;;
    tests)
        cpu_stage test_parity --suite reference
        for suite in unit parity benchmark; do
            gpu_stage test_parity --suite "$suite"
        done
        CUDA_VISIBLE_DEVICES='' "${python_cmd[@]}" -m pytest -q \
            tools/alphaglitch/test_search.py tools/alphaglitch/test_phase3.py
        ;;
    build) gpu_burst blood/build_tas.sh ;;
    gif) cpu_stage render_speedrun ;;
    *)
        echo "Usage: $0 [build|verify|search|tests|gif]" >&2
        exit 2
        ;;
esac
