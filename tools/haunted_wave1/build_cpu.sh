#!/usr/bin/env bash
# Blood's trace codec has no SELECT key. The test build extends the input
# alphabet and snapshots telemetry at the return from Joypad.
set -euo pipefail
export PATH="$HOME/.blood/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
cd "$(dirname "$0")/../.."
mkdir -p target
dir=$(mktemp -d "$PWD/target/select.XXXXXX")
trap 'rm -rf "$dir"' EXIT
cp -r workspace.blood blood "$dir"
(
    cd "$dir"
    ../../.venv/bin/python ../../tools/haunted_wave1/instrument.py
    blood/build_cuda.sh
    blood load .
    blood build gbxcule_cli.main --opt 3 --lto thin -o ../gbxcule-select
)
