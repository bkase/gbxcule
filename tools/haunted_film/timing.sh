#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=target/film
export PATH="$HOME/.blood/bin:$PATH"
mkdir -p "$d/show"
if ! test -d "$d/blood-src/pkg/motion"; then
    git clone --no-checkout https://github.com/anomalyco/blood "$d/blood-src"
    git -C "$d/blood-src" checkout 930cf6e92884158eed7d73ade0bedb41c7d74243
fi
cp -R "$d/blood-src/pkg/motion" tools/haunted_film/cut "$d/show/"
cd "$d/show"
echo 'Workspace { members: ["motion", "cut"], toolchain: "0.0.22" }' >workspace.blood
blood test cut
blood check
blood lint cut
blood build cut.main -o timeline
./timeline >../times.txt
