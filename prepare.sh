#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=${1:-pairs}
: "${SCANNET_ROOT:?Set SCANNET_ROOT to the official extracted test directory}"
: "${GSA_ROOT:?Set GSA_ROOT to the extracted objaverse directory}"
mkdir -p "$out"
for scene in lego robot; do
    python -m experiments.data.build_independent_benchmark --source "inputs/${scene}_source/point_cloud.ply" \
        --target "inputs/${scene}_target/point_cloud.ply" --scene "${scene}_independent" \
        --out "$out/independent" --overlaps 1 --seeds 11 23 37 51 79 97 113 131 149 167
done
python -m experiments.data.build_benchmark --config configs/default.yaml --out "$out/stress"
python -m experiments.data.build_gsa --root "$GSA_ROOT" --out "$out/gsa"
python -m experiments.data.build_scannet_official_benchmark --root "$SCANNET_ROOT" --out "$out/scannet"
