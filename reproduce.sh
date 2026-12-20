#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
data=${1:?Usage: ./reproduce.sh PAIRS_DIRECTORY NEW_OUTPUT_DIRECTORY}
out=${2:?Choose a new output directory}
workers=${WORKERS:-1}
ref=${3:-reference_linux}
case "$ref" in
  reference|reference_linux) ;;
  *) echo "Choose reference or reference_linux" >&2; exit 2;;
esac
mkdir -p "$out"
python -m experiments.data.input_digest "$data" "$out/inputs.csv"
if ! diff -q --strip-trailing-cr "$ref/inputs.csv" "$out/inputs.csv" >/dev/null; then
    echo "Input fingerprints differ from $ref. Results may diverge. See docs/EXPERIMENTS.md." >&2
fi
for suite in independent stress gsa scannet sensitivity; do
    input=$suite
    if [[ "$suite" == sensitivity ]]; then input=stress; fi
    python -m experiments.benchmarks.run_suite "$suite" "$data/$input" "$out/$suite.csv" --workers "$workers"
done
python -m experiments.benchmarks.density "$data/independent" "$out/density.csv"
python -m experiments.analysis.check "$out" --reference "$ref"
