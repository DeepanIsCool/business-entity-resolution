#!/bin/bash
# Make the saved run again: made-up data, the whole small pipeline, then the export into web/public/trace.
# Needs a Python 3.12 with amazon/requirements-smoke.txt installed: PYTHON=../amazon/.venv/bin/python scripts/trace.sh
set -euo pipefail
cd "$(dirname "$0")/../../amazon"
PYTHON=${PYTHON:-python}
out=${1:-../web/public/trace}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
settings=(--set runtime.n_jobs=2 --set "paths.data_dir=$tmp/data" --set "paths.work_dir=$tmp/work" --set "paths.output_dir=$tmp/output")
"$PYTHON" src/tools/make_synthetic_dataset.py --out "$tmp/data"
"$PYTHON" src/run.py all --config config_mini.yaml "${settings[@]}"
"$PYTHON" src/tools/export_trace.py "${settings[@]}" --out "$out"
