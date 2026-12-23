#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/../.." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
out=runs/analysis
mkdir -p "$out"
cp comparison_analysis/*.py comparison_analysis/*.csv "$out/"
if [[ ${1:-} == full ]]; then
    for tag in A branch no_goal forward A5 branch5 actswm lewm lewam injepa refine; do
        python "$out/probes.py" "$tag"
    done
    for tag in A forward no_goal; do
        PYTHONPATH="$PWD/c4/forward:$PYTHONPATH" python "$out/swap.py" "$tag"
    done
    python "$out/replay.py" main
    python "$out/replay.py" refine
fi
for script in partial ranking summary breakdown figures; do
    python "$out/$script.py"
done
