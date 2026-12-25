#!/usr/bin/env bash
# All persistent state (except optional systemd units) is in this checkout.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE DSDA_SENSOR_FILE
d=runs/axes_tps_a256
mkdir -p "$d"
case ${1:-help} in
    status|stop) exec ./service.sh "$1" ;;
    help|--help|-h) echo 'Usage: ./run.sh {setup|smoke|commands|prepare|all|train|foreground|status|stop}'; exit 0 ;;
    setup|smoke|commands|prepare|all|train|foreground) ;;
    *) echo 'Unknown stage. See ./run.sh help' >&2; exit 2 ;;
esac
exec 9>"$d/pipeline.lock"
flock -n 9 || { echo 'This checkout is busy.' >&2; exit 1; }
if [[ -s "$d/a64/done.json" ]]; then cat "$d/a64/done.json"; exit 0; fi
if [[ -e "$d/a64/lock" ]] && ! flock -n "$d/a64/lock" true; then
    echo 'Training is already active.' >&2; exit 1
fi
sha256sum -c inputs/SHA256SUMS --quiet
stage=$1
if [[ $stage == all && -s $d/ready.json ]]; then stage=train; fi
if [[ $stage != train && $stage != foreground ]]; then
    ./setup.sh
    if [[ $stage == setup ]]; then exit 0; fi
    source .venv/bin/activate
    if [[ $stage == smoke ]]; then python -u verify.py smoke; exit 0; fi
    args=()
    if [[ -n ${DSDA_CACHE:-} ]]; then args+=(--cache "$DSDA_CACHE"); fi
    python -u prepare.py "${args[@]}"
    python -u verify.py commands
    if [[ $stage == commands ]]; then exit 0; fi
    python -u axes_tps_render.py max "${RENDER_WORKERS:-4}"
    python -u axes_tps_render.py extra "${RENDER_WORKERS:-4}"
    python -u axes_tps_forks.py "${BRANCH_WORKERS:-3}"
    python -u verify.py full
    if [[ $stage == prepare ]]; then exit 0; fi
fi
if [[ ! -s $d/ready.json || ! -x .venv/bin/python ]]; then
    echo 'Run ./run.sh prepare before training.' >&2
    exit 1
fi
.venv/bin/python -c 'from train import preflight; preflight()'
if [[ $stage == foreground || -n ${SLURM_JOB_ID:-} ]]; then
    exec .venv/bin/python -u watch.py foreground
fi
exec ./service.sh start
