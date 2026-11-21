#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

for arg in "$@"; do
    if [[ $arg == --help || $arg == -h ]]; then
        exec "${PYTHON312:-python3.12}" run_196x512.py --help
    fi
done
# Options on their own apply to the full experiment.
if [[ $# == 0 || $1 == -* ]]; then
    set -- all "$@"
fi
case $1 in
    all|collect|evaluate) ./scripts/setup.sh ;;
    prepare|train|validate) ./scripts/setup.sh --env-only ;;
    *) exec "${PYTHON312:-python3.12}" run_196x512.py "$@" ;;
esac
export STK_GAME_PYTHON="${STK_GAME_PYTHON:-$PWD/.game-env/bin/python}"
XDG_CACHE_HOME=$(realpath -m "${STK_CACHE_HOME:-$PWD/.assets}")
export XDG_CACHE_HOME
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec .venv/bin/python -u run_196x512.py "$@"
