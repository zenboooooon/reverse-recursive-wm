#!/usr/bin/env bash
# Ubuntu 24.04 x86-64. Run via run.sh to hold the per-checkout lock.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build data runs
build=${TORCH_BUILD:-cu128}
if [[ ! -x .venv/bin/python || ! -x .venv/bin/pip ]]; then
    "${PYTHON312:-python3.12}" -m venv .venv
fi
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2]==(3,12), "Use CPython 3.12"'
stamp=$(sha256sum requirements.txt | cut -d' ' -f1)
if [[ ! -e .venv/ready-$build-$stamp || $(cat .venv/torch-build 2>/dev/null || :) != "$build" ]]; then
    python -m pip install "torch==2.11.0+${build}" --index-url "https://download.pytorch.org/whl/$build"
    python -m pip install -r requirements.txt
    python -m pip check
    echo "$build" >.venv/torch-build
    touch ".venv/ready-$build-$stamp"
fi
if [[ ! -s data/e1m1_assets/doom1.wad || ! -s data/e1m1_assets/E1M1.wad ]]; then
    ./assets.sh
fi
python -c 'from prepare import assets; assets()'
sources=$(sha256sum dsda-0.27.5-sensors.patch uvmax_chase_build.py uvmax_chase_view.h engine.sh | sha256sum | cut -d' ' -f1)
if [[ ! -x runs/uvmax_chase/dsda-chase || ! -x data/uvmax_e1_rgbdm196/engine/dsda-doom || $(cat .build/engine-id 2>/dev/null || :) != "$sources" ]]; then
    ./engine.sh
    echo "$sources" >.build/engine-id
fi
python pretrained.py
