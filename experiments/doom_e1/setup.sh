#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
"${PYTHON312:-python3.12}" -m venv .venv
P=.venv/bin/python
"$P" -m pip install numpy==2.5.5
"$P" verify.py
if [[ ${1:-} == offline ]]; then exit 0; fi
"$P" -m pip install torch==2.11.0 --index-url "https://download.pytorch.org/whl/${TORCH_BUILD:-cu128}"
"$P" -m pip install -r requirements.txt
source .venv/bin/activate
if [[ ! -s data/e1m1_assets/doom1.wad || ! -s data/e1m1_assets/E1M1.wad ]]; then
    ./assets.sh
fi
./engine.sh
python prepare.py replay
python verify.py --replay selected
