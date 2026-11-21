#!/usr/bin/env bash
# Install into this checkout and initialize the STK cache before collecting in parallel.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin=${PYTHON312:-python3.12}

if ! command -v "$python_bin" >/dev/null; then
    echo "Install CPython 3.12 with venv support, or set PYTHON312 to its executable." >&2
    exit 1
fi
"$python_bin" -I -c '
import os, platform, sys
if sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython" or platform.system() != "Linux" or platform.machine() != "x86_64":
    sys.exit("The pinned wheels require Linux x86_64 and CPython 3.12.")
if tuple(map(int, os.confstr("CS_GNU_LIBC_VERSION").split()[1].split("."))) < (2, 34):
    sys.exit("The pinned PySuperTuxKart2 wheel requires glibc 2.34 or newer.")
'

# A second launch waits for any installation in this checkout to complete.
exec 9<.
flock 9

install_environment() {
    local directory=$1 requirements=$2 fingerprint
    fingerprint=$(sha256sum "$requirements")
    if [[ -x $directory/bin/python && -f $directory/.installed-requirements ]] &&
        [[ $(<"$directory/.installed-requirements") == "$fingerprint" ]]; then
        return
    fi
    "$python_bin" -m venv "$directory"
    "$directory/bin/python" -m pip --disable-pip-version-check install --only-binary=:all: -r "$requirements"
    "$directory/bin/python" -m pip check
    echo "$fingerprint" > "$directory/.installed-requirements"
}

install_environment .venv requirements/train.txt
install_environment .game-env requirements/game.txt
if [[ ${1:-} == --env-only ]]; then
    exit 0
fi
XDG_CACHE_HOME=$(realpath -m "${STK_CACHE_HOME:-$PWD/.assets}")
export XDG_CACHE_HOME
mkdir -p -- "$XDG_CACHE_HOME"
.game-env/bin/python -c '
from ctypes import CDLL
try:
    CDLL("libEGL.so.1")
except OSError as error:
    raise SystemExit(f"Headless STK needs Mesa EGL and a software DRI driver: {error}")
import pystk2
'
.game-env/bin/python scripts/prepare_assets.py
