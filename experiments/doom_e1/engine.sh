#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build
if [[ ! -f .build/v0.27.5 ]]; then
    python -c 'import urllib.request as u; u.urlretrieve("https://codeload.github.com/kraflab/dsda-doom/tar.gz/refs/tags/v0.27.5",".build/archive.tmp")'
    mv .build/archive.tmp .build/v0.27.5
fi
echo '5e01be417033e1abf708bb22509d4d910b158a159a2790c4d5b46690daba67f0  .build/v0.27.5' | sha256sum -c -
src=.build/dsda-doom-0.27.5
if [[ ! -e "$src/.patched" ]]; then
    tar -xzf .build/v0.27.5 -C .build
    patch -d .build -p0 < dsda-0.27.5-sensors.patch
    touch "$src/.patched"
fi
cmake -S "$src/prboom2" -B .build/build -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_FIND_PACKAGE_PREFER_CONFIG=OFF -DENABLE_LTO=OFF -DWITH_DUMB=OFF \
  -DWITH_IMAGE=OFF -DWITH_PORTMIDI=OFF -DWITH_MAD=OFF -DWITH_FLUIDSYNTH=OFF -DWITH_VORBISFILE=OFF
cmake --build .build/build --parallel "${JOBS:-4}"
bank=data/uvmax_e1_rgbdm196/engine
endpoint=runs/uvmax_idm4_s17/endpoint
res=data/dsda_human_multimap/tools/usr/share/dsda-doom
mkdir -p "$bank" "$endpoint" "$res"
cp .build/build/dsda-doom{,.wad} "$bank/"
cp .build/build/dsda-doom.wad "$res/"
python uvmax_build_endpoint_probe.py .build/build "$endpoint/dsda-batch"
cp "$endpoint/dsda-batch" "$endpoint/dsda-probe"
