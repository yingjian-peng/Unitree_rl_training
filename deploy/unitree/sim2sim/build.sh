#!/usr/bin/env bash
# Ubuntu 20.04 x86_64. All downloads and build products stay under local/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p local/pkgs
cd local

fetch_source() {
    local name=$1 commit=$2
    shift 2
    if [[ ! -d $name/.git ]]; then
        git init -q "$name"
        git -C "$name" remote add origin "https://github.com/unitreerobotics/$name.git"
        git -C "$name" fetch --depth 1 origin "$commit"
        git -C "$name" checkout --detach "$commit"
    fi
    [[ $(git -C "$name" rev-parse HEAD) == "$commit" ]] || { echo "Unexpected $name revision"; exit 1; }
    git -C "$name" sparse-checkout init --cone
    git -C "$name" sparse-checkout set "$@"
}
fetch_source unitree_mujoco 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d simulate unitree_robots/g1
if [[ ${1:-} == --scene-only ]]; then exit 0; fi
fetch_source unitree_sdk2 e4b2c08b3e03d89a43cd776f5bb0f5739c8d9b97 include lib/x86_64 thirdparty/include thirdparty/lib/x86_64

if [[ ! -f mujoco.tar.gz ]]; then
    curl -fLSs --retry 2 https://github.com/google-deepmind/mujoco/releases/download/3.3.6/mujoco-3.3.6-linux-x86_64.tar.gz -o mujoco.tar.gz
fi
echo '049204172901afad251070385a6badf46d795ebe47403d093f8469557eeeab5a  mujoco.tar.gz' | sha256sum -c -
if [[ ! -d mujoco-3.3.6 ]]; then tar -xzf mujoco.tar.gz; fi
fetch_deb() {
    local file="pkgs/$1.deb"
    if [[ ! -f "$file" ]]; then
        curl -fsSL --retry 2 "https://archive.ubuntu.com/ubuntu/pool/universe/$2" -o "$file"
    fi
    echo "$3  $file" | sha256sum -c -
    dpkg-deb -x "$file" prefix
}
fetch_deb libglfw3-dev g/glfw3/libglfw3-dev_3.3.2-1_amd64.deb 298893580ef34978d2ac77e541fd7092c0957ca45b4250dedc2a4c40a19ed4d0
fetch_deb libglfw3 g/glfw3/libglfw3_3.3.2-1_amd64.deb b555c1721b5baf756e2ace4d0daec8ea1059166a5af2661dda80af252ef32c0d
fetch_deb libfmt-dev f/fmtlib/libfmt-dev_6.1.2+ds-2_amd64.deb c31d604db47d2e9fac62844e343c7fc491eb72230fea5b604c28da18b8ef2025

cd ..
cmake -S . -B local/build -DCMAKE_BUILD_TYPE=Release -Dyaml-cpp_DIR=/usr/lib/x86_64-linux-gnu/cmake/yaml-cpp
cmake --build local/build -j3
conda run -n Isaac_Lab python prepare.py "$@"
./run.sh check
