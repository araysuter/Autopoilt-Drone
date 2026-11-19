#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 || "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    printf 'Usage on Apple Silicon: bash %s BUILD_DIRECTORY\n' "$0" >&2
    exit 2
fi

bridge_source="$(cd "$(dirname "$0")" && pwd -P)"
micromamba="${MICROMAMBA:-micromamba}"
micromamba="$(command -v "$micromamba")"
micromamba="$(cd "$(dirname "$micromamba")" && pwd -P)/$(basename "$micromamba")"
mkdir -p "$1"
cd "$1"
root="$(pwd -P)"
deps="$root/deps"
export MAMBA_ROOT_PREFIX="$root/mmroot"
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-6}"

if [[ ! -f "$deps/conda-meta/history" ]]; then
    "$micromamba" create --no-rc --yes --prefix "$deps" --file "$bridge_source/conda-osx-arm64.lock"
fi

stella_revision=e445b5452535e781fdf6777ec33a06f5f8f5e416
g2o_revision=e8df2004e07ea8f5b8e6a8b9f2dc067b45b45036
if [[ ! -d source/.git ]]; then
    git init source
    git -C source remote add origin https://github.com/stella-cv/stella_vslam.git
    git -C source fetch --depth 1 origin "$stella_revision"
    git -C source checkout --detach FETCH_HEAD
fi
if [[ ! -d g2o/.git ]]; then
    git clone --depth 1 --branch 20230223_git https://github.com/RainerKuemmerle/g2o.git g2o
fi
if [[ "$(git -C source rev-parse HEAD)" != "$stella_revision" || "$(git -C g2o rev-parse HEAD)" != "$g2o_revision" ]]; then
    printf 'Stella or g2o checkout does not match its pinned revision.\n' >&2
    exit 1
fi
git -C source submodule update --init --recursive
yaml_patch="$bridge_source/stella-yaml-cpp.patch"
if git -C source apply --check "$yaml_patch"; then
    git -C source apply "$yaml_patch"
else
    git -C source apply --reverse --check "$yaml_patch"
fi

vocab_commit=708407ae4cd59219b996eda7ed1f4562c7ae106a
vocab_sha=310cdf3581b5dd5becfabd75823606e315b1f049f70e51fa23be05021dc4b107
if [[ ! -f orb_vocab.fbow ]]; then
    curl --fail --location --silent --show-error --connect-timeout 15 --max-time 180 \
        "https://raw.githubusercontent.com/stella-cv/FBoW_orb_vocab/$vocab_commit/orb_vocab.fbow" \
        --output orb_vocab.fbow.part
    printf '%s  %s\n' "$vocab_sha" orb_vocab.fbow.part | shasum -a 256 --check
    mv orb_vocab.fbow.part orb_vocab.fbow
fi
printf '%s  %s\n' "$vocab_sha" orb_vocab.fbow | shasum -a 256 --check

export PATH="$deps/bin:$PATH"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64
        -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 "-DCMAKE_PREFIX_PATH=$deps"
        "-DCMAKE_INSTALL_PREFIX=$deps" "-DCMAKE_INSTALL_RPATH=$deps/lib"
        "-DCMAKE_BUILD_RPATH=$deps/lib")
openmp=("-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp" -DOpenMP_CXX_LIB_NAMES=omp
        "-DOpenMP_omp_LIBRARY=$deps/lib/libomp.dylib" "-DOpenMP_CXX_INCLUDE_DIR=$deps/include")
cxsparse=("-DCXSPARSE_INCLUDE_DIR=$deps/include/suitesparse" "-DCXSPARSE_LIBRARY=$deps/lib/libcxsparse.dylib")

cmake -S g2o -B build-g2o "${common[@]}" \
    -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF -DG2O_USE_OPENGL=OFF -DG2O_USE_CHOLMOD=OFF \
    -DG2O_BUILD_SLAM2D_TYPES=OFF -DG2O_BUILD_SLAM3D_ADDON_TYPES=OFF -DG2O_BUILD_ICP_TYPES=OFF \
    -DDO_SSE_AUTODETECT=OFF "-DCSPARSE_INCLUDE_DIR=$deps/include/suitesparse" "-DCSPARSE_LIBRARY=$deps/lib/libcxsparse.dylib"
cmake --build build-g2o
cmake --install build-g2o

cmake -S source -B build-stella "${common[@]}" "${openmp[@]}" "${cxsparse[@]}" \
    "-DOpenMP_C_FLAGS=-Xpreprocessor -fopenmp" -DOpenMP_C_LIB_NAMES=omp "-DOpenMP_C_INCLUDE_DIR=$deps/include" \
    -DUSE_ARUCO=OFF -DUSE_MMX=OFF -DUSE_SSE=OFF -DUSE_SSE2=OFF -DUSE_SSE3=OFF -DUSE_SSE4=OFF -DUSE_AVX=OFF
cmake --build build-stella
cmake --install build-stella

cmake -S "$bridge_source" -B build-bridge "${common[@]}" "${openmp[@]}" "${cxsparse[@]}"
cmake --build build-bridge
file build-bridge/drone-stella-bridge
printf 'export STELLA_SLAM_BRIDGE=%q\nexport STELLA_SLAM_VOCABULARY=%q\nexport OMP_NUM_THREADS=2\n' \
    "$root/build-bridge/drone-stella-bridge" "$root/orb_vocab.fbow"
