#!/bin/bash
# Build in a dedicated checkout and dependency prefix.
set -euo pipefail
work=${1:?Usage: build.sh WORK_DIRECTORY DEPENDENCY_PREFIX}
prefix=${2:?Missing dependency prefix}
here=$(cd "$(dirname "$0")" && pwd)
rev=93adc241390d13e99232652cf05cbe18a93c7bea
mkdir -p "$work"
if [[ ! -d "$work/src/.git" ]]; then
  git clone --depth 1 --branch v2.7 https://github.com/rpng/open_vins "$work/src"
fi
[[ $(git -C "$work/src" rev-parse HEAD) == "$rev" ]]
# Standalone v2.7 CMake config assumes GCC and C++14. Keep source checkout pristine.
mkdir -p "$work/patched"
for pkg in ov_core ov_init ov_msckf; do
  mkdir -p "$work/patched/$pkg"
  ln -sfn "$work/src/$pkg/src" "$work/patched/$pkg/src"
done
ln -sfn "$work/src/ov_msckf/cmake" "$work/patched/ov_msckf/cmake"
sed -e 's/ -fsee / /' -e 's/ -g3 / /' -e 's/CMAKE_CXX_STANDARD 14/CMAKE_CXX_STANDARD 17/' "$work/src/ov_msckf/CMakeLists.txt" > "$work/patched/ov_msckf/CMakeLists.txt"
cat >> "$work/patched/ov_msckf/CMakeLists.txt" <<'CMAKE'
add_executable(replay replay.cpp)
target_link_libraries(replay ov_msckf_lib ${thirdparty_libraries})
CMAKE
ln -sfn "$here/replay.cpp" "$work/patched/ov_msckf/replay.cpp"
export PATH="$prefix/bin:$PATH"
cmake -DSuiteSparse_Config_INCLUDE_DIR="$prefix/include" -G Ninja -S "$work/patched/ov_msckf" -B "$work/build" -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Release -DENABLE_ROS=OFF -DENABLE_ARUCO_TAGS=OFF
cmake --build "$work/build" --target replay --parallel 3
