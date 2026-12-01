#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <TNN_VERSION> <artifact.tar.gz>" >&2
  exit 2
fi

cmake_bin="${TNN_CMAKE_BIN:-cmake}"
for tool in "$cmake_bin" clang-20 clang++-20 aarch64-linux-gnu-gcc aarch64-linux-gnu-g++ aarch64-linux-gnu-readelf qemu-aarch64; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' was not found. Run scripts/prereqs_aarch64_cross.sh on the runner." >&2
    exit 1
  fi
done

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir="$repo_root/hip-build/linux/aarch64-cross"
artifact="$2"
if [[ "$artifact" != /* ]]; then
  artifact="$repo_root/$artifact"
fi

package_dir=$(mktemp -d)
trap 'rm -rf -- "$package_dir"' EXIT

mkdir -p "$build_dir"
CPU_ARCHTARGET=armv8-a+crypto "$cmake_bin" \
  -S "$repo_root" \
  -B "$build_dir" \
  -DCMAKE_TOOLCHAIN_FILE="$repo_root/cmake/toolchains/aarch64-linux-gnu.cmake" \
  -DUSE_CPM_BOOST=ON \
  -DWITH_HIP=OFF \
  "-DTNN_VERSION=$1"
"$cmake_bin" --build "$build_dir" --parallel "$(nproc)"

output_dir="$build_dir"
if [[ -x "$build_dir/bin/tnn-miner-cpu" ]]; then
  output_dir="$build_dir/bin"
elif [[ ! -x "$build_dir/tnn-miner-cpu" ]]; then
  echo "ERROR: expected tnn-miner-cpu in '$build_dir' or '$build_dir/bin'." >&2
  exit 1
fi

if ! aarch64-linux-gnu-readelf -h "$output_dir/tnn-miner-cpu" | grep -q 'Machine:.*AArch64'; then
  echo "ERROR: the built executable is not an AArch64 ELF binary." >&2
  exit 1
fi

cp "$output_dir/tnn-miner-cpu" "$package_dir/"
mkdir -p "$package_dir/tunes"
if [[ -d "$output_dir/tunes" ]]; then
  cp -a "$output_dir/tunes/." "$package_dir/tunes/"
elif [[ -d "$build_dir/tunes" ]]; then
  cp -a "$build_dir/tunes/." "$package_dir/tunes/"
fi

tar -czf "$artifact" -C "$package_dir" tnn-miner-cpu tunes
