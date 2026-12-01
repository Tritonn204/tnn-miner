#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <TNN_VERSION> <artifact.tar.gz>" >&2
  exit 2
fi

cmake_bin="${TNN_CMAKE_BIN:-cmake}"
if ! command -v "$cmake_bin" >/dev/null 2>&1; then
  echo "ERROR: CMake executable '$cmake_bin' was not found." >&2
  exit 1
fi

for tool in patchelf; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: '$tool' is required on the native Linux runner." >&2
    exit 1
  fi
done

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir="$repo_root/hip-build/linux/orochi"
artifact="$2"
if [[ "$artifact" != /* ]]; then
  artifact="$repo_root/$artifact"
fi

package_dir=$(mktemp -d)
trap 'rm -rf -- "$package_dir"' EXIT

mkdir -p "$build_dir"
"$cmake_bin" --version
"$cmake_bin" -S "$repo_root" -B "$build_dir" \
  -DWITH_OROCHI=ON \
  -DWITH_HIP=OFF \
  "-DTNN_VERSION=$1"
"$cmake_bin" --build "$build_dir" --parallel "$(nproc)"

if [[ ! -x "$build_dir/tnn-miner" ]]; then
  echo "ERROR: expected build output '$build_dir/tnn-miner' was not created." >&2
  exit 1
fi

libs_dir="$package_dir/libs"
mkdir -p "$libs_dir" "$package_dir/tunes"
cp "$build_dir/tnn-miner" "$package_dir/"
cp -a "$build_dir/tunes/." "$package_dir/tunes/"
lib_dirs=()
for dir in \
  /opt/rocm/lib \
  /opt/rocm/lib64 \
  /usr/lib/x86_64-linux-gnu \
  /usr/local/cuda/lib64 \
  /usr/local/cuda/targets/x86_64-linux/lib \
  /usr/local/cuda-*/lib64 \
  /usr/local/cuda-*/targets/x86_64-linux/lib; do
  [[ -d "$dir" ]] && lib_dirs+=("$dir")
done

runtime_libs=(
  libamdhip64.so
  libhiprtc.so
  libamd_comgr.so
  libhsa-runtime64.so
  librocm_smi64.so
  librocprofiler-register.so
  libdrm.so
  libdrm_amdgpu.so
  libcudart.so
  libnvrtc.so
  libnvrtc-builtins.so
)

for lib in "${runtime_libs[@]}"; do
  for dir in "${lib_dirs[@]}"; do
    while IFS= read -r -d '' source; do
      cp -P "$source" "$libs_dir/"
      if [[ -L "$source" ]]; then
        resolved=$(readlink -f "$source")
        [[ -f "$resolved" ]] && cp -P "$resolved" "$libs_dir/"
      fi
    done < <(find "$dir" -maxdepth 1 \( -type f -o -type l \) -name "${lib}*" -print0)
  done
done

for lib in libcudart.so libnvrtc.so; do
  if ! find "$libs_dir" -maxdepth 1 \( -name "$lib" -o -name "$lib.*" \) -print -quit | grep -q .; then
    echo "ERROR: $lib is missing; install CUDA runtime/NVRTC libraries on the native runner." >&2
    exit 1
  fi
done

while IFS= read -r -d '' lib; do
  patchelf --set-rpath '$ORIGIN' "$lib"
done < <(find "$libs_dir" -maxdepth 1 -type f -name '*.so*' -print0)

tar_items=(tnn-miner tunes)
if find "$libs_dir" -maxdepth 1 -type f -print -quit | grep -q .; then
  tar_items+=(libs)
fi
tar -czf "$artifact" -C "$package_dir" "${tar_items[@]}"
