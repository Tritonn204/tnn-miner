#!/usr/bin/env bash
set -euo pipefail

if [[ $(id -u) -eq 0 ]]; then
  SUDO=
else
  SUDO=sudo
fi

if ! dpkg --print-foreign-architectures | grep -qx arm64; then
  $SUDO dpkg --add-architecture arm64
fi

LLVM_VER=20
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg lsb-release software-properties-common
curl -fsSL https://apt.llvm.org/llvm.sh -o /tmp/llvm.sh
chmod +x /tmp/llvm.sh
$SUDO /tmp/llvm.sh "$LLVM_VER"
rm -f /tmp/llvm.sh

$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  gcc-aarch64-linux-gnu \
  g++-aarch64-linux-gnu \
  binutils-aarch64-linux-gnu \
  clang-20 \
  clang++-20 \
  lld-20 \
  qemu-user \
  libc6-dev:arm64 \
  libssl-dev:arm64 \
  libudns-dev:arm64 \
  libnuma-dev:arm64 \
  libsodium-dev:arm64

$SUDO update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 200 \
  --slave /usr/bin/clang++ clang++ /usr/bin/clang++-20
$SUDO update-alternatives --set clang /usr/bin/clang-20
