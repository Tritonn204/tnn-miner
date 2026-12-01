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
  libudns-dev:amd64 \
  libudns0:arm64 \
  libnuma-dev:arm64 \
  libsodium-dev:arm64

udns_tmp=$(mktemp -d)
trap 'rm -rf -- "$udns_tmp"' EXIT
(
  cd "$udns_tmp"
  apt-get download libudns-dev:arm64
)
dpkg-deb -x "$udns_tmp"/libudns-dev_*_arm64.deb "$udns_tmp/arm64"
$SUDO install -D -m 0644 \
  "$udns_tmp/arm64/usr/lib/aarch64-linux-gnu/libudns.a" \
  /usr/lib/aarch64-linux-gnu/libudns.a

$SUDO update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 200 \
  --slave /usr/bin/clang++ clang++ /usr/bin/clang++-20
$SUDO update-alternatives --set clang /usr/bin/clang-20
