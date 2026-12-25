#!/usr/bin/env bash
set -euo pipefail

# Portable Android aarch64 build script for pocketlib-usb (uses Seek+Read, zero CUDA, zero mmap).
NDK_DIR="${ANDROID_NDK_HOME:-${HOME}/Downloads/android-ndk-r30}"
API="${ANDROID_API:-24}"
HOST_TAG="linux-x86_64"
BIN_DIR="${NDK_DIR}/toolchains/llvm/prebuilt/${HOST_TAG}/bin"

if [[ ! -d "${BIN_DIR}" ]]; then
  echo "error: Android NDK toolchain not found at ${BIN_DIR} (set ANDROID_NDK_HOME)" >&2
  exit 1
fi

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${BIN_DIR}/aarch64-linux-android${API}-clang"
export CC_aarch64_linux_android="${BIN_DIR}/aarch64-linux-android${API}-clang"
export AR_aarch64_linux_android="${BIN_DIR}/llvm-ar"
export RANLIB_aarch64_linux_android="${BIN_DIR}/llvm-ranlib"

PROFILE="${1:-release}"
shift || true
FLAGS=(--target aarch64-linux-android -p pocketlib-usb)
if [[ "${PROFILE}" == "release" ]]; then
  FLAGS+=(--release)
fi
FLAGS+=("$@")

cargo build "${FLAGS[@]}"

OUT="target/aarch64-linux-android/${PROFILE}/pocketlib-usb"
ls -lh "${OUT}"
file "${OUT}"
