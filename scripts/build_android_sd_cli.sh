#!/usr/bin/env bash
# Cross-compile stable-diffusion.cpp (sd-cli) with MediaTek NPU 890 (MT6991) backend for Android ARM64
set -euo pipefail

SD_CPP_DIR="${1:?Usage: $0 <path-to-stable-diffusion.cpp> <path-to-android-ndk>}"
NDK_DIR="${2:?Usage: $0 <path-to-stable-diffusion.cpp> <path-to-android-ndk>}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "Applying MediaTek NPU 890 header and patch to $SD_CPP_DIR..."
cp "$REPO_DIR/runtime/mtk_npu890_qwen21.hpp" "$SD_CPP_DIR/src/model/diffusion/"
cp "$REPO_DIR/runtime/qwen21_latent_preview.h" "$SD_CPP_DIR/src/runtime/"
if ! git -C "$SD_CPP_DIR" apply --check "$REPO_DIR/runtime/stable-diffusion-cpp-npu890.patch" 2>/dev/null; then
    echo "Patch already applied or requires manual check; continuing..."
else
    git -C "$SD_CPP_DIR" apply "$REPO_DIR/runtime/stable-diffusion-cpp-npu890.patch"
fi

BUILD_DIR="$SD_CPP_DIR/build-android-npu"
cmake -S "$SD_CPP_DIR" -B "$BUILD_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK_DIR/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-34 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16+i8mm -DSD_MEDIATEK_NPU890=1" \
  -DCMAKE_C_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16+i8mm -DSD_MEDIATEK_NPU890=1" \
  -DSD_BUILD_SERVER=OFF

cmake --build "$BUILD_DIR" --target sd-cli -j"$(nproc)"
"$NDK_DIR/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" \
  -o "$BUILD_DIR/bin/sd-cli-npu890" "$BUILD_DIR/bin/sd-cli"

echo "Built stripped ARM64 binary: $BUILD_DIR/bin/sd-cli-npu890"
