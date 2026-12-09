#!/usr/bin/env bash
set -euo pipefail

# Build & sign QwenNpuStudio APK in ~2 seconds using Android SDK build-tools (zero Gradle bloat!)
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
SDK_ROOT="${ANDROID_SDK_ROOT:-$HOME/AndroidSDK}"
BT="$SDK_ROOT/build-tools/35.0.0"
PLATFORM_JAR="$SDK_ROOT/platforms/android-35/android.jar"
JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
export PATH="$JAVA_HOME/bin:$PATH"

SD_BIN="${1:?Usage: $0 <path/to/sd-cli-npu890> <path/to/usdk/lib64/libneuronusdk_adapter.mtk.so> [out.apk]}"
NEURON_SO="${2:?Usage: $0 <path/to/sd-cli-npu890> <path/to/usdk/lib64/libneuronusdk_adapter.mtk.so> [out.apk]}"
OUT_APK="${3:-$APP_DIR/build/QwenNpuStudio-v13.6.apk}"

if ! file "$NEURON_SO" | grep -q "64-bit"; then
  echo "ERROR: $NEURON_SO is NOT 64-bit ARM64! Use usdk/lib64/libneuronusdk_adapter.mtk.so (not usdk/lib/)." >&2
  exit 1
fi

BUILD="$APP_DIR/build"
rm -rf "$BUILD"
mkdir -p "$BUILD/res_compiled" "$BUILD/gen" "$BUILD/classes" "$BUILD/dex" "$BUILD/apk/lib/arm64-v8a"

echo "[1/5] Compiling resources with aapt2..."
"$BT/aapt2" compile --dir "$APP_DIR/res" -o "$BUILD/res_compiled/res.zip"
"$BT/aapt2" link \
  -o "$BUILD/base.apk" \
  -I "$PLATFORM_JAR" \
  --manifest "$APP_DIR/AndroidManifest.xml" \
  -A "$APP_DIR/assets" \
  --java "$BUILD/gen" \
  --min-sdk-version 29 --target-sdk-version 35 \
  "$BUILD/res_compiled/res.zip"

echo "[2/5] Compiling Java sources..."
javac -source 11 -target 11 -classpath "$PLATFORM_JAR" -d "$BUILD/classes" \
  $(find "$APP_DIR/src" "$BUILD/gen" -name "*.java")

echo "[3/5] Dexing bytecode with d8..."
"$BT/d8" --min-api 29 --lib "$PLATFORM_JAR" --output "$BUILD/dex" $(find "$BUILD/classes" -name "*.class")

echo "[4/5] Packaging native ARM64 binaries + classes.dex..."
cp "$BUILD/base.apk" "$BUILD/unaligned.apk"
cp "$SD_BIN" "$BUILD/apk/lib/arm64-v8a/libsd_cli_npu890.so"
cp "$NEURON_SO" "$BUILD/apk/lib/arm64-v8a/libneuronusdk_adapter.mtk.so"
chmod 755 "$BUILD/apk/lib/arm64-v8a/"*.so
(cd "$BUILD/dex" && zip -q -u "$BUILD/unaligned.apk" classes.dex)
(cd "$BUILD/apk" && zip -q -0 -u "$BUILD/unaligned.apk" lib/arm64-v8a/libsd_cli_npu890.so lib/arm64-v8a/libneuronusdk_adapter.mtk.so)

"$BT/zipalign" -f -p 4 "$BUILD/unaligned.apk" "$BUILD/aligned.apk"

echo "[5/5] Signing APK..."
KEYSTORE="$HOME/.android/debug.keystore"
if [ ! -f "$KEYSTORE" ]; then
  mkdir -p "$HOME/.android"
  keytool -genkeypair -v -keystore "$KEYSTORE" -storepass android -alias androiddebugkey \
    -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=QwenNpuStudio,O=Android,C=US"
fi
"$BT/apksigner" sign --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
  --out "$OUT_APK" "$BUILD/aligned.apk"

ls -lh "$OUT_APK"
echo "APK READY: $OUT_APK"
