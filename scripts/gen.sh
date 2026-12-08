#!/system/bin/sh
# On-device 1-command v7 generator for Qwen-Image-2.1 on MediaTek NPU 890 (MT6991)
# Supports 512px (~30-35s!) and 1K Progressive Cascade (~2m!) via env vars:
#   WIDTH=1024 HEIGHT=1024 STEPS=8 SD_MTK_NPU_CASCADE=1 DLA_NAME=dla_1152_i8_8step ./gen.sh "..."
PROMPT="${1:-A photorealistic studio portrait of a cute ginger cat wearing neon cyberpunk glasses, holding a wooden sign that says NPU 890, crisp focus, cinematic lighting}"
OUT="${2:-/sdcard/Pictures/Qwen21_NPU/gen_$(date +%Y%m%d_%H%M%S).png}"
SEED="${3:-42}"
WIDTH="${WIDTH:-512}"
HEIGHT="${HEIGHT:-512}"
STEPS="${STEPS:-4}"
DLA_NAME="${DLA_NAME:-dla_1152_i8}"
BOOST="${SD_MTK_NPU_BOOST:-95}"
PREFETCH="${SD_MTK_NPU_PREFETCH:-4}"
TAYLOR="${SD_MTK_NPU_TAYLOR:-1}"
CASCADE="${SD_MTK_NPU_CASCADE:-0}"

mkdir -p /sdcard/Pictures/Qwen21_NPU /data/local/tmp/qwen21_npu/cond_cache
cd /data/local/tmp/qwen21_npu || exit 1

LD_LIBRARY_PATH=/data/local/tmp/qwen21_npu \
NEURON_PREFER_TURBO_BOOST=3 \
SD_MTK_NPU_DLA_DIR="/sdcard/Qwen21_NPU/${DLA_NAME}" \
SD_MTK_NPU_ATTN_DIR=/sdcard/Qwen21_NPU/attn_dla \
SD_MTK_NPU_VAE_DIR=/sdcard/Qwen21_NPU/vae_dla \
SD_MTK_NPU_LIB=/data/local/tmp/qwen21_npu/libneuronusdk_adapter.mtk.so \
SD_MTK_NPU_COND_CACHE=/data/local/tmp/qwen21_npu/cond_cache \
SD_MTK_NPU_PIN_LAYERS=0 \
SD_MTK_NPU_PREFETCH="$PREFETCH" \
SD_MTK_NPU_BOOST="$BOOST" \
SD_MTK_NPU_TAYLOR="$TAYLOR" \
SD_MTK_NPU_CASCADE="$CASCADE" \
nice -n 5 ./sd-cli-npu890 \
  --diffusion-model /sdcard/Qwen21_NPU/qwen21_shell_i8.gguf \
  --vae /sdcard/Qwen21_NPU/qwen_image_2.1_vae_bf16.safetensors \
  --llm /sdcard/Qwen21_NPU/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  -p "$PROMPT" \
  --steps "$STEPS" --cfg-scale 1.0 --sampling-method euler --offload-to-cpu --diffusion-fa \
  -W "$WIDTH" -H "$HEIGHT" -t 4 --seed "$SEED" \
  -o "$OUT"

am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d "file://$OUT" >/dev/null 2>&1
echo "Saved: $OUT"
