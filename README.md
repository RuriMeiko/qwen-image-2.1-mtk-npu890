# Qwen-Image-2.1 (4-Step Turbo) — Pure C++ MediaTek NPU 890 Engine

Low-level AOT compiler & runtime that runs **`Qwen-Image-2.1-Uncensored-Omni` (4-Step Turbo)** — including **DiT Linear projections (`16A4W`)**, **32-Head Self-Attention (`FP16`)**, and the **full 6-stage `WanVAE` 512×512 Decoder (`FP16`)** — directly on **MediaTek Dimensity 9400 (`MT6991` / NPU 890 / MDLA 5.5, 4 cores, 7 MB L1 SRAM)** via the public `NeuronAdapter` C API, integrated into [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Tested end-to-end on a stock (non-rooted) **OPPO Find X8 Pro (`CPH2651`, Dimensity 9400, 16 GB RAM, Android 17)** — **zero GPU usage**, **32.9°C battery temperature** (stays cool to the touch, ~1% battery per image, >8.4 GB free RAM, 120 Hz UI completely unaffected).

---

## Sample Outputs (Generated On-Device on NPU 890, 512×512, 4 Steps)

Prompt:
> *"A photorealistic studio portrait of a cute ginger cat wearing neon cyberpunk glasses, holding a wooden sign that says NPU 890, crisp focus, cinematic lighting"*

| v2 (Per-Chunk Scaling, `S=256`) | v4 (Per-Token Row Scaling + MSE-Optimal INT4, `S=1152`, seed 42) | v4b (Warm Prompt Cache, `S=1152`, seed 1337) |
|:---:|:---:|:---:|
| ![v2](assets/test_npu890_v2.png) | ![v4](assets/test_npu890_v4.png) | ![v4 seed 1337](assets/test_npu890_v4_seed1337.png) |
| *BOS outlier crushed top 20% & text* | *96.1s cold prompt • 32.9°C • 1% battery* | *82.1s cached prompt • 33.8°C • 1% battery* |

---

## Benchmarks on OPPO Find X8 Pro (`MT6991` / Dimensity 9400)

| Version | Total (512×512, 4-step) | Diffusion (4 steps) | WanVAE 512×512 | Battery Temp | Free RAM | Battery Drain |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (v2 old)**: NPU Linear (`S=256`, 16L pinned) + CPU Attn + CPU VAE (`-t 8`) | >360s *(ZRAM stall)* | 315.4s | stalled (41s CPU) | 37.1°C+ *(lag)* | 39 MB | heavy |
| **v3**: + NPU FP16 Attn + NPU FP16 WanVAE + Per-Token Scale + Fused NEON (`-t 4`, `nice 19`) | 103.8s | 84.2s | **5.27s** | 31.1–33.9°C | 8.7 GB | ~1–2% |
| **v4 (Cold prompt)**: + `S=1152` 1-dispatch + MSE-Optimal INT4 + MT-NEON SleepBarrier | **96.1s** | **78.9s** | **~5.7s** | **32.9°C** *(dropped from 33.3°C)* | **9.4 GB** | **1%** |
| **v4b (Warm prompt cache)**: Same prompt, new seed (`Qwen3VL-8B` skipped) | **82.1s** *(16.3s/it)* | **75.4s** | **6.45s** | **33.8°C** | **8.4 GB** | **1%** |

---

## Key Low-Level Hardware Optimizations

1. **Direct MDLA 5.5 `16A4W` Linear Projections (`compiler/compile_linear_dla.cpp`)**
   - Uses `NEURON_TENSOR_QUANT16_SYMM` activations × `NEURON_TENSOR_QUANT4_ASYMM_SIGNED_PER_CHANNEL` (9013) weights via `1×1 CONV_2D` with `--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=4 --mdla-multicore-barrier=0 --mdla-not-preemptable-scenario --opt=3 --opt-bw`.
   - Full-sequence **`S=1152` (`36×32`)** compiles 1024 image tokens + up to 128 text tokens into **1 single NPU dispatch per op** (`512` dispatches instead of `2,560`), cutting LPDDR5X weight traffic **5×** (`69.4 GB → 13.8 GB`).
2. **Per-Row MSE-Optimal INT4 Weight Clipping (`compiler/build_qwen21_npu.py`)**
   - Searches optimal symmetric `[-7, 7]` clipping scale per output channel to minimize $\lVert W_i - Q(W_i)\rVert_2^2$.
   - Cuts Layer 0 QKV weight quantization RelRMSE from **`19.53% → 12.37%`** with **0 ms** runtime cost.
3. **Per-Token Dynamic Row Scaling (`runtime/mtk_npu890_qwen21.hpp`)**
   - Exploits linearity of bias-free DiT projections: $Y[r] = \alpha_r \cdot ((X[r]/\alpha_r) W^\top)$ with $\alpha_r = \max_j |X[r,j]|$.
   - Prevents Qwen3-VL BOS attention-sink outliers from crushing dynamic range on text tokens and top-row image patches — fixing top-20% artifacts and making rendered typography sharp.
4. **Pure NPU 890 FP16 Multi-Head Self-Attention (`compiler/compile_attn_dla.cpp`)**
   - Compiles all 32 heads (`Q@K^T + additive_mask → Softmax(beta=1.0_fp16) → P@V`) into a single **15 KB** `.dla` (`attn_1152.dla`, `attn_1536.dla`).
   - Runs in **`41 ms/layer`** (`5.5s` across all 4 steps, **`0.0198%` RelRMSE vs FP32**) instead of ~85s on CPU.
5. **Full 6-Stage Pure NPU 890 `WanVAE` 512×512 Decoder (`compiler/compile_vae_dla.cpp`)**
   - Qwen-Image-2.1's BF16 `WanVAE` residual stream naturally reaches **`-249,244`** (4× FP16 max `65,504`).
   - Solved via **exact Power-of-2 Residual Stream Rescaling (`1 → 1/4 → 1/16 → 1/256 → 1/2048`)** (auto-cancelled by scale-invariant `RMSNorm` at `head.0`), **Overflow-Proof `REDUCE_SUM((x/√C)²)` RMSNorm**, and **4D-exact `DupUp3D` shortcuts** → **0 NaN**, **`0.19%` RelRMSE (>54 dB PSNR)**, **`5.3–6.4s`** total with async stage prefetch and **<350 MB** peak RAM.
6. **Zero-Lag Streaming + Async Double-Buffer Prefetch + Multi-Threaded NEON SleepBarrier**
   - Keeps at most **2 layers (~400 MB DMA-buf)** resident in NPU memory while prefetching layer `L+1` on a background thread; frees 100% of DiT/Attention NPU slots before VAE starts.
   - Fuses `LayerNorm+Modulate`, `QK-RMSNorm+3D RoPE+Attention`, `Residual+Gate`, and `SwiGLU` (`vrecpeq_f32` Newton-Raphson) in ARMv9.2 NEON.
   - Auxiliary CPU threads sleep on futex (`0% CPU`) while NPU executes; runs at `nice -n 19`, `-t 4`, `BoostHint=75`.
7. **Prompt Embedding Disk Cache (`SD_MTK_NPU_COND_CACHE`)**
   - Caches `Qwen3VL-8B` text embeddings by FNV-1a hash of the prompt so seed variations skip loading the 4.6 GB text encoder (`11.4s → 0.00s`).

---

## Repository Layout

```text
├── compiler/
│   ├── compile_linear_dla.cpp          # MT6991 16A4W 1x1 Conv2D AOT compiler
│   ├── compile_attn_dla.cpp            # MT6991 FP16 Multi-Head Attention AOT compiler
│   ├── compile_vae_dla.cpp             # MT6991 6-stage Scaled FP16 WanVAE Decoder compiler
│   ├── build_qwen21_npu.py             # LoRA merge + shell GGUF + MSE-Opt INT4 S=1152 DLA builder
│   └── build_vae_npu.py                # BF16->FP16 WanVAE exporter + 6-stage DLA builder
├── runtime/
│   ├── mtk_npu890_qwen21.hpp           # Pure-C++ NPU 890 + ARMv9.2 NEON backend
│   └── stable-diffusion-cpp-npu890.patch  # Clean #ifdef SD_MEDIATEK_NPU890 patch for stable-diffusion.cpp
├── scripts/
│   ├── build_android_sd_cli.sh         # Android NDK ARM64 cross-compile script
│   └── gen.sh                          # 1-command on-device generator script
└── assets/                             # Unedited on-device sample outputs
```

---

## Quick Start / Reproduction

### 1. Prerequisites (Host Linux x86_64)
- **Android NDK r27c+**
- **MediaTek NeuroPilot SDK (`v8_0_10`)** via Google's public LiteRT MediaTek package:
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install numpy ai-edge-litert-sdk-mediatek==2.4.1
  ```
  Locate `SDK_BASE=$(python3 -c 'import ai_edge_litert_sdk_mediatek, os; print(os.path.dirname(ai_edge_litert_sdk_mediatek.__file__) + "/data/v8_0_10")')`.
  Create a SONAME symlink if needed: `ln -sf "$SDK_BASE/host/lib/libneuron_adapter.so" "$SDK_BASE/host/lib/libneuron_adapter.so.8"`.
- **Model weights** (HuggingFace):
  - Base DiT: `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized` (`qwen-image-2.1-step90000-Q4_0.gguf`)
  - 4-step Turbo LoRA: `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized` (`chatrlabs-omni-turbo-4step-fp32.safetensors`)
  - VAE: `Comfy-Org/Qwen-Image-2.1` (`vae/qwen_image_2.1_vae_bf16.safetensors`)
  - Text encoder: `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Qwen3VL-8B-Instruct-Q4_K_M.gguf`)

### 2. Compile the Host AOT Compilers & Generate `.dla` Artifacts
```bash
SDK_INC="$SDK_BASE/host/include"
SDK_LIB="$SDK_BASE/host/lib"

g++ -O2 compiler/compile_linear_dla.cpp -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_linear_dla
g++ -O2 compiler/compile_attn_dla.cpp   -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_attn_dla
g++ -O2 compiler/compile_vae_dla.cpp    -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_vae_dla

# 1) Compile Attention DLAs (15 KB each)
mkdir -p out/attn_dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 32 1152 128 out/attn_dla/attn_1152.dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 32 1536 128 out/attn_dla/attn_1536.dla

# 2) Compile 6-stage WanVAE 512x512 Decoder DLAs (~484 MB total)
python3 compiler/build_vae_npu.py \
  --vae qwen_image_2.1_vae_bf16.safetensors \
  --compiler ./compile_vae_dla \
  --sdk-lib "$SDK_LIB" \
  --out-dir out/vae_dla

# 3) Merge 4-step LoRA, create 259 MB shell GGUF, and compile all 32 DiT layers (S=1152, ~3.2 GB total)
python3 compiler/build_qwen21_npu.py \
  --gguf qwen-image-2.1-step90000-Q4_0.gguf \
  --lora chatrlabs-omni-turbo-4step-fp32.safetensors \
  --compiler ./compile_linear_dla \
  --sdk-lib "$SDK_LIB" \
  --out-dir out
```

### 3. Cross-Compile `sd-cli-npu890` for Android ARM64
```bash
git clone https://github.com/leejet/stable-diffusion.cpp
cd stable-diffusion.cpp && git checkout c92d73c408515c94beef32161bb5960764fde7a0 && cd ..
./scripts/build_android_sd_cli.sh ./stable-diffusion.cpp /path/to/android-ndk-r27c
```

### 4. Push to Phone & Generate!
```bash
adb shell "mkdir -p /data/local/tmp/qwen21_npu /sdcard/Qwen21_NPU"
adb push stable-diffusion.cpp/build-android-npu/bin/sd-cli-npu890 /data/local/tmp/qwen21_npu/
adb push "$SDK_BASE/usdk/lib/arm64-v8a/libneuronusdk_adapter.mtk.so" /data/local/tmp/qwen21_npu/
adb push scripts/gen.sh /data/local/tmp/qwen21_npu/
adb shell "chmod +x /data/local/tmp/qwen21_npu/sd-cli-npu890 /data/local/tmp/qwen21_npu/gen.sh"

adb push out/qwen21_shell.gguf out/dla_1152 out/attn_dla out/vae_dla /sdcard/Qwen21_NPU/
adb push Qwen3VL-8B-Instruct-Q4_K_M.gguf qwen_image_2.1_vae_bf16.safetensors /sdcard/Qwen21_NPU/

# Generate a 512x512 image in 1 command:
adb shell "/data/local/tmp/qwen21_npu/gen.sh 'A cyberpunk street in Tokyo at night, rain reflections, neon signs' /sdcard/Pictures/Qwen21_NPU/tokyo.png 42"
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SD_MTK_NPU_DLA_DIR` | *(required)* | Directory containing `L00_qkv.dla`..`L31_down.dla` + `manifest.bin` |
| `SD_MTK_NPU_ATTN_DIR` | `../attn_dla` | Directory containing `attn_1152.dla` / `attn_1536.dla` |
| `SD_MTK_NPU_VAE_DIR` | `../vae_dla` | Directory containing `vae_s0a.dla`..`vae_s4.dla` |
| `SD_MTK_NPU_LIB` | `./libneuronusdk_adapter.mtk.so` | Path to MediaTek Neuron USDK adapter `.so` |
| `SD_MTK_NPU_BOOST` | `65` (`gen.sh`: `75`) | MDLA 5.5 boost hint (`10`–`100`); `60–75` stays cool & throttle-free |
| `SD_MTK_NPU_PREFETCH` | `1` | Async background prefetch of layer `L+1` while NPU computes layer `L` |
| `SD_MTK_NPU_PIN_LAYERS` | `0` | Stream layers (`0` = ~400 MB NPU RAM, zero swap thrashing) |
| `SD_MTK_NPU_COND_CACHE` | *(unset)* | Directory for prompt embedding disk cache (skips `Qwen3VL-8B` on hit) |

---

## License

MIT License. Upstream `stable-diffusion.cpp` and model weights remain subject to their respective licenses.
