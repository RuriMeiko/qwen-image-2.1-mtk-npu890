# Qwen-Image-2.1 (4-Step Turbo) — Pure C++ MediaTek NPU 890 Engine

Low-level AOT compiler & runtime that runs **`Qwen-Image-2.1-Uncensored-Omni` (4-Step Turbo)** — including **BF16-grade `8A8W_o16` (`INT8×INT8→INT16`) DiT Linear projections** (with fallback `16A4W_o16` INT4 support), **32-Head Self-Attention (`FP16`)**, and the **full 6-stage `WanVAE` 512×512 Decoder (`FP16`)** — directly on **MediaTek Dimensity 9400 (`MT6991` / NPU 890 / MDLA 5.5, 4 cores, 7 MB L1 SRAM)** via the public `NeuronAdapter` C API, integrated into [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Tested end-to-end on a stock (non-rooted) **OPPO Find X8 Pro (`CPH2651`, Dimensity 9400, 16 GB RAM, Android 17)** — **zero GPU usage**, **31.1°C battery temperature** (stays cool to the touch, 0–1% battery per image, >7.6 GB free RAM, 120 Hz UI completely unaffected).

---

## Sample Outputs (Generated On-Device on NPU 890, 512×512, 4 Steps)

### v4 (`16A4W_o16` INT4) vs v5 (`8A8W_o16` BF16-Grade INT8, `Q8_0` Source)
Prompt:
> *"A photorealistic studio portrait of a cute ginger cat wearing neon cyberpunk glasses, holding a wooden sign that says NPU 890, crisp focus, cinematic lighting"*

| v2 (`16A4W` Per-Chunk, `S=256`) | v4 (`16A4W` INT4, `S=1152`, seed 42) | **v5 (`8A8W_o16` BF16-Grade, seed 42)** |
|:---:|:---:|:---:|
| ![v2](assets/test_npu890_v2.png) | ![v4](assets/test_npu890_v4.png) | ![v5](assets/test_npu890_v5.png) |
| *BOS outlier crushed top 20% & text* | *82–96s • 12.4% weight RelRMSE* | ***73.9s • 31.1°C • 0.90% real-silicon RelRMSE*** |

### More v5 (`8A8W_o16`) On-Device Generations

| v4 (`16A4W` INT4, seed 1337) | **v5 (`8A8W_o16` BF16-Grade, seed 1337)** | **v5 (`8A8W_o16`, Cold Prompt, 35mm Film Portrait)** |
|:---:|:---:|:---:|
| ![v4 seed 1337](assets/test_npu890_v4_seed1337.png) | ![v5 seed 1337](assets/test_npu890_v5_seed1337.png) | ![v5 tokyo](assets/test_npu890_v5_tokyo.png) |
| *82.1s • muddy eyes & warped frame* | ***71.9s • 31.4°C • WanVAE 4.65s*** | ***98.7s cold (`Qwen3VL-8B` 8.7s) • 32.7°C*** |

---

## Why `8A8W_o16` Beats `16A4W_o16` on BOTH Quality (14×) AND Speed (2×) on MDLA 5.5

Measured directly on OPPO Find X8 Pro silicon (`MT6991`, `L00_gp 4096→24576, S=1152`, `BoostHint=75`, simulated 50× BOS outlier):

| Precision Mode | DLA Size (`gp`) | DLA Load | NPU Compute | Real-Silicon RelRMSE vs FP32 |
|---|---:|---:|---:|---:|
| `16A4W_o16` (`Q4_0 → INT4`, v4) | 48.4 MB | 155.6 ms | 120.4 ms | ~12.5% |
| **`8A8W_o16` (`Q8_0 → INT8×INT8→INT16`, v5)** | **96.3 MB** | **206.9 ms** | **60.9 ms (2.0× faster!)** | **0.8996% (14× more accurate!)** |
| `8A8W_o8` (`INT8×INT8→INT8`) | 96.3 MB | 202.7 ms | 69.3 ms | — |
| `16A8W_o16` (`INT16×INT8→INT16`) | 96.2 MB | 222.7 ms | 414.2 ms | — |
| `FP16_W16` (`FP16×FP16→FP16`) | 192.0 MB | 336.7 ms | 581.5 ms | — |

MDLA 5.5's native `INT8×INT8` MAC array delivers **2× the throughput** of `INT16×INT4`, while quantizing from `Q8_0.gguf` into `NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL` (`[-127, 127]`) cuts L0 QKV weight RelRMSE from **`12.37% → 1.058%`**, yielding studio-grade BF16-equivalent image fidelity.

---

## End-to-End Benchmarks on OPPO Find X8 Pro (`MT6991` / Dimensity 9400)

| Version | Total (512×512, 4-step) | Diffusion (4 steps) | WanVAE 512×512 | Battery Temp | Free RAM | Battery Drain |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (v2 old)**: NPU Linear (`S=256`, 16L pinned) + CPU Attn + CPU VAE (`-t 8`) | >360s *(ZRAM stall)* | 315.4s | stalled (41s CPU) | 37.1°C+ *(lag)* | 39 MB | heavy |
| **v3**: + NPU FP16 Attn + NPU FP16 WanVAE + Per-Token Scale + Fused NEON (`-t 4`, `nice 19`) | 103.8s | 84.2s | **5.27s** | 31.1–33.9°C | 8.7 GB | ~1–2% |
| **v4 (INT4 `16A4W_o16`, Cold / Warm)** | 96.1s / 82.1s | 78.9s / 75.4s | 5.7–6.4s | 32.9–33.8°C | 8.4–9.4 GB | 1% |
| **v5 (`8A8W_o16` BF16-Grade, Warm, `BOOST=75`, seed 42)** | **73.9s** *(Linear 34.6s, load_wait 2.9s)* | **67.1s** | **6.56s** | **31.1°C** *(dropped from 31.2°C)* | **7.6 GB** | **0%** |
| **v5 (`8A8W_o16` BF16-Grade, Warm, `BOOST=85`, seed 1337)** | **71.9s** *(Linear 34.2s, load_wait 3.0s)* | **67.2s** | **4.65s** | **31.4°C** | **7.3 GB** | **1%** |
| **v5 (`8A8W_o16` BF16-Grade, Cold New Prompt + `Qwen3VL-8B`, 3rd back-to-back)** | **98.7s** *(`Qwen3VL-8B` 8.7s)* | **84.1s** | **5.84s** | **32.7°C** | **8.9 GB** | **1%** |

---

## Key Low-Level Hardware Optimizations

1. **Direct MDLA 5.5 `8A8W_o16` (and `16A4W_o16`) Linear Projections (`compiler/compile_linear_dla.cpp`)**
   - Compiles `NEURON_TENSOR_QUANT8_ASYMM_SIGNED` (`scale=1/127, zp=0`) × `NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL` → `NEURON_TENSOR_QUANT16_SYMM` via `1×1 CONV_2D` with `--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=4 --mdla-multicore-barrier=0 --mdla-not-preemptable-scenario --opt=3 --opt-bw`.
   - Full-sequence **`S=1152` (`36×32`)** fits 1024 image tokens + up to 128 text tokens in **1 single NPU dispatch per op** (`512` dispatches per image instead of `2,560`).
   - Dual-mode `manifest.bin` (`ver=1` for `16A4W_o16`, `ver=2` for `8A8W_o16`) auto-switches the runtime seamlessly.
2. **Per-Row MSE-Optimal INT8 Weight Quantization (`compiler/build_qwen21_npu.py`)**
   - Merges `chatrlabs-omni-turbo-4step-fp32.safetensors` directly into `Q8_0.gguf` in FP32 and optimizes per-output-channel symmetric `[-127, 127]` clipping scales to minimize $\lVert W_i - Q(W_i)\rVert_2^2$ (`1.058%` RelRMSE on L0 QKV).
   - Supports atomic resumable builds and optional `--adb-remote-dir` streaming push (uploads & frees each layer immediately to keep host RAM usage under 500 MB).
3. **Per-Token Dynamic Row Scaling + ARMv9.2 NEON INT8 Quantizer (`runtime/mtk_npu890_qwen21.hpp`)**
   - Exploits linearity of bias-free DiT projections: $Y[r] = \alpha_r \cdot ((X[r]/\alpha_r) W^\top)$ with $\alpha_r = \max_j |X[r,j]|$.
   - Vectorized `quant_f32_to_i8_neon` converts 16 floats/iter via `vcvtnq_s32_f32` + `vqmovn_s32` + `vqmovn_s16`, isolating Qwen3-VL BOS attention-sink outliers per token row.
4. **Pure NPU 890 FP16 Multi-Head Self-Attention (`compiler/compile_attn_dla.cpp`)**
   - Compiles all 32 heads (`Q@K^T + additive_mask → Softmax(beta=1.0_fp16) → P@V`) into a single **15 KB** `.dla` (`attn_1152.dla`, `attn_1536.dla`).
   - Runs in **`41 ms/layer`** (`5.5s` across all 4 steps, **`0.0198%` RelRMSE vs FP32**) instead of ~85s on CPU.
5. **Full 6-Stage Pure NPU 890 `WanVAE` 512×512 Decoder (`compiler/compile_vae_dla.cpp`)**
   - Qwen-Image-2.1's BF16 `WanVAE` residual stream naturally reaches **`-249,244`** (4× FP16 max `65,504`).
   - Solved via **exact Power-of-2 Residual Stream Rescaling (`1 → 1/4 → 1/16 → 1/256 → 1/2048`)** (auto-cancelled by scale-invariant `RMSNorm` at `head.0`), **Overflow-Proof `REDUCE_SUM((x/√C)²)` RMSNorm**, and **4D-exact `DupUp3D` shortcuts** → **0 NaN**, **`0.19%` RelRMSE (>54 dB PSNR)**, **`4.65–6.56s`** total with async stage prefetch and **<350 MB** peak RAM.
6. **Balanced 2-Thread Async Prefetch + Fused MT-NEON SleepBarrier**
   - Streams **25.6 GB** of `8A8W_o16` `.dla` weights across 4 steps with only **`2.88s` total load wait** by splitting next-layer prefetch across 2 balanced threads (`gp` 96 MB vs `qkv+out+down` 112 MB), keeping peak NPU memory ~420 MB and freeing 100% of DiT/Attention slots before VAE starts.
   - Fuses `LayerNorm+Modulate`, `QK-RMSNorm+3D RoPE+Attention`, `Residual+Gate`, and `SwiGLU` (`vrecpeq_f32` Newton-Raphson) in ARMv9.2 NEON with zero-CPU futex `SleepBarrier` while NPU computes (`nice -n 19`, `-t 4`, `BoostHint=75`).
7. **Prompt Embedding Disk Cache (`SD_MTK_NPU_COND_CACHE`)**
   - Caches `Qwen3VL-8B` text embeddings by FNV-1a hash of the prompt so seed variations skip loading the 4.6 GB text encoder (`8.7s → 0.00s`).

---

## Repository Layout

```text
├── compiler/
│   ├── compile_linear_dla.cpp          # MT6991 dual-mode 8A8W_o16 / 16A4W_o16 1x1 Conv2D AOT compiler
│   ├── compile_attn_dla.cpp            # MT6991 FP16 Multi-Head Attention AOT compiler
│   ├── compile_vae_dla.cpp             # MT6991 6-stage Scaled FP16 WanVAE Decoder compiler
│   ├── build_qwen21_npu.py             # LoRA merge + shell GGUF + MSE-Opt INT8/INT4 S=1152 DLA builder
│   └── build_vae_npu.py                # BF16->FP16 WanVAE exporter + 6-stage DLA builder
├── runtime/
│   ├── mtk_npu890_qwen21.hpp           # Pure-C++ v5 NPU 890 (8A8W_o16 & 16A4W_o16) + ARMv9.2 NEON backend
│   └── stable-diffusion-cpp-npu890.patch  # Clean #ifdef SD_MEDIATEK_NPU890 patch for stable-diffusion.cpp
├── scripts/
│   ├── build_android_sd_cli.sh         # Android NDK ARM64 cross-compile script
│   └── gen.sh                          # 1-command on-device generator script
└── assets/                             # Unedited on-device sample outputs (v2 / v3 / v4 / v5)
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
  - Base DiT (**recommended BF16-grade v5**): `chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized` (`qwen-image-2.1-step90000-Q8_0.gguf`)
    *(Or `qwen-image-2.1-step90000-Q4_0.gguf` with `--bits 4` for smaller 3.2 GB storage footprint)*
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

# 3) Merge 4-step LoRA, create 259 MB shell GGUF, and compile all 32 DiT layers to BF16-grade 8A8W_o16 (S=1152, ~6.4 GB total)
python3 compiler/build_qwen21_npu.py \
  --gguf qwen-image-2.1-step90000-Q8_0.gguf \
  --lora chatrlabs-omni-turbo-4step-fp32.safetensors \
  --compiler ./compile_linear_dla \
  --sdk-lib "$SDK_LIB" \
  --out-dir out --bits 8 --workers 4
# Tip: Add --adb-remote-dir /sdcard/Qwen21_NPU/dla_1152_i8 to stream-push each layer as it finishes and keep host disk/RAM usage <500 MB!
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

adb push out/qwen21_shell_i8.gguf out/dla_1152_i8 out/attn_dla out/vae_dla /sdcard/Qwen21_NPU/
adb push Qwen3VL-8B-Instruct-Q4_K_M.gguf qwen_image_2.1_vae_bf16.safetensors /sdcard/Qwen21_NPU/

# Generate a 512x512 BF16-grade image in 1 command:
adb shell "/data/local/tmp/qwen21_npu/gen.sh 'A candid 35mm film photograph of a young East Asian woman holding a clear umbrella on a rainy neon-lit Tokyo street at night, bokeh lights reflecting on wet pavement, natural skin texture, sharp focus' /sdcard/Pictures/Qwen21_NPU/tokyo.png 777"
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SD_MTK_NPU_DLA_DIR` | *(required)* | Directory containing `L00_qkv.dla`..`L31_down.dla` + `manifest.bin` (`ver=1` INT4 or `ver=2` INT8 auto-detected) |
| `SD_MTK_NPU_ATTN_DIR` | `../attn_dla` | Directory containing `attn_1152.dla` / `attn_1536.dla` |
| `SD_MTK_NPU_VAE_DIR` | `../vae_dla` | Directory containing `vae_s0a.dla`..`vae_s4.dla` |
| `SD_MTK_NPU_LIB` | `./libneuronusdk_adapter.mtk.so` | Path to MediaTek Neuron USDK adapter `.so` |
| `SD_MTK_NPU_BOOST` | `65` (`gen.sh`: `75`) | MDLA 5.5 boost hint (`10`–`100`); `75` delivers peak sustained speed at 31°C |
| `SD_MTK_NPU_PREFETCH` | `2` | Async layer prefetch threads (`0`=off, `1`=1T, `2`=balanced 2T: `gp` vs `qkv+out+down`) |
| `SD_MTK_NPU_PIN_LAYERS` | `0` | Stream layers (`0` = ~420 MB NPU RAM, zero swap thrashing) |
| `SD_MTK_NPU_COND_CACHE` | *(unset)* | Directory for prompt embedding disk cache (skips `Qwen3VL-8B` on hit) |

---

## License

MIT License. Upstream `stable-diffusion.cpp` and model weights remain subject to their respective licenses.
