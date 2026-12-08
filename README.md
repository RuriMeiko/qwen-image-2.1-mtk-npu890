# Qwen-Image-2.1 — Pure C++ MediaTek NPU 890 Engine & Android Studio App

Low-level AOT compiler, pure-C++ runtime, and native Android app (`Qwen 2.1 NPU`) that runs **`Qwen-Image-2.1-Uncensored-Omni`** (**Ultra 8-Step**, **Undistilled Base Q8_0 CFG 5.0**, and **Fast 4-Step**) at **native `1K` (`1024×1024`)**, `768×768`, and `512×512` — including **BF16-grade `8A8W_o16` (`INT8×INT8→INT16`) DiT Linear**, **L1-SRAM Q-Tiled FP16 Multi-Head Self-Attention**, and **Seamless Tiled 6-Stage `WanVAE` Decoder** — directly on **MediaTek Dimensity 9400 (`MT6991` / NPU 890 / MDLA 5.5, 4 cores, 7 MB L1 SRAM)** via the public `NeuronAdapter` C API, integrated into [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Tested end-to-end on a stock (non-rooted) **OPPO Find X8 Pro (`CPH2651`, Dimensity 9400, 16 GB RAM, Android 17)** — **zero GPU usage**, **31.1°C battery temperature** (512px) and **>8.9 GB free RAM** even at full `1K (1024×1024)`.

---

## Native Android App (`Qwen 2.1 NPU` — Playground UI with Live Step & Layer Progress)

Obsidian + warm amber Playground UI with **live step-by-step and layer-by-layer NPU telemetry (`Step X/N · Layer L/32 · WanVAE Tile T/K · °C · ETA`)**, background `ForegroundService` execution, model switcher (**Ultra 8-Step / Studio Base CFG 5.0 / Fast 4-Step**), Text-to-Image & Image Edit (`-r`), aspect ratios (`1:1`, `3:4`, `4:3`, `9:16`, `16:9`), and `512 / 768 / 1K` resolution picker.

| Main Studio & Composer | Live Step & Layer Telemetry | Native 1K (`1024×1024`) 8-Step Output (Fixed 5-Finger Hand!) |
|:---:|:---:|:---:|
| ![App Main](assets/app_ui_main.png) | ![App Loading](assets/app_ui_loading.png) | ![1K Tokyo Hand](assets/test_npu890_v6_tokyo_1k.png) |
| *Playground composer + model/aspect pills* | *Live ring + per-step blocks + layer sub-bar* | *1024×1024 • 8-Step Ultra • Seamless 9-tile WanVAE NPU* |

---

## Sample Outputs: Quality Progression on MediaTek NPU 890

### v2 → v4 (`16A4W` INT4) → v5 (`8A8W_o16` BF16-Grade)
| v2 (`16A4W` Per-Chunk, `S=256`) | v4 (`16A4W` INT4, `S=1152`, seed 42) | **v5 (`8A8W_o16` BF16-Grade, seed 42)** |
|:---:|:---:|:---:|
| ![v2](assets/test_npu890_v2.png) | ![v4](assets/test_npu890_v4.png) | ![v5](assets/test_npu890_v5.png) |
| *BOS outlier crushed top 20% & text* | *82–96s • 12.4% weight RelRMSE* | ***73.9s • 31.1°C • 0.90% real-silicon RelRMSE*** |

### 512px 4-Step vs Native 1K (`1024×1024`) 8-Step Ultra (Anatomy Fix)
| v5 (`512×512`, 4-Step Turbo) | **v6 (`1024×1024` 1K, 8-Step Ultra, Official Sigmas)** | **v5 (`8A8W_o16`, seed 1337)** |
|:---:|:---:|:---:|
| ![v5 tokyo](assets/test_npu890_v5_tokyo.png) | ![v6 tokyo 1k](assets/test_npu890_v6_tokyo_1k.png) | ![v5 seed 1337](assets/test_npu890_v5_seed1337.png) |
| *512px = 2×2 tokens/hand → finger artifact* | ***Native 1K + 8-Step Ultra → crisp 5-finger anatomy*** | ***71.9s • 31.4°C • WanVAE 4.65s*** |

---

## Real-Silicon Benchmarks on OPPO Find X8 Pro (`MT6991` / Dimensity 9400)

### 1. Precision Benchmark (`L00_gp 4096→24576, S=1152`, `BoostHint=75`)
| Precision Mode | DLA Size (`gp`) | DLA Load | NPU Compute | Real-Silicon RelRMSE vs FP32 |
|---|---:|---:|---:|---:|
| `16A4W_o16` (`Q4_0 → INT4`, v4) | 48.4 MB | 155.6 ms | 120.4 ms | ~12.5% |
| **`8A8W_o16` (`Q8_0 → INT8×INT8→INT16`, v5/v6)** | **96.3 MB** | **206.9 ms** | **60.9 ms (2.0× faster!)** | **0.8996% (14× more accurate!)** |
| `16A8W_o16` / `FP16_W16` | 96–192 MB | 223–337 ms | 414–582 ms | — |

### 2. L1-SRAM Q-Tiled 1K Attention Breakthrough (`S=4352`, `1024×1024`, `BoostHint=75`)
Because full `Q@K^T` at `S=4352` (`4×4352×4352` FP16 = 151 MB) overflows MDLA 5.5's 7 MB on-chip L1 SRAM and spills 115 GB/step to LPDDR5X, tiling `Q` into **`Sq=512`** blocks keeps every row's exact full-context Softmax hot inside L1 SRAM — **5.04× faster with zero approximation**:

| Attention Kernel (`S=4352`, 32 heads) | Time / Call | Calls / Layer | Time / Layer | Attention / Step (32L) | Speedup |
|---|---:|---:|---:|---:|---:|
| Full-Q `attn_4352_h4.dla` (`H=4, Sq=4352`) | 501.7 ms | 8 | 4,013 ms | 128.4 s/step | 1.0× |
| **Q-Tiled `attn_q512_k4352_h8.dla` (`H=8, Sq=512`)** | **22.1 ms** | **36** | **796.6 ms** | **25.5 s/step** | **5.04×** |

### 3. End-to-End Generation Benchmarks (`MT6991`)
| Config | Total Time | Diffusion | WanVAE NPU | Battery Temp | Free RAM |
|---|---:|---:|---:|---:|---:|
| **v5 `512×512` 4-Step Warm (`BOOST=75`)** | **73.9s** | 67.1s | 6.56s | **31.1°C** | 7.6 GB |
| **v5 `512×512` 4-Step Warm (`BOOST=85`)** | **71.9s** | 67.2s | **4.65s** | **31.4°C** | 7.3 GB |
| **v5 `512×512` 4-Step Cold (`Qwen3VL-8B` 8.7s)** | **98.7s** | 84.1s | 5.84s | **32.7°C** | 8.9 GB |
| **v6 `1024×1024` 1K 8-Step Ultra (pre Q-Tiling)** | 1415s | 1342s *(Attn 983s)* | **54.3s** *(9 tiles)* | 36.7°C | **8.98 GB** |
| **v6.1 `1024×1024` 1K 8-Step Ultra (+ Q-Tiled L1 Attn)** | **~530s (~8.8m)** *(projected from measured 5.04× Attn speedup)* | ~460s *(Linear 243s + Attn 204s)* | **54.3s** *(9 tiles)* | — | **~8.9 GB** |

---

## Key Low-Level Hardware Optimizations

1. **Direct MDLA 5.5 `8A8W_o16` Linear Projections (`compiler/compile_linear_dla.cpp`)** — `NEURON_TENSOR_QUANT8_ASYMM_SIGNED × QUANT8_SYMM_PER_CHANNEL → QUANT16_SYMM` at `S=1152` with auto-chunking for `768px` and `1K` (`1024×1024`).
2. **Exact Official `Qwen-Image-2.1` Diffusers Sigma Schedule (`runtime/stable-diffusion-cpp-npu890.patch`)** — Fixes `FluxScheduler`'s `max_shift=1.15 / max_seq=4096` mismatch to the official `Qwen/Qwen-Image-2.1` `base_shift=0.5, max_shift=0.9, max_seq=8192` (`exp(mu)=2.001` vs wrong `3.158` at 1K!), plus optional `SD_MTK_NPU_SHIFT_TERMINAL=0.02` for undistilled 35-step Base CFG 5.0.
3. **L1-SRAM Q-Tiled FP16 Self-Attention (`compiler/compile_attn_dla.cpp`)** — 5 tiers (`S=1152`, `1536`, `2560`, `3328`, `4352`), each 15–17 KB `.dla`, using `Sq=512, H=8` Q-tiling for `768px` & `1K` (**5.04× speedup**, 0% approximation!).
4. **Seamless Multi-Resolution Tiled Pure-NPU `WanVAE` Decoder (`runtime/mtk_npu890_qwen21.hpp`)** — Reuses the 6-stage Power-of-2 Rescaled FP16 `512×512` NPU decoder (`0.19%` RelRMSE, 0 NaN) with overlapping `32×32` latent tiles and exact partition-of-unity raised-cosine feather blending (outer 16px Conv2D padding border zeroed on interior seams → **0 visible seams at 1024×1024**!).
5. **Balanced 2-Thread Async Prefetch + Fused ARMv9.2 NEON SleepBarrier** — Streams 51.2 GB of weights across 8 steps at 1K with only **`5.89s` total `load_wait`**.
6. **Live `[NPU_UI]` Telemetry + Native Android Studio App (`android-app/`)** — Emits flush-immediate per-layer, per-step, and per-VAE-tile markers consumed by `GenerationService` (`ForegroundService`) to drive the real-time UI and Android status notification.

---

## Repository Layout

```text
├── android-app/                        # Native Android Studio APK (zero Gradle bloat, builds in 2s!)
│   ├── AndroidManifest.xml
│   ├── build_apk.sh                    # aapt2 + javac + d8 + zipalign + apksigner script
│   ├── assets/ui/index.html            # Obsidian + Amber Playground UI with live Step/Layer progress
│   ├── res/                            # Dark theme + vector NPU launcher icon
│   └── src/com/npu890/qwenstudio/      # MainActivity, GenerationService, TelemetryHelper
├── compiler/
│   ├── compile_linear_dla.cpp          # MT6991 dual-mode 8A8W_o16 / 16A4W_o16 AOT compiler
│   ├── compile_attn_dla.cpp            # MT6991 FP16 Full & Q-Tiled L1-SRAM Attention compiler
│   ├── compile_vae_dla.cpp             # MT6991 6-stage Scaled FP16 WanVAE Decoder compiler
│   ├── build_qwen21_npu.py             # LoRA merge (optional for Base) + MSE-Opt INT8 + ADB stream-push
│   └── build_vae_npu.py                # BF16->FP16 WanVAE exporter + 6-stage DLA builder
├── runtime/
│   ├── mtk_npu890_qwen21.hpp           # Pure-C++ v6.1 NPU 890 backend
│   └── stable-diffusion-cpp-npu890.patch  # Clean #ifdef SD_MEDIATEK_NPU890 patch for stable-diffusion.cpp
├── scripts/
│   ├── build_android_sd_cli.sh         # Android NDK ARM64 cross-compile script
│   └── gen.sh                          # 1-command CLI generator script
└── assets/                             # Unedited on-device sample outputs & app UI captures
```

---

## Quick Start / Reproduction

### 1. Compile Host AOT Compilers & Generate `.dla` Artifacts
```bash
# Install NeuroPilot SDK v8_0_10 via Google LiteRT MediaTek wheel
python3 -m venv .venv && source .venv/bin/activate
pip install numpy ai-edge-litert-sdk-mediatek==2.4.1
SDK_BASE=$(python3 -c 'import ai_edge_litert_sdk_mediatek, os; print(os.path.dirname(ai_edge_litert_sdk_mediatek.__file__) + "/data/v8_0_10")')
SDK_INC="$SDK_BASE/host/include"; SDK_LIB="$SDK_BASE/host/lib"

g++ -O2 compiler/compile_linear_dla.cpp -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_linear_dla
g++ -O2 compiler/compile_attn_dla.cpp   -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_attn_dla
g++ -O2 compiler/compile_vae_dla.cpp    -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_vae_dla

# 1) Compile Multi-Res + Q-Tiled L1-SRAM Attention DLAs (~17 KB each)
mkdir -p out/attn_dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 32 1152 128 out/attn_dla/attn_1152.dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 32 1536 128 out/attn_dla/attn_1536.dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8 512 2560 128 out/attn_dla/attn_q512_k2560_h8.dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8 512 3328 128 out/attn_dla/attn_q512_k3328_h8.dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8 512 4352 128 out/attn_dla/attn_q512_k4352_h8.dla

# 2) Compile 6-stage WanVAE 512x512 Decoder DLAs (~484 MB; auto-tiled for 768px & 1K!)
python3 compiler/build_vae_npu.py --vae qwen_image_2.1_vae_bf16.safetensors --compiler ./compile_vae_dla --sdk-lib "$SDK_LIB" --out-dir out/vae_dla

# 3) Compile 8-Step Ultra (Best Anatomy 72.9) and/or Undistilled Base Q8_0 (omit --lora)
python3 compiler/build_qwen21_npu.py \
  --gguf qwen-image-2.1-step90000-Q8_0.gguf \
  --lora chatrlabs-omni-turbo-8step-fp32.safetensors \
  --compiler ./compile_linear_dla --sdk-lib "$SDK_LIB" \
  --out-dir out --dla-name dla_1152_i8_8step --bits 8 --workers 3
```

### 2. Build `sd-cli-npu890` & Native Android APK (`QwenNpuStudio-v6.apk`)
```bash
git clone https://github.com/leejet/stable-diffusion.cpp
(cd stable-diffusion.cpp && git checkout c92d73c408515c94beef32161bb5960764fde7a0)
./scripts/build_android_sd_cli.sh ./stable-diffusion.cpp /path/to/android-ndk-r27c

./android-app/build_apk.sh \
  ./stable-diffusion.cpp/build-android-npu/bin/sd-cli-npu890 \
  "$SDK_BASE/usdk/lib/libneuronusdk_adapter.mtk.so" \
  QwenNpuStudio-v6.apk

adb install -r -g QwenNpuStudio-v6.apk
```

---

## License

MIT License. Upstream `stable-diffusion.cpp` and model weights remain subject to their respective licenses.
