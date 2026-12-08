# Qwen-Image-2.1 — Pure C++ Quad-Core MediaTek NPU 890 Engine & Android Studio App (v9.1)

Low-level AOT compiler, pure-C++ **Quad-Core MDLA 5.5** runtime, calibrated **`<1.5ms` live per-step latent preview**, and native **Google Material 3 Expressive** Android app (`Qwen Studio v9.1`) that runs **`Qwen-Image-2.1-Uncensored-Omni` (15B DiT)** — **Ultra 8-Step**, **Undistilled Base Q8_0 CFG 5.0**, and **Fast 4-Step** — at **native `1K` (`1024×1024`)**, `768×1024`, `1024×768`, and `512×512` directly on **MediaTek Dimensity 9400 (`MT6991` / NPU 890 / 4× MDLA 5.5 cores, 7 MB L1 SRAM)** via the public `NeuronAdapter` C API, integrated into [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Tested end-to-end on a stock (non-rooted) **OPPO Find X8 (`CPH2651`, Dimensity 9400, 16 GB RAM, Android 17)** — **zero GPU usage**, **8.61 GB free RAM** even at full Native `1K (1024×1024)`, **5.03× faster Native 1K** (`23m 35s` → **`4m 41s`**), and **7.41× faster 1K Attention** (`122.9s` → **`16.59s/step`**).

---

## v8.0 Breakthrough: Unlocking True 4-Core MDLA 5.5 Parallelism on `MT6991`

### Discovery: The `--num-mdla=4` Single-Core Scheduler Bottleneck
Micro-benchmarking MediaTek NeuroPilot v8_0_10 on real Dimensity 9400 (`MT6991`) silicon revealed that compiling a single `.dla` with `--num-mdla=4` only scales by **1.03×** over `--num-mdla=1` (leaving 3 of the 4 MDLA 5.5 cores mostly idle!). Launching **4 independent `--num-mdla=1` DLAs simultaneously across 4 threads** with `NEURON_PREFER_TURBO_BOOST + NEURON_PRIORITY_HIGH + NeuronExecution_setDeadline(1)` unlocks true 4-core hardware scaling (**3.23× aggregate TOPS**):

| Micro-Benchmark (`MT6991`, Real Silicon @ 38.0°C) | Time / Op | Throughput | Scaling |
|---|---:|---:|---:|
| `10× Conv3×3` INT8 (`5.7 MB` L1-resident, `--num-mdla=1`, Turbo+High+dl=1) | 5.23 ms | 9.23 TOPS | 1.00× |
| `10× Conv3×3` INT8 (`--num-mdla=4` single DLA) | 5.09 ms | 9.49 TOPS | **1.03×** *(3 cores idle!)* |
| **`4 × concurrent --num-mdla=1` (`10× Conv3×3` INT8)** | **6.48 ms** *(4× work)* | **29.78 TOPS** *(~45 TOPS cool)* | **3.23× true 4-core!** |
| Qwen-2.1 `down_proj` (`12288→4096`): Original single DLA (`CONV_2D`) | 89.66 ms | 1.29 TOPS | 1.00× |
| **Qwen-2.1 `down_proj` v8 (`4 × 3072→4096` Split-K4 `--num-mdla=1` TP4)** | **18.29 ms** *(warm)* | **6.34 TOPS** | **4.90× faster!** |
| **Qwen-2.1 `gate_up` v8 (`4 × 4096→6144` Split-N4 `--num-mdla=1` TP4)** | **36.06 ms** *(warm)* | **6.43 TOPS** | **1.58× faster!** |
| **Qwen-2.1 `gate_up` INT4 (`8A4W` ref, `--num-mdla=1` TP4)** | **26.98 ms** *(warm)* | **8.60 TOPS** | **2.11× faster!** |

### Four Pillars of v8.0 Quad-Core Architecture
1. **Quad-Core Tensor-Parallel `8A8W_o16` Linear (`ver=3`, `compiler/compile_linear_tp4.cpp`, `build_qwen21_tp4.py`)**:
   - `qkv`, `out`, `gp` sharded **Split-N=4** along `Cout`; `down_proj` sharded **Split-K=4** along `Cin` (`3072` cols/core) with independent per-shard dynamic activation scales and fused NEON 4-way FMA dequant-sum (`dequant_sum4_i16_to_f32_neon`).
   - All 4 GGML worker threads map 1:1 to MDLA 5.5 cores 0–3 with **zero thread-spawn overhead**, balanced `52 MB/thread` 4-way prefetch, 2-thread parallel async reaper (`free = 0.01–0.05s`), and `neuron_meta_mu` lifecycle serialization eliminating `APUSysEngine` concurrent-restore races (`0` errors across 11,392 calls at 1K!).
2. **Quad-Core Head-Parallel FP16 Self-Attention (`4 × 8 heads = 32 heads` lock-free)**:
   - Exact-divisor Q-Tiled L1-SRAM Attention (`attn_1c_h8_q1088_4352.dla`, 4 independent `NeuronCompilation` instances — never shared across threads!) cuts 1K Attention from **`122.9 s/step` (v6) → `16.59 s/step` (`7.41×` faster!)**.
3. **Quad-Core Stage-Pipelined 4-Tile `576×576` `WanVAE` (`vae_576_1c_dla/`)**:
   - Replaces 9 serial `512×512` tiles (`54.27s`) with **4 overlapping `576×576` (`36×36` latent, 128px raised-cosine feather)** tiles executed **simultaneously on all 4 MDLA 5.5 cores stage-by-stage** (`peak CMA = 4 × 160 MB = 640 MB`, 100% CMA-safe!).
   - Cuts 1K WanVAE decode from **`54.27s` → `18.64s` (`NPU compute = 8.83s`, `6.1×` faster NPU compute, ZERO visible seams!)**.
4. **Anchor-Block TaylorSeer (`SD_MTK_NPU_TAYLOR=1/2`)**:
   - Preserves Steps 0 & 1 (coarse layout, text & hand anatomy) and anchor layers (`L00, L01, L28..L31`), extrapolating smooth middle layers (`L02..L27`, `gamma=0.50`) at **`34.91–35.36 dB` PSNR** (`MAE ~2.1/255`).

---

## Native Android App (`Qwen Studio v9.1` — Google Material 3 Expressive + Live Draft Preview + Dynamic Island)

Native **Google Material 3 Expressive (M3)** Android app with:
- **Live Per-Step Draft Preview (`< 1.5 ms` CPU, zero NPU slowdown)**: Calibrated `64 → 2×2×3` Ridge-Regression projection (`runtime/qwen21_latent_preview.h`) with grid-free bilinear polish renders full-color evolving drafts after every single step (`Step 1 → Step N`) plus an interactive **Steps Filmstrip (`S1..SN / LIVE`)** so you can scrub draft evolution while NPU 890 keeps running.
- **Background Execution + OPPO Find X8 Dynamic Island / Live Alerts**: Android 16/17 official Promoted Ongoing Notification (`POST_PROMOTED_NOTIFICATIONS` + `Notification.ProgressStyle` 3-segment progress rail + `setRequestPromotedOngoing(true)` + compact `S3/8 · 32%` pill) promoted natively by ColorOS V17.0.0 (`PROMOTED_ONGOING`), plus a custom monochrome `ic_stat_npu` capsule mark and background completion alert.
- **Google M3 Expressive UI & Flowing AI Aura**: Material You dark tonal surfaces (`#141218` / `#211F26` / `#4A4458`), GPU-composited 120Hz flowing Google AI gradient aura during generation, origin-aware tactile M3 ripples, native haptics, **7 one-tap curated presets** (Tokyo 1K, Leica 35mm Portrait, Anime Ghibli, Studio Product, Minimalist Architecture, Morning Cat, Nature Macro), and custom geometric Quad-Core `Q` SVG icon (`assets/logo.svg`).
- **120fps Gallery & Full-Screen Gesture Lightbox**: On-device `384px` thumbnail cache (`/thumb/`), resolution filters, and native-grade touch Lightbox (**pinch-to-zoom 1×–5×, double-tap focal zoom, pan, horizontal swipe prev/next with preload, swipe-down to dismiss, metadata inspector sheet, and zero-dep `ImageShareProvider` native Android Share**).

| Google M3 Studio & Presets | Live Step Draft + Flowing AI Aura | 120fps Gallery & Gesture Lightbox |
|:---:|:---:|:---:|
| ![App Main](assets/app_ui_main.png) | ![App Loading](assets/app_ui_loading.png) | ![App Gallery](assets/app_ui_gallery.png) |
| *M3 tonal header, curated presets & composer* | *Live `S1→S2` draft filmstrip + flowing AI rim* | *Cached 120fps grid + pinch/pan/swipe viewer* |

---

## Sample Outputs: Quality Progression on MediaTek NPU 890

### v2 → v4 (`16A4W`) → v5 (`8A8W_o16`) → **v8.0 Quad-Core MDLA 5.5 (`ver=3`)**
| v4 (`16A4W` INT4, `S=1152`) | v5 (`8A8W_o16` Single-Core, `71.9s`) | **v8.0 Quad-Core TP4 (`8A8W_o16`, `48.9s Exact / 41.9s 35dB`)** |
|:---:|:---:|:---:|
| ![v4](assets/test_npu890_v4.png) | ![v5](assets/test_npu890_v5.png) | ![v8 512 quadcore](assets/v8_512_cat_quadcore.png) |
| *82–96s • 12.4% RelRMSE* | *71.9s • 0.90% RelRMSE* | ***29.88 dB vs v5 • 4×MDLA 5.5 • `free=0.02s`*** |

### Native `1024×1024` (1K) 8-Step Ultra: v6 (`23m 35s`) vs **v8.0 Quad-Core (`4m 41s` — 5.03× Faster!)**
| v5 (`512×512`, 4-Step) | v6 (`1024×1024` 1K, `23m 35s`, 9-tile VAE) | **v8.0 Quad-Core (`1024×1024` 1K, `4m 41s`, 4-Tile QuadVAE!)** |
|:---:|:---:|:---:|
| ![v5 tokyo](assets/test_npu890_v5_tokyo.png) | ![v6 tokyo 1k](assets/test_npu890_v6_tokyo_1k.png) | ![v8 tokyo 1k](assets/v8_1k_tokyo_native.png) |
| *512px = 2×2 tokens/hand* | *1415s total • Attn 122.9s/st • VAE 54.3s* | ***281.5s total (5.03×!) • Attn 16.6s/st (7.4×!) • VAE 18.6s (NPU 8.8s!)*** |

---

## Real-Silicon End-to-End Benchmarks (Stock OPPO Find X8 `CPH2651` / `MT6991`)

| Version & Config | Total Time | Diffusion DiT | Linear / Step | Attn / Step | WanVAE NPU | Free RAM | Quality |
|---|---:|---:|---:|---:|---:|---:|---|
| v4 `512×512` 4-Step (`16A4W` INT4) | 82.0s | 75.5s | — | — | 6.5s | 7.8 GB | 12.4% RelRMSE |
| v5 `512×512` 4-Step (`8A8W_o16`) | 71.9s | 67.2s | 8.97s | 1.48s | 4.65s | 7.3 GB | 0.90% RelRMSE (Ref) |
| **v8.0 `512×512` 4-Step Exact (Quad-Core `TAYLOR=0`)** | **48.96s** | **42.96s** | **5.25–5.73s** | **1.27–1.87s** | **4.74s** | 7.8 GB | **29.88 dB vs v5** |
| **v8.0 `512×512` 4-Step Balanced (Quad-Core `TAYLOR=1`)** | **41.91s** | **35.62s** | 5.75s | 1.85s | **5.19s** | 7.8 GB | **34.91 dB (Lossless)** |
| **v8.0 `512×512` 3-Step Turbo (Quad-Core `TAYLOR=2`)** | **31.54s** *(37.5°C)* | **25.09s** | 5.89s | 1.87s | **5.23s** | 7.8 GB | **29.99 dB** |
| v6 `1024×1024` Native 1K 8-Step (pre Q-Tiling) | 1415.0s *(23m 35s)* | 1342.0s | 30.4s | 122.9s | 54.27s *(9 tiles)* | 8.98 GB | Ref 1K |
| **v8.0 `1024×1024` Native 1K 8-Step Quad-Core (`TAYLOR=1`)** | **281.53s *(4m 41s)*** | **260.89s** | **14.79s *(2.05×)*** | **16.59s *(7.41×!)*** | **18.64s *(NPU 8.83s!)*** | **8.61 GB** | **Crisp 1K, 0 seams!** |

---

## Repository Layout

```text
├── android-app/                        # Native Android Studio APK (QwenNpuStudio-v9.1.apk, builds in 2s!)
│   ├── AndroidManifest.xml             # versionCode 11 / versionName 9.1, POST_PROMOTED_NOTIFICATIONS, Share provider
│   ├── build_apk.sh                    # aapt2 + javac + d8 + zipalign + apksigner script (with 64-bit .so guard)
│   ├── assets/ui/index.html            # Google Material 3 Expressive UI + Flowing AI Aura + Presets + Gesture Lightbox
│   ├── res/                            # Adaptive Quad-Core Q SVG icon + monochrome Dynamic Island icon + M3 theme
│   └── src/com/npu890/qwenstudio/      # MainActivity, GenerationService (Live Updates), TelemetryHelper, ImageShareProvider
├── compiler/
│   ├── compile_linear_tp4.cpp          # v8 Quad-Core TP4 (--num-mdla=1 + TURBO_BOOST + HIGH) AOT compiler
│   ├── build_qwen21_tp4.py             # v8 Split-N4 / Split-K4 sharder + isolated-cwd parallel builder (ver=3)
│   ├── compile_attn_dla.cpp            # v8 Quad-Core Head-Parallel (H=8, --num-mdla=1) Q-Tiled L1 Attn compiler
│   ├── compile_vae_dla.cpp             # v8 Quad-Core 576x576 (--num-mdla=1) 6-stage WanVAE compiler
│   ├── compile_linear_dla.cpp          # Legacy single-DLA Split-K4/N2 compiler (ver=2)
│   ├── build_qwen21_npu.py             # Legacy single-DLA model builder + GGUF/SafeTensors quantization utils
│   └── build_vae_npu.py                # BF16->FP16 WanVAE exporter + 6-stage DLA builder
├── runtime/
│   ├── mtk_npu890_qwen21.hpp           # Pure-C++ v8.0 Quad-Core MDLA 5.5 runtime (ver=1/2/3 compatible!)
│   ├── qwen21_latent_preview.h         # Calibrated 64ch -> 2x2x3 RGB grid-free per-step draft preview (<1.5ms CPU)
│   └── stable-diffusion-cpp-npu890.patch  # Clean #ifdef SD_MEDIATEK_NPU890 + preview patch for stable-diffusion.cpp
├── scripts/
│   ├── build_android_sd_cli.sh         # Android NDK ARM64 cross-compile script
│   └── gen.sh                          # 1-command CLI generator script
└── assets/                             # Unedited on-device sample outputs & app UI captures
```

---

## Quick Start / Reproduction

### 1. Compile Host AOT Compilers & Generate v8.0 Quad-Core `.dla` Artifacts
```bash
# Install NeuroPilot SDK v8_0_10 via Google LiteRT MediaTek wheel
python3 -m venv .venv && source .venv/bin/activate
pip install numpy ai-edge-litert-sdk-mediatek==2.4.1
SDK_BASE=$(python3 -c 'import ai_edge_litert_sdk_mediatek, os; print(os.path.dirname(ai_edge_litert_sdk_mediatek.__file__) + "/data/v8_0_10")')
SDK_INC="$SDK_BASE/host/include"; SDK_LIB="$SDK_BASE/host/lib"

g++ -O2 compiler/compile_linear_tp4.cpp -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_linear_tp4
g++ -O2 compiler/compile_attn_dla.cpp   -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_attn_dla
g++ -O2 compiler/compile_vae_dla.cpp    -I"$SDK_INC" -L"$SDK_LIB" -lneuron_adapter -Wl,-rpath,"$SDK_LIB" -o compile_vae_dla

# 1) Compile Quad-Core Head-Parallel Attention DLAs (4 x H=8 = 32 heads on MDLA cores 0..3)
mkdir -p out/attn_dla
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8 1152 1152 128 out/attn_dla/attn_1c_h8_1152.dla 1
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8 1536 1536 128 out/attn_dla/attn_1c_h8_1536.dla 1
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8  512 2560 128 out/attn_dla/attn_1c_h8_q512_2560.dla 1
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8  560 3360 128 out/attn_dla/attn_1c_h8_q560_3360.dla 1
LD_LIBRARY_PATH="$SDK_LIB" MTKNN_ADAPTER_DLA_PLATFORM=mt6991 ./compile_attn_dla 8 1088 4352 128 out/attn_dla/attn_1c_h8_q1088_4352.dla 1

# 2) Compile Quad-Core 576x576 (36x36 latent) 6-stage WanVAE Decoder DLAs (~484 MB)
python3 compiler/build_vae_npu.py --vae qwen_image_2.1_vae_bf16.safetensors --compiler ./compile_vae_dla --sdk-lib "$SDK_LIB" --out-dir out/vae_576_1c_dla

# 3) Compile Quad-Core TP4 (ver=3, 512 shards) 8-Step Ultra and/or 4-Step Turbo
python3 compiler/build_qwen21_tp4.py \
  --gguf qwen-image-2.1-step90000-Q8_0.gguf \
  --lora chatrlabs-omni-turbo-8step-fp32.safetensors \
  --compiler ./compile_linear_tp4 --sdk-lib "$SDK_LIB" \
  --out-dir out --dla-name dla_1152_i8_8step --bits 8 --workers 10
```

### 2. Build `sd-cli-npu890` & Native Android APK (`QwenNpuStudio-v8.apk`)
```bash
git clone https://github.com/leejet/stable-diffusion.cpp
(cd stable-diffusion.cpp && git checkout c92d73c408515c94beef32161bb5960764fde7a0)
./scripts/build_android_sd_cli.sh ./stable-diffusion.cpp /path/to/android-ndk-r27c

./android-app/build_apk.sh \
  ./stable-diffusion.cpp/build-android-npu/bin/sd-cli-npu890 \
  "$SDK_BASE/usdk/lib64/libneuronusdk_adapter.mtk.so" \
  QwenNpuStudio-v8.apk

adb install -r -g QwenNpuStudio-v8.apk
```

---

## License

MIT License (for the NPU 890 compiler, runtime integration, and Android Studio app; upstream `stable-diffusion.cpp` and model weights remain subject to their respective licenses).
