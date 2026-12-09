# Qwen-Image-2.1 — Pure C++ Quad-Core MediaTek NPU 890 Engine & Android Studio App (v10.0)

Low-level AOT compiler, pure-C++ **Quad-Core MDLA 5.5** runtime, **Hybrid Smooth-INT4 (`27.03 dB` near-lossless, `5.1 GB`)**, **RAM-Guarded Auto-Pinning**, calibrated **`<1.5ms` live per-step latent preview**, immediate **`5.0 GB` Qwen3VL-8B RAM reclamation**, and an ultra-basic, lightweight, zero-idle-GPU Android app (`Qwen Studio v10.0`) that runs **`Qwen-Image-2.1-Uncensored-Omni` (15B DiT)** — **Hybrid Smooth-INT4 (3-Step Turbo / 4-Step Balanced)**, **Full INT8 (4-Step / 8-Step 1K)**, and **Undistilled Base Q8_0 CFG 5.0** — with unified **Text + Inline Image Attachment (`-r`)** directly on **MediaTek Dimensity 9400 (`MT6991` / NPU 890 / 4× MDLA 5.5 cores, 7 MB L1 SRAM)** via the public `NeuronAdapter` C API, integrated into [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).

Tested end-to-end on a stock (non-rooted) **OPPO Find X8 (`CPH2651`, Dimensity 9400, 16 GB RAM, Android 17)** — **`0.00 FPS` / `0%` GPU idle (`14.5 MB` Graphics RAM)**, **`+0.0°C` battery delta** on 3-step Hybrid Smooth-INT4 (`36.7°C → 36.7°C`), **8.88–9.93 GB free RAM** during generation, **5.03× faster Native 1K** (`23m 35s` → **`4m 41s`**), **7.41× faster 1K Attention** (`122.9s` → **`16.59s/step`**), and **`38.54 dB` FP32-parity NPU WanVAE (`v13.7`)** matching desktop GPU reference histograms (`R/G/B: [0..255]`, `A: 255.0`).

---

## v13.7 Breakthrough: Zero-Underflow NPU WanVAE (`38.54 dB` vs FP32) + `vae-fix`

- **Root-Cause Elimination of Washed-Out Colors & Border Vignette**: Legacy `compile_vae_dla.cpp` carried progressive feature down-scaling (`S_cur = 1/4 → 1/16 → 1/256 → 1/2048`) into stages `s3/s4`, pushing `op_rmsnorm` squared activations below IEEE FP16 normal range (`< eps = 6.1035e-5f`) and crushing RGB outputs into `[30..233]` with `A = 233..251` edge vignetting.
- **Unscaled Stream (`S_cur = 1.0`) + Exact Power-of-2 RMSNorm Gain (`K = 2.0f`)**: Profiling true FP32 WanVAE activations confirmed decoder `absmax <= 219` (`rms <= 38`, `300×` below FP16 max `65,504`) and encoder `absmax <= 318` (`rms <= 48`). Removing all `S_cur` down-scaling and folding `K = 2.0f` directly into `1/sqrt(C)` and `gamma` (`0` extra ops, `0` mantissa rounding) raises minimum `K²·mean(x²)` to **695× above `eps`** while preserving **7–11.5× overflow headroom**.
- **Native Diffusers `vae-fix` FP16 Support**: `compiler/build_vae_npu.py` and `compiler/build_vae_enc_npu.py` now accept both ComfyUI (`BF16`/`F16`) and Diffusers `vae-fix` (`F16`) safetensors directly (preserving full 10-bit FP16 mantissa precision) and compile all 6 stages in parallel in `~15s`.
- **Verified Silicon Parity (`OPPO Find X8`)**:
  - Round-trip NPU Encode (`0.90s`) + NPU Decode (`4.17s`, **11.5× faster** than CPU FP32's `58.1s`): **`38.54 dB PSNR / MAE 1.78`** vs CPU FP32, **`23.28 dB`** vs GPU reference (matching CPU FP32's `23.29 dB` to `0.01 dB`!), full **`R/G/B [0..255]`**, **`A = 255.0`**, zero fog and zero border vignette across 512px, 768×512, 1024×1024 QuadCore, and Image Editing (`-r`).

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

## v10.0 Breakthrough: Hybrid Smooth-INT4 (`27.03 dB`) + RAM-Guarded Auto-Pin + Ultra-Basic Omni UI

### 1. Data-Driven Hybrid Smooth-INT4 (`ver=3`, `5.1 GB`, Zero Runtime ABI Changes)
Profiling all 32 DiT layers of `Qwen-Image-2.1` on real `MT6991` silicon revealed two key facts:
- **Why naive full-INT4 degrades**: Entry/exit layers (`L01/L02 down = 16.5%`, `L31 gate = 21.9%`) have severe weight kurtosis, and quantizing Attention `qkv` to INT4 amplifies noise exponentially inside `softmax(QK^T / sqrt(d))`, causing crunchy textures and color-dot artifacts (`21.15 dB`).
- **Bit-exact `SYMM4` on MDLA 5.5**: `NEURON_EXT_TENSOR_QUANT4_SYMM_PER_CHANNEL` (`[-8, +7]` signed 4-bit) achieves **`cosine = 0.9999999–1.0000000`** on real `MT6991` silicon, cuts `.dla` size by **50.0%**, runs `gp` **7% faster** than INT8 (`20.12 ms` vs `21.56 ms`), and cuts cold file read time by **4.5–5.1×** (`8 ms` vs `44 ms`).
- **Hybrid Smooth-INT4 v2 Precision Map (`compiler/build_qwen21_tp4.py --hybrid-i4`)**:
  - **100% Attention (`qkv + out`)** and **Entry/Exit Anchors (`L00..L05`, `L26..L31`)** stay in BF16-grade **INT8 (`8A8W_o16`)** for crisp eyes, smooth bokeh, and zero color artifacts.
  - **Middle Body FFN (`L06..L25 gp + down`)** uses **exact bit-equivalent SwiGLU Dual-Scaling (`W_up /= s_k`, `W_down *= s_k`)** + **std-anchored 20-step MSE `SYMM4 [-8, +7]`** (`8A4W_o16`).
  - Result: **`27.03 dB` PSNR vs Full INT8 (`MAE = 7.21/255`)** at 4-step (`25.25 dB` at 3-step), **1.4 GB smaller** (`5.1 GB` vs `6.5 GB`), **`+0.0°C` battery delta** on 3-step (`36.7°C → 36.7°C`), and drops straight into the existing `ver=3` runtime!
- **RAM-Guarded Auto-Pin (`SD_MTK_NPU_AUTO_PIN_MB=4200`)**: Keeps loaded layers pinned across steps **strictly while `MemAvailable >= 4.2 GB`** (automatically capping to prevent APU CMA pressure or Android LMKD OOM), cutting multi-step `load` overhead by **25–40%** and freeing 100% of slots before WanVAE decode (`9.9 GB` free RAM!).

| Full INT8 (`6.5 GB`, `4-step T1`) | **v10.0 Hybrid Smooth-INT4 (`5.1 GB`, `4-step T1`)** | **v10.0 Hybrid Smooth-INT4 (`5.1 GB`, `3-step T2`)** |
|:---:|:---:|:---:|
| ![v8 512 quadcore](assets/v8_512_cat_quadcore.png) | ![v10 hybrid i4 4s](assets/v10_512_hybrid_i4.png) | ![v10 hybrid i4 3s](assets/v10_512_hybrid_i4_3step.png) |
| *Reference Full INT8 · 6.5 GB* | ***`27.03 dB` vs INT8 • `+0.2°C` • `9.93 GB` free*** | ***`25.25 dB` vs INT8 • `+0.0°C` (`36.7°C`) • `47.4s`*** |

---

## Native Android App (`Qwen Studio v10.0` — Ultra-Basic Omni UI · Inline Image Attach · 0.00 FPS Idle · 5-Mode Switcher)

Redesigned for maximum simplicity, zero idle battery drain, and full Qwen-Image-2.1 Omni text+image understanding:
- **Zero-Idle-Heat Architecture (`0.00 FPS` idle — `0` frames rendered in 5s, `0%` GPU, `14.5 MB` Graphics RAM, `93.9 MB` PSS)**: Single clean screen with ZERO bottom tab bar, ZERO store carousels, ZERO `filter: blur()`, and ZERO idle CSS animations (`1 Hz` LTPO AMOLED friendly). Lightweight `transform`-only AI border activates **strictly while generating**.
- **Unified Gemini-Style Prompt Bar + Inline `[🖼]` Image Attachment**: Tap `[🖼]` right inside the prompt pill to attach any photo (`-r`) for editing/style-transfer/inpainting (auto-shows thumbnail chip and switches CTA to `Sửa`), or tap `Sửa ảnh này` below any generated result for iterative edits.
- **1-Tap 5-Version Model Switcher**: Switch instantly in the top-left header pill between **`INT4 Siêu Tốc · Mát (3st)`**, **`INT4 Cân Bằng (4st)`**, **`INT8 Nhanh 4-Step`**, **`INT8 Nét 8-Step (1K)`**, and **`Studio Base (CFG 5)`**.
- **Immediate `5.0 GB` RAM Reclamation + Live Step Drafts + Dynamic Island**: Releases `Qwen3VL-8B` right after prompt encoding, renders `<1.5ms` grid-free step drafts (`S1..SN / LIVE`), keeps a full-screen pinch/pan/swipe-to-dismiss Gesture Lightbox + native Share, and drives official Android 16/17 `PROMOTED_ONGOING` Live Alerts on OPPO Find X8's Dynamic Island.

| Ultra-Basic Main Screen (`0.00 FPS` Idle) | 5-Version Model Switcher | Inline Image Attach (`-r`) | 120fps Gallery |
|:---:|:---:|:---:|:---:|
| ![App Main](assets/app_ui_main.png) | ![App Models](assets/app_ui_models.png) | ![App Attached](assets/app_ui_attached.png) | ![App Gallery](assets/app_ui_gallery.png) |
| *`0.00 FPS` idle · Gemini prompt bar* | *1-tap INT4 / INT8 / Base picker* | *Inline `[🖼]` photo attach + `Sửa`* | *Cached grid + Gesture Lightbox* |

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
| **v10.0 `512×512` 3-Step Hybrid Smooth-INT4 (`TAYLOR=2`, `AUTO_PIN`)** | **47.44s** *(+0.0°C @ 36.7°C)* | **40.69s** | **4.66s** | **1.18s** | **5.04s** | **8.88 GB** | **25.25 dB vs INT8 (5.1 GB)** |
| **v10.0 `512×512` 4-Step Hybrid Smooth-INT4 (`TAYLOR=1`, `AUTO_PIN`)** | **66.69s** *(+0.2°C @ 36.9°C)* | **59.42s** | **4.68s** | **1.10s** | **5.31s** | **9.93 GB** | **27.03 dB Near-Lossless (5.1 GB)** |
| **v8.0 `512×512` 4-Step Exact (Quad-Core `TAYLOR=0`)** | **48.96s** | **42.96s** | **5.25–5.73s** | **1.27–1.87s** | **4.74s** | 7.8 GB | **29.88 dB vs v5** |
| **v8.0 `512×512` 4-Step Balanced (Quad-Core `TAYLOR=1`)** | **41.91s** | **35.62s** | 5.75s | 1.85s | **5.19s** | 7.8 GB | **34.91 dB (Lossless)** |
| **v8.0 `512×512` 3-Step Turbo (Quad-Core `TAYLOR=2`)** | **31.54s** *(37.5°C)* | **25.09s** | 5.89s | 1.87s | **5.23s** | 7.8 GB | **29.99 dB** |
| v6 `1024×1024` Native 1K 8-Step (pre Q-Tiling) | 1415.0s *(23m 35s)* | 1342.0s | 30.4s | 122.9s | 54.27s *(9 tiles)* | 8.98 GB | Ref 1K |
| **v8.0 `1024×1024` Native 1K 8-Step Quad-Core (`TAYLOR=1`)** | **281.53s *(4m 41s)*** | **260.89s** | **14.79s *(2.05×)*** | **16.59s *(7.41×!)*** | **18.64s *(NPU 8.83s!)*** | **8.61 GB** | **Crisp 1K, 0 seams!** |

---

## Repository Layout

```text
├── android-app/                        # Native Android Studio APK (QwenNpuStudio-v10.apk, builds in 2s!)
│   ├── AndroidManifest.xml             # versionCode 13 / versionName 10.0, POST_PROMOTED_NOTIFICATIONS, Share provider
│   ├── build_apk.sh                    # aapt2 + javac + d8 + zipalign + apksigner script (with 64-bit .so guard)
│   ├── assets/ui/index.html            # Ultra-Basic Single-Screen Omni UI (0.00 FPS idle, inline image attach, 5-mode picker)
│   ├── res/                            # Adaptive Quad-Core Q SVG icon + monochrome Dynamic Island icon + M3 theme
│   └── src/com/npu890/qwenstudio/      # MainActivity, GenerationService (Live Updates + AUTO_PIN), TelemetryHelper, ImageShareProvider
├── compiler/
│   ├── compile_linear_tp4.cpp          # Quad-Core TP4 AOT compiler (8A8W INT8 + bit-exact SYMM4 [-8,+7] INT4)
│   ├── build_qwen21_tp4.py             # Split-N4 / Split-K4 sharder + --hybrid-i4 (SwiGLU Dual-Scaling + 20-step std-MSE)
│   ├── compile_attn_dla.cpp            # Quad-Core Head-Parallel (H=8, --num-mdla=1) Q-Tiled L1 Attn compiler
│   ├── compile_vae_dla.cpp             # Quad-Core 576x576 (--num-mdla=1) 6-stage WanVAE compiler
│   ├── compile_linear_dla.cpp          # Legacy single-DLA Split-K4/N2 compiler (ver=2)
│   ├── build_qwen21_npu.py             # Legacy single-DLA model builder + GGUF/SafeTensors quantization utils
│   └── build_vae_npu.py                # BF16->FP16 WanVAE exporter + 6-stage DLA builder
├── runtime/
│   ├── mtk_npu890_qwen21.hpp           # Pure-C++ Quad-Core MDLA 5.5 runtime (ver=1/2/3 + RAM-Guarded Auto-Pin!)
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

# 3a) Compile Hybrid Smooth-INT4 (27.03 dB, 5.1 GB, Fast & Cool) 4-Step Turbo
python3 compiler/build_qwen21_tp4.py \
  --gguf qwen-image-2.1-step90000-Q8_0.gguf \
  --lora chatrlabs-omni-turbo-4step-fp32.safetensors \
  --compiler ./compile_linear_tp4 --sdk-lib "$SDK_LIB" \
  --out-dir out --dla-name dla_1152_i4_turbo --hybrid-i4 --workers 10

# 3b) Compile Full INT8 Quad-Core TP4 (6.5 GB) 8-Step Ultra and/or 4-Step Turbo
python3 compiler/build_qwen21_tp4.py \
  --gguf qwen-image-2.1-step90000-Q8_0.gguf \
  --lora chatrlabs-omni-turbo-8step-fp32.safetensors \
  --compiler ./compile_linear_tp4 --sdk-lib "$SDK_LIB" \
  --out-dir out --dla-name dla_1152_i8_8step --bits 8 --workers 10
```

### 2. Build `sd-cli-npu890` & Native Android APK (`QwenNpuStudio-v10.apk`)
```bash
git clone https://github.com/leejet/stable-diffusion.cpp
(cd stable-diffusion.cpp && git checkout c92d73c408515c94beef32161bb5960764fde7a0)
./scripts/build_android_sd_cli.sh ./stable-diffusion.cpp /path/to/android-ndk-r27c

./android-app/build_apk.sh \
  ./stable-diffusion.cpp/build-android-npu/bin/sd-cli-npu890 \
  "$SDK_BASE/usdk/lib64/libneuronusdk_adapter.mtk.so" \
  QwenNpuStudio-v10.apk

adb install -r -g QwenNpuStudio-v10.apk
```

---

## License

MIT License (for the NPU 890 compiler, runtime integration, and Android Studio app; upstream `stable-diffusion.cpp` and model weights remain subject to their respective licenses).
