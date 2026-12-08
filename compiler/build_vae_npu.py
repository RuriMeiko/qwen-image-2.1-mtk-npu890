#!/usr/bin/env python3
"""
Export Qwen-Image-2.1 WanVAE BF16 safetensors decoder weights to FP16 OHWI
and compile all 6 MT6991 NPU 890 stages (vae_s0a.dla .. vae_s4.dla).
"""
import argparse, json, os, struct, subprocess, sys
import numpy as np

def export_weights(src, dst):
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data_start = 8 + n
        entries = []
        for k, meta in sorted(hdr.items()):
            if k == "__metadata__": continue
            if not (k.startswith("decoder.") or k.startswith("conv2.")): continue
            if "time_conv" in k: continue
            s, e = meta["data_offsets"]
            f.seek(data_start + s)
            raw = f.read(e - s)
            assert meta["dtype"] == "BF16", f"Unexpected dtype {meta['dtype']} for {k}"
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            f32 = (u16 << 16).view(np.float32).reshape(meta["shape"])
            if k.endswith(".weight"):
                if f32.ndim == 5:
                    assert f32.shape[2] == 1, f"Expected singleton temporal dim in {k}: {f32.shape}"
                    f32 = f32[:, :, 0, :, :]
                f32 = np.ascontiguousarray(np.transpose(f32, (0, 2, 3, 1)))  # OIHW -> OHWI
            else:
                f32 = np.ascontiguousarray(f32.reshape(-1))
            entries.append((k, np.clip(f32, -65504.0, 65504.0).astype(np.float16)))
    with open(dst, "wb") as out:
        out.write(struct.pack("<I", len(entries)))
        for k, arr in entries:
            kb = k.encode("utf-8")
            out.write(struct.pack("<I", len(kb)))
            out.write(kb)
            out.write(struct.pack("<I", arr.ndim))
            for d in arr.shape: out.write(struct.pack("<I", d))
            out.write(arr.tobytes())
    print(f"Exported {len(entries)} FP16 decoder tensors -> {dst}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True, help="Path to qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--compiler", required=True, help="Path to compiled compile_vae_dla binary")
    ap.add_argument("--sdk-lib", required=True, help="Path to MediaTek host/lib containing libneuron_adapter.so")
    ap.add_argument("--out-dir", required=True, help="Output directory for vae_dla/ or vae_576_dla/")
    ap.add_argument("--tile-latent", type=int, default=32, choices=[32, 36],
                    help="Latent tile size: 32 (512x512, 1 tile at 512px) or 36 (576x576, 4 tiles at 1K!)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wbin = os.path.join(args.out_dir, "vae_weights_f16.bin")
    export_weights(args.vae, wbin)

    env = os.environ.copy()
    env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
    env["LD_LIBRARY_PATH"] = f"{args.sdk_lib}:" + env.get("LD_LIBRARY_PATH", "")
    for st in ("s0a", "s0b", "s1", "s2", "s3", "s4"):
        out_dla = os.path.join(args.out_dir, f"vae_{st}.dla")
        r = subprocess.run([args.compiler, wbin, st, out_dla, str(args.tile_latent)], env=env)
        if r.returncode != 0:
            sys.exit(r.returncode)
    os.remove(wbin)
    print(f"All 6 WanVAE NPU stages ready in {args.out_dir}")

if __name__ == "__main__":
    main()
