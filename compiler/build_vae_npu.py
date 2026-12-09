#!/usr/bin/env python3
"""
Export Qwen-Image-2.1 WanVAE safetensors decoder weights (ComfyUI BF16/F16 or Diffusers vae-fix F16/BF16)
to FP16 OHWI and compile all 6 MT6991 NPU 890 stages (vae_s0a.dla .. vae_s4.dla) in parallel.
"""
import argparse, concurrent.futures, json, os, re, struct, subprocess, sys, time
import numpy as np

def normalize_key(k):
    if k.startswith("quant_conv."):      return k.replace("quant_conv.", "conv1.", 1)
    if k.startswith("post_quant_conv."): return k.replace("post_quant_conv.", "conv2.", 1)
    if k.startswith("encoder.conv_in."): return k.replace("encoder.conv_in.", "encoder.conv1.", 1)
    if k.startswith("decoder.conv_in."): return k.replace("decoder.conv_in.", "decoder.conv1.", 1)
    if k.startswith("encoder.norm_out."):return k.replace("encoder.norm_out.", "encoder.head.0.", 1)
    if k.startswith("encoder.conv_out."):return k.replace("encoder.conv_out.", "encoder.head.2.", 1)
    if k.startswith("decoder.norm_out."):return k.replace("decoder.norm_out.", "decoder.head.0.", 1)
    if k.startswith("decoder.conv_out."):return k.replace("decoder.conv_out.", "decoder.head.2.", 1)

    def map_res(sub):
        if sub.startswith("norm1."):         return sub.replace("norm1.", "residual.0.", 1)
        if sub.startswith("conv1."):         return sub.replace("conv1.", "residual.2.", 1)
        if sub.startswith("norm2."):         return sub.replace("norm2.", "residual.3.", 1)
        if sub.startswith("conv2."):         return sub.replace("conv2.", "residual.6.", 1)
        if sub.startswith("conv_shortcut."): return sub.replace("conv_shortcut.", "shortcut.", 1)
        return sub

    m = re.match(r"^(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.+)$", k)
    if m:
        ed, idx, sub = m.groups()
        return f"{ed}.middle.{0 if idx == '0' else 2}.{map_res(sub)}"
    m = re.match(r"^(encoder|decoder)\.mid_block\.attentions\.0\.(.+)$", k)
    if m:
        return f"{m.group(1)}.middle.1.{m.group(2)}"
    m = re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", k)
    if m:
        return f"decoder.upsamples.{m.group(1)}.upsamples.{m.group(2)}.{map_res(m.group(3))}"
    m = re.match(r"^decoder\.up_blocks\.(\d+)\.upsampler\.(.+)$", k)
    if m:
        return f"decoder.upsamples.{m.group(1)}.upsamples.3.{m.group(2)}"
    return k

def read_tensor_f32(raw, dtype, shape):
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError(f"Unsupported dtype: {dtype}")

def export_weights(src, dst):
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data_start = 8 + n
        entries = []
        for raw_k, meta in sorted(hdr.items()):
            if raw_k == "__metadata__": continue
            k = normalize_key(raw_k)
            if not (k.startswith("decoder.") or k.startswith("conv2.")): continue
            if "time_conv" in k: continue
            s, e = meta["data_offsets"]
            f.seek(data_start + s)
            raw = f.read(e - s)
            f32 = read_tensor_f32(raw, meta["dtype"], meta["shape"])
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
    print(f"Exported {len(entries)} FP16 decoder tensors from {src} -> {dst}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True, help="Path to WanVAE safetensors (ComfyUI or Diffusers vae-fix)")
    ap.add_argument("--compiler", required=True, help="Path to compiled compile_vae_dla binary")
    ap.add_argument("--sdk-lib", required=True, help="Path to MediaTek host/lib containing libneuron_adapter.so")
    ap.add_argument("--out-dir", required=True, help="Output directory for vae_dla/ or vae_576_1c_dla/")
    ap.add_argument("--tile-latent", type=int, default=32, choices=[32, 36],
                    help="Latent tile size: 32 (512x512) or 36 (576x576, 4 tiles at 1K)")
    ap.add_argument("--num-mdla", type=int, default=0, choices=[0, 1, 4],
                    help="MDLA cores per tile (0=auto: 4 for 32, 1 for 36)")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    wbin = os.path.join(args.out_dir, "vae_weights_f16.bin")
    export_weights(args.vae, wbin)

    num_mdla = args.num_mdla if args.num_mdla else (1 if args.tile_latent == 36 else 4)
    env = os.environ.copy()
    env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
    env["LD_LIBRARY_PATH"] = f"{args.sdk_lib}:" + env.get("LD_LIBRARY_PATH", "")

    def run_stage(st):
        out_dla = os.path.join(args.out_dir, f"vae_{st}.dla")
        r = subprocess.run([args.compiler, wbin, st, out_dla, str(args.tile_latent), str(num_mdla)], env=env)
        if r.returncode != 0:
            raise RuntimeError(f"Stage {st} failed with code {r.returncode}")
        return out_dla

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_stage, st) for st in ("s0a", "s0b", "s1", "s2", "s3", "s4")]
        for fu in futs: fu.result()

    os.remove(wbin)
    tot = sum(os.path.getsize(os.path.join(args.out_dir, f"vae_{st}.dla")) for st in ("s0a", "s0b", "s1", "s2", "s3", "s4"))
    print(f"All 6 WanVAE Decoder NPU stages ready in {args.out_dir} ({tot/1048576:.2f} MB, mdla={num_mdla}) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
