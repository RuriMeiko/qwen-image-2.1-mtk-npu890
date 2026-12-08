#!/usr/bin/env python3
"""
Build Qwen-Image-2.1-Uncensored-Omni (4-step Turbo) AOT .dla weights + shell GGUF
for MediaTek Dimensity 9400 (MT6991 / NPU 890 / MDLA 5.5).

Features:
  - Merges 4-step Turbo LoRA (scale=1.0) into base Q4_0 GGUF weights
  - Exports compact ~259 MB shell GGUF containing only non-NPU tensors
  - Per-row MSE-optimal symmetric INT4 [-7, 7] weight quantization (~37% lower RelRMSE)
  - Full-sequence S=1152 (36x32) 16A4W compilation (1 dispatch per op for 512x512!)
  - Parallel multi-worker host compilation
"""
import argparse, json, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

NUM_LAYERS = 32
OFFLOAD_SUFFIXES = (
    ".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight", ".attn.to_out.0.weight",
    ".img_mlp.gate_layer.weight", ".img_mlp.proj.weight", ".img_mlp.out.weight",
)

def r_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")

def read_kv_raw(f):
    pos0 = f.tell()
    k = r_str(f)
    vt = struct.unpack("<I", f.read(4))[0]
    def skip(t):
        if t in (0, 1, 7): f.read(1)
        elif t in (2, 3): f.read(2)
        elif t in (4, 5, 6): f.read(4)
        elif t in (10, 11, 12): f.read(8)
        elif t == 8: r_str(f)
        elif t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            for _ in range(ln): skip(et)
    skip(vt)
    pos1 = f.tell()
    f.seek(pos0)
    return k, f.read(pos1 - pos0)

def parse_gguf(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", f"Not a GGUF file: {path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kvs = [read_kv_raw(f) for _ in range(n_kv)]
        tensors, order = {}, []
        for _ in range(n_tensors):
            name = r_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gtype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, gtype, offset)
            order.append(name)
        data_start = (f.tell() + 31) // 32 * 32
    return ver, kvs, tensors, order, data_start

def tensor_nbytes(dims, gtype):
    numel = 1
    for d in dims: numel *= d
    if gtype == 0: return numel * 4
    if gtype in (1, 30): return numel * 2
    if gtype == 2: return (numel // 32) * 18
    raise ValueError(f"Unsupported GGUF tensor type {gtype}")

def dequant_q4_0(raw_bytes, dims):
    Cin, Cout = dims[0], dims[1]
    n_blocks = (Cout * Cin) // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = (qs >> 4).astype(np.int8) - 8
    w = np.empty((n_blocks, 32), dtype=np.float32)
    w[:, :16] = lo * d
    w[:, 16:] = hi * d
    return w.reshape(Cout, Cin)

class SafeTensorsReader:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
            self.data_start = 8 + n
    def read_f32(self, key):
        meta = self.hdr[key]
        assert meta["dtype"] == "F32", f"Expected F32 for {key}, got {meta['dtype']}"
        s, e = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + s)
            raw = f.read(e - s)
        return np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).copy()

def write_shell_gguf(out_path, ver, kvs, tensors, order, data_start, src_path):
    keep = [n for n in order if not n.endswith(OFFLOAD_SUFFIXES)]
    print(f"Writing shell GGUF ({len(keep)} non-NPU tensors) -> {out_path}", flush=True)
    align = 32
    with open(src_path, "rb") as fsrc, open(out_path, "wb") as fdst:
        fdst.write(b"GGUF")
        fdst.write(struct.pack("<IQQ", ver, len(keep), len(kvs)))
        for _, raw in kvs:
            fdst.write(raw)
        cur_off, offsets = 0, []
        for name in keep:
            dims, gtype, _ = tensors[name]
            nb = name.encode("utf-8")
            fdst.write(struct.pack("<Q", len(nb)))
            fdst.write(nb)
            fdst.write(struct.pack("<I", len(dims)))
            for d in dims: fdst.write(struct.pack("<Q", d))
            nbytes = tensor_nbytes(dims, gtype)
            fdst.write(struct.pack("<IQ", gtype, cur_off))
            offsets.append((name, cur_off, nbytes))
            cur_off = (cur_off + nbytes + align - 1) // align * align
        pad = (align - (fdst.tell() % align)) % align
        if pad: fdst.write(b"\x00" * pad)
        dst_data_start = fdst.tell()
        for name, dst_off, nbytes in offsets:
            _, _, src_off = tensors[name]
            fsrc.seek(data_start + src_off)
            fdst.seek(dst_data_start + dst_off)
            fdst.write(fsrc.read(nbytes))
    print(f"Shell GGUF ready: {os.path.getsize(out_path)/1048576:.1f} MB", flush=True)

def quantize_mse_optimal_i4(W_f32):
    Cout, Cin = W_f32.shape
    amax = np.max(np.abs(W_f32), axis=1).astype(np.float32)
    best_sc = np.maximum(amax / 7.0, 1e-8)
    best_err = np.full(Cout, np.inf, dtype=np.float32)
    chunk = 1024
    for r0 in range(0, Cout, chunk):
        r1 = min(r0 + chunk, Cout)
        W, am = W_f32[r0:r1], amax[r0:r1]
        b_err, b_sc = best_err[r0:r1], best_sc[r0:r1]
        for ratio in (1.00, 0.92, 0.85, 0.78, 0.72, 0.66, 0.60, 0.54):
            sc = np.maximum((am * ratio) / 7.0, 1e-8)
            q = np.clip(np.rint(W / sc[:, None]), -7.0, 7.0)
            diff = W - q * sc[:, None]
            err = np.sum(diff * diff, axis=1)
            mask = err < b_err
            b_err[mask] = err[mask]
            b_sc[mask] = sc[mask]
        best_err[r0:r1], best_sc[r0:r1] = b_err, b_sc
    wq = np.clip(np.rint(W_f32 / best_sc[:, None]), -7, 7).astype(np.int8)
    row_l2 = np.empty(Cout, dtype=np.float32)
    for r0 in range(0, Cout, chunk):
        r1 = min(r0 + chunk, Cout)
        dq = wq[r0:r1].astype(np.float32) * best_sc[r0:r1, None]
        row_l2[r0:r1] = np.sqrt(np.sum(dq * dq, axis=1))
    s_out = max(float(5.5 * np.max(row_l2)) / 32767.0, 1e-7)
    return wq, best_sc, s_out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to qwen-image-2.1-step90000-Q4_0.gguf")
    ap.add_argument("--lora", required=True, help="Path to chatrlabs-omni-turbo-4step-fp32.safetensors")
    ap.add_argument("--compiler", required=True, help="Path to compiled compile_linear_dla binary")
    ap.add_argument("--sdk-lib", required=True, help="Path to MediaTek host/lib containing libneuron_adapter.so")
    ap.add_argument("--out-dir", required=True, help="Output directory for dla_1152/ and qwen21_shell.gguf")
    ap.add_argument("--h-chunk", type=int, default=36)
    ap.add_argument("--w-chunk", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    dla_dir = os.path.join(args.out_dir, f"dla_{args.h_chunk * args.w_chunk}")
    os.makedirs(dla_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "tmp_bins")
    os.makedirs(tmp_dir, exist_ok=True)

    ver, kvs, tensors, order, data_start = parse_gguf(args.gguf)
    shell_path = os.path.join(args.out_dir, "qwen21_shell.gguf")
    if not os.path.exists(shell_path):
        write_shell_gguf(shell_path, ver, kvs, tensors, order, data_start, args.gguf)

    lora = SafeTensorsReader(args.lora)
    s_outs = np.zeros((NUM_LAYERS, 4), dtype=np.float32)

    def run_compiler(wq, scales, s_out, out_dla, tag):
        Cout, Cin = wq.shape
        wq_p = os.path.join(tmp_dir, f"{tag}_wq.bin")
        sc_p = os.path.join(tmp_dir, f"{tag}_sc.bin")
        wq.tofile(wq_p); scales.tofile(sc_p)
        env = os.environ.copy()
        env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
        env["LD_LIBRARY_PATH"] = f"{args.sdk_lib}:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [args.compiler, out_dla, str(args.h_chunk), str(args.w_chunk), str(Cin), str(Cout), wq_p, sc_p, f"{s_out:.9e}"]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        os.remove(wq_p); os.remove(sc_p)
        if r.returncode != 0:
            print(f"COMPILE FAILED {tag}:", r.stdout, r.stderr, flush=True)
            sys.exit(1)
        return s_out

    t_all = time.time()
    with open(args.gguf, "rb") as fgguf, ThreadPoolExecutor(max_workers=args.workers) as pool:
        def load_merged(gguf_name):
            dims, gtype, off = tensors[gguf_name]
            fgguf.seek(data_start + off)
            W = dequant_q4_0(fgguf.read(tensor_nbytes(dims, gtype)), dims)
            base = gguf_name[:-len(".weight")]
            A = lora.read_f32(f"transformer.{base}.lora_A.weight")
            B = lora.read_f32(f"transformer.{base}.lora_B.weight")
            W += B @ A
            return W

        for L in range(NUM_LAYERS):
            t0 = time.time()
            pref = f"transformer_blocks.{L}"
            futs = []

            Wqkv = np.concatenate([load_merged(f"{pref}.attn.to_{p}.weight") for p in ("q", "k", "v")], axis=0)
            wq, sc, so = quantize_mse_optimal_i4(Wqkv); del Wqkv
            futs.append((0, pool.submit(run_compiler, wq, sc, so, f"{dla_dir}/L{L:02d}_qkv.dla", f"L{L}_0")))

            Wo = load_merged(f"{pref}.attn.to_out.0.weight")
            wq, sc, so = quantize_mse_optimal_i4(Wo); del Wo
            futs.append((1, pool.submit(run_compiler, wq, sc, so, f"{dla_dir}/L{L:02d}_out.dla", f"L{L}_1")))

            Wgp = np.concatenate([load_merged(f"{pref}.img_mlp.gate_layer.weight"),
                                  load_merged(f"{pref}.img_mlp.proj.weight")], axis=0)
            wq, sc, so = quantize_mse_optimal_i4(Wgp); del Wgp
            futs.append((2, pool.submit(run_compiler, wq, sc, so, f"{dla_dir}/L{L:02d}_gp.dla", f"L{L}_2")))

            Wd = load_merged(f"{pref}.img_mlp.out.weight")
            wq, sc, so = quantize_mse_optimal_i4(Wd); del Wd
            futs.append((3, pool.submit(run_compiler, wq, sc, so, f"{dla_dir}/L{L:02d}_down.dla", f"L{L}_3")))

            for k, fut in futs:
                s_outs[L, k] = fut.result()
            print(f"Layer {L:02d}/31 compiled in {time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(dla_dir, "manifest.bin"), "wb") as fm:
        fm.write(b"Q21N")
        fm.write(struct.pack("<III", 1, NUM_LAYERS, args.h_chunk * args.w_chunk))
        fm.write(s_outs.tobytes())
    os.rmdir(tmp_dir)
    print(f"Done! 32 layers (128 .dla + manifest.bin) compiled in {time.time()-t_all:.1f}s -> {dla_dir}")

if __name__ == "__main__":
    main()
