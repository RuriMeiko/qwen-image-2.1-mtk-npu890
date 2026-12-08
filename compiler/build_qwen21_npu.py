#!/usr/bin/env python3
"""
Build Qwen-Image-2.1 4-Step Turbo BF16-grade 8A8W_o16 (.dla) + Q8_0 shell GGUF
for MediaTek Dimensity 9400 (MT6991 / NPU 890 / MDLA 5.5).
"""
import argparse, json, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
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
        assert f.read(4) == b"GGUF"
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
    if gtype == 0: return numel * 4               # F32
    if gtype in (1, 30): return numel * 2         # F16 / BF16
    if gtype == 2: return (numel // 32) * 18      # Q4_0
    if gtype == 8: return (numel // 32) * 34      # Q8_0
    raise ValueError(f"Unsupported GGUF gtype {gtype}")

def dequant_gguf(raw_bytes, dims, gtype):
    Cin, Cout = dims[0], dims[1]
    if gtype == 8:  # Q8_0: 2B fp16 scale + 32B int8
        n_blocks = (Cout * Cin) // 32
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:].copy().view(np.int8).astype(np.float32)
        return (qs * d).reshape(Cout, Cin)
    if gtype == 2:  # Q4_0
        n_blocks = (Cout * Cin) // 32
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 18)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:]
        lo = (qs & 0x0F).astype(np.int8) - 8
        hi = (qs >> 4).astype(np.int8) - 8
        w = np.empty((n_blocks, 32), dtype=np.float32)
        w[:, :16] = lo * d; w[:, 16:] = hi * d
        return w.reshape(Cout, Cin)
    if gtype == 30:  # BF16
        u16 = np.frombuffer(raw_bytes, dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(Cout, Cin).copy()
    if gtype == 0:  # F32
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(Cout, Cin).copy()
    raise ValueError(f"Unsupported gtype {gtype}")

class SafeTensorsReader:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
            self.data_start = 8 + n
    def read_f32(self, key):
        meta = self.hdr[key]
        s, e = meta["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + s)
            raw = f.read(e - s)
        return np.frombuffer(raw, dtype=np.float32).reshape(meta["shape"]).copy()

def write_shell_gguf(out_path, ver, kvs, tensors, order, data_start, src_path):
    keep = [n for n in order if not n.endswith(OFFLOAD_SUFFIXES)]
    print(f"Writing Q8_0 shell GGUF ({len(keep)} non-NPU tensors) -> {out_path}", flush=True)
    align = 32
    with open(src_path, "rb") as fsrc, open(out_path, "wb") as fdst:
        fdst.write(b"GGUF")
        fdst.write(struct.pack("<IQQ", ver, len(keep), len(kvs)))
        for _, raw in kvs: fdst.write(raw)
        cur_off, offsets = 0, []
        for name in keep:
            dims, gtype, _ = tensors[name]
            nb = name.encode("utf-8")
            fdst.write(struct.pack("<Q", len(nb))); fdst.write(nb)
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

def quantize_mse_optimal(W_f32, bits=8):
    qmax = 127.0 if bits == 8 else 7.0
    ratios = (1.00, 0.96, 0.92, 0.86) if bits == 8 else (1.00, 0.92, 0.85, 0.78, 0.72, 0.66, 0.60, 0.54)
    Cout, Cin = W_f32.shape
    amax = np.max(np.abs(W_f32), axis=1).astype(np.float32)
    best_sc = np.maximum(amax / qmax, 1e-8)
    best_err = np.full(Cout, np.inf, dtype=np.float32)
    chunk = 1024
    for r0 in range(0, Cout, chunk):
        r1 = min(r0 + chunk, Cout)
        W, am = W_f32[r0:r1], amax[r0:r1]
        b_err, b_sc = best_err[r0:r1], best_sc[r0:r1]
        for ratio in ratios:
            sc = np.maximum((am * ratio) / qmax, 1e-8)
            q = np.clip(np.rint(W / sc[:, None]), -qmax, qmax)
            diff = W - q * sc[:, None]
            err = np.sum(diff * diff, axis=1)
            mask = err < b_err
            b_err[mask] = err[mask]; b_sc[mask] = sc[mask]
        best_err[r0:r1], best_sc[r0:r1] = b_err, b_sc
    wq = np.clip(np.rint(W_f32 / best_sc[:, None]), -qmax, qmax).astype(np.int8)
    row_l2 = np.empty(Cout, dtype=np.float32)
    for r0 in range(0, Cout, chunk):
        r1 = min(r0 + chunk, Cout)
        dq = wq[r0:r1].astype(np.float32) * best_sc[r0:r1, None]
        row_l2[r0:r1] = np.sqrt(np.sum(dq * dq, axis=1))
    s_out = max(float(5.5 * np.max(row_l2)) / 32767.0, 1e-7)
    return wq, best_sc, s_out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora", default="", help="Optional Turbo LoRA safetensors; omit for undistilled Base model")
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--sdk-lib", required=True)
    ap.add_argument("--poc-lib", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dla-name", default="", help="Custom output subdir name (default: dla_<S>_i<bits>)")
    ap.add_argument("--skip-shell", action="store_true")
    ap.add_argument("--bits", type=int, default=8, choices=[4, 8])
    ap.add_argument("--h-chunk", type=int, default=36)
    ap.add_argument("--w-chunk", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--adb-serial", default="")
    ap.add_argument("--adb-remote-dir", default="")
    args = ap.parse_args()

    subdir = args.dla_name if args.dla_name else f"dla_{args.h_chunk * args.w_chunk}_i{args.bits}"
    dla_dir = os.path.join(args.out_dir, subdir)
    os.makedirs(dla_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "tmp_bins")
    os.makedirs(tmp_dir, exist_ok=True)

    ver, kvs, tensors, order, data_start = parse_gguf(args.gguf)
    if not args.skip_shell:
        shell_path = os.path.join(args.out_dir, f"qwen21_shell_i{args.bits}.gguf")
        if not os.path.exists(shell_path):
            write_shell_gguf(shell_path, ver, kvs, tensors, order, data_start, args.gguf)

    lora = SafeTensorsReader(args.lora) if args.lora else None
    print(f"Building {subdir} (bits={args.bits}, lora={'NONE (Base Undistilled)' if lora is None else os.path.basename(args.lora)})", flush=True)
    s_outs = np.zeros((NUM_LAYERS, 4), dtype=np.float32)
    sout_cache_path = os.path.join(dla_dir, "s_outs_cache.json")
    sout_cache = {}
    if os.path.exists(sout_cache_path):
        with open(sout_cache_path, "r") as fc:
            sout_cache = json.load(fc)

    def run_compiler(wq, scales, s_out, out_dla, tag):
        if os.path.exists(out_dla) and os.path.getsize(out_dla) > 1024 * 1024:
            return s_out
        Cout, Cin = wq.shape
        wq_p = os.path.join(tmp_dir, f"{tag}_wq.bin")
        sc_p = os.path.join(tmp_dir, f"{tag}_sc.bin")
        tmp_dla = out_dla + ".tmp"
        wq.tofile(wq_p); scales.tofile(sc_p)
        env = os.environ.copy()
        env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
        lp = f"{args.poc_lib}:{args.sdk_lib}" if args.poc_lib else args.sdk_lib
        env["LD_LIBRARY_PATH"] = f"{lp}:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [args.compiler, tmp_dla, str(args.h_chunk), str(args.w_chunk), str(Cin), str(Cout),
               wq_p, sc_p, f"{s_out:.9e}", str(args.bits)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        os.remove(wq_p); os.remove(sc_p)
        if r.returncode != 0:
            if os.path.exists(tmp_dla): os.remove(tmp_dla)
            print(f"COMPILE FAILED {tag}:", r.stdout, r.stderr, flush=True)
            sys.exit(1)
        os.replace(tmp_dla, out_dla)
        return s_out

    def push_and_clean_layer(L_idx):
        if not args.adb_remote_dir:
            return
        files = [f"{dla_dir}/L{L_idx:02d}_{s}.dla" for s in ("qkv", "out", "gp", "down")]
        cmd = ["adb"]
        if args.adb_serial:
            cmd += ["-s", args.adb_serial]
        cmd += ["push"] + files + [args.adb_remote_dir + "/"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"ADB PUSH FAILED L{L_idx:02d}:", r.stdout, r.stderr, flush=True)
            sys.exit(1)
        with open(f"{dla_dir}/L{L_idx:02d}.pushed", "w") as fp:
            fp.write("ok\n")
        for f in files:
            if os.path.exists(f):
                os.remove(f)
        print(f"  -> Pushed & freed RAM for Layer {L_idx:02d}/31", flush=True)

    t_all = time.time()
    max_inflight = max(args.workers, 3)
    with open(args.gguf, "rb") as fgguf, \
         ThreadPoolExecutor(max_workers=args.workers) as pool, \
         ThreadPoolExecutor(max_workers=1) as push_pool:
        def load_merged(gguf_name):
            dims, gtype, off = tensors[gguf_name]
            fgguf.seek(data_start + off)
            W = dequant_gguf(fgguf.read(tensor_nbytes(dims, gtype)), dims, gtype)
            if lora is not None:
                base = gguf_name[:-len(".weight")]
                A = lora.read_f32(f"transformer.{base}.lora_A.weight")
                B = lora.read_f32(f"transformer.{base}.lora_B.weight")
                W += B @ A
            return W

        inflight = {}
        push_futs = []
        layer_done = [0] * NUM_LAYERS

        def drain(target_len):
            while len(inflight) > target_len:
                done, _ = wait(list(inflight.keys()), return_when=FIRST_COMPLETED)
                for f in done:
                    L_idx, k_idx = inflight.pop(f)
                    s_outs[L_idx, k_idx] = f.result()
                    layer_done[L_idx] += 1
                    if layer_done[L_idx] == 4:
                        sout_cache[str(L_idx)] = [float(x) for x in s_outs[L_idx]]
                        with open(sout_cache_path, "w") as fc:
                            json.dump(sout_cache, fc)
                        print(f"Layer {L_idx:02d}/31 INT{args.bits} S={args.h_chunk*args.w_chunk} ready (elapsed {time.time()-t_all:.1f}s)", flush=True)
                        if args.adb_remote_dir:
                            push_futs.append(push_pool.submit(push_and_clean_layer, L_idx))

        def submit_op(L_idx, k_idx, wq, sc, so, suffix):
            drain(max_inflight - 1)
            out_dla = f"{dla_dir}/L{L_idx:02d}_{suffix}.dla"
            fut = pool.submit(run_compiler, wq, sc, so, out_dla, f"L{L_idx}_{k_idx}")
            inflight[fut] = (L_idx, k_idx)

        for L in range(NUM_LAYERS):
            if os.path.exists(f"{dla_dir}/L{L:02d}.pushed") and str(L) in sout_cache:
                s_outs[L] = np.array(sout_cache[str(L)], dtype=np.float32)
                print(f"Layer {L:02d}/31 already pushed (cached s_out), skipping.", flush=True)
                continue
            pref = f"transformer_blocks.{L}"

            Wqkv = np.concatenate([load_merged(f"{pref}.attn.to_{p}.weight") for p in ("q", "k", "v")], axis=0)
            wq, sc, so = quantize_mse_optimal(Wqkv, args.bits)
            if L == 0:
                dq = wq.astype(np.float32) * sc[:, None]
                rmse = np.sqrt(np.mean((Wqkv - dq)**2) / np.mean(Wqkv**2)) * 100
                print(f"[INT{args.bits} MSE-Opt L0 QKV] Weight RelRMSE vs Q8_0/BF16 = {rmse:.3f}%!", flush=True)
            del Wqkv
            submit_op(L, 0, wq, sc, so, "qkv")

            Wo = load_merged(f"{pref}.attn.to_out.0.weight")
            wq, sc, so = quantize_mse_optimal(Wo, args.bits); del Wo
            submit_op(L, 1, wq, sc, so, "out")

            Wgp = np.concatenate([load_merged(f"{pref}.img_mlp.gate_layer.weight"),
                                  load_merged(f"{pref}.img_mlp.proj.weight")], axis=0)
            wq, sc, so = quantize_mse_optimal(Wgp, args.bits); del Wgp
            submit_op(L, 2, wq, sc, so, "gp")

            Wd = load_merged(f"{pref}.img_mlp.out.weight")
            wq, sc, so = quantize_mse_optimal(Wd, args.bits); del Wd
            submit_op(L, 3, wq, sc, so, "down")

        drain(0)
        for pf in push_futs:
            pf.result()

    # manifest ver=1: 16A4W_o16 (INT16 in, INT16 out); ver=2: 8A8W_o16 (INT8 in, INT16 out)
    man_ver = 2 if args.bits == 8 else 1
    man_path = os.path.join(dla_dir, "manifest.bin")
    with open(man_path, "wb") as fm:
        fm.write(b"Q21N")
        fm.write(struct.pack("<III", man_ver, NUM_LAYERS, args.h_chunk * args.w_chunk))
        fm.write(s_outs.tobytes())
    if args.adb_remote_dir:
        cmd = ["adb"]
        if args.adb_serial: cmd += ["-s", args.adb_serial]
        cmd += ["push", man_path, args.adb_remote_dir + "/manifest.bin"]
        subprocess.run(cmd, check=True)
    if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
        os.rmdir(tmp_dir)
    print(f"ALL 32 LAYERS INT{args.bits} (ver={man_ver}) COMPILED & PUSHED IN {time.time()-t_all:.1f}s -> {dla_dir}", flush=True)

if __name__ == "__main__":
    main()
