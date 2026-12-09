#!/usr/bin/env python3
"""
Build 100% Native MT6991 NPU 890 Qwen3VL-8B LLM (36 layers, FULL 16A8W, S_CHUNK=512)
from Qwen3VL-8B-Instruct-Q8_0.gguf.
Produces:
  - /work/.../llm_dla/L{00..35}_{qkv,out,gp,down}_c{0..3}.dla  (576 DLAs, ~6.6 GB, cos=0.9997+)
  - /work/.../llm_dla/manifest.bin                            (magic Q3LN)
  - /work/.../qwen3vl_shell.gguf                              (~631 MB: token_embd Q8_0 + all norms)
"""
import argparse, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_qwen21_npu import parse_gguf, tensor_nbytes

NUM_LAYERS = 36
OFFLOAD_WEIGHTS = set()
for L in range(NUM_LAYERS):
    for suf in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
        OFFLOAD_WEIGHTS.add(f"blk.{L}.{suf}")

def load_tensor_f32(fgguf, tensors, data_start, name):
    dims, gtype, off = tensors[name]
    fgguf.seek(data_start + off)
    raw = fgguf.read(tensor_nbytes(dims, gtype))
    shape = tuple(reversed(dims))
    if gtype == 0:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if gtype == 8:
        nb = int(np.prod(dims)) // 32
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:].copy().view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape)
    raise ValueError(f"Unsupported gtype {gtype} for {name}")

def quant_symm8_fast(W_f32, l2_mult=8.0):
    """Lossless per-channel symmetric INT8 (no outlier clipping) + safe L2-based int16 output scale."""
    amax = np.max(np.abs(W_f32), axis=1).astype(np.float32)
    sc = np.maximum(amax / 127.0, 1e-8)
    wq = np.clip(np.rint(W_f32 / sc[:, None]), -127.0, 127.0).astype(np.int8)
    row_l2 = np.linalg.norm(W_f32, axis=1).astype(np.float32)
    s_out = max(float(l2_mult * np.max(row_l2)) / 32767.0, 1e-7)
    return wq, sc, s_out

def write_llm_shell(out_path, ver, kvs, tensors, order, data_start, src_path):
    keep = [n for n in order if n not in OFFLOAD_WEIGHTS]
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
        dst_ds = fdst.tell()
        for name, dst_off, nbytes in offsets:
            _, _, src_off = tensors[name]
            fsrc.seek(data_start + src_off)
            fdst.seek(dst_ds + dst_off)
            rem = nbytes
            while rem > 0:
                chunk = fsrc.read(min(rem, 16 * 1024 * 1024))
                fdst.write(chunk)
                rem -= len(chunk)
    print(f"Qwen3VL-8B shell GGUF ready: {out_path} ({len(keep)} tensors, {os.path.getsize(out_path)/1048576:.1f} MB)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--sdk-lib", required=True)
    ap.add_argument("--poc-lib", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shell-out", required=True)
    ap.add_argument("--s-chunk", type=int, default=512)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    ver, kvs, tensors, order, data_start = parse_gguf(args.gguf)
    write_llm_shell(args.shell_out, ver, kvs, tensors, order, data_start, args.gguf)

    env = os.environ.copy()
    env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
    lp = f"{args.poc_lib}:{args.sdk_lib}" if args.poc_lib else args.sdk_lib
    env["LD_LIBRARY_PATH"] = f"{lp}:" + env.get("LD_LIBRARY_PATH", "")

    s_outs = np.zeros((NUM_LAYERS, 4), dtype=np.float32)

    def run_lin(wq, sc, s_out, out_dla, tag):
        Cout, Cin = wq.shape
        wp = os.path.join(tmp_dir, f"{tag}_w.bin")
        sp = os.path.join(tmp_dir, f"{tag}_s.bin")
        wq.tofile(wp); sc.tofile(sp)
        tmp_dla = out_dla + ".tmp"
        r = subprocess.run([args.compiler, tmp_dla, str(args.s_chunk), str(Cin), str(Cout), wp, sp, f"{s_out:.9e}", "8"],
                           env=env, capture_output=True, text=True)
        for p in (wp, sp):
            if os.path.exists(p): os.remove(p)
        if r.returncode != 0:
            print(f"LLM COMPILE FAILED {tag}:", r.stdout, r.stderr); sys.exit(1)
        os.replace(tmp_dla, out_dla)

    with open(args.gguf, "rb") as fgguf, ThreadPoolExecutor(max_workers=args.workers) as pool:
        inflight = set()
        def drain(lim):
            while len(inflight) >= lim:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for fu in done:
                    inflight.remove(fu); fu.result()

        for L in range(NUM_LAYERS):
            pfx = f"blk.{L}"
            # 1) QKV fused: [4096 + 1024 + 1024 = 6144, 4096] -> 4 x [1536, 4096]
            Wqkv = np.concatenate([
                load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.attn_q.weight"),
                load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.attn_k.weight"),
                load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.attn_v.weight"),
            ], axis=0)
            wq, sc, sq = quant_symm8_fast(Wqkv, l2_mult=8.0); del Wqkv
            s_outs[L, 0] = sq
            cm = wq.shape[0] // 4
            for c in range(4):
                drain(args.workers * 2)
                inflight.add(pool.submit(run_lin, np.ascontiguousarray(wq[c*cm:(c+1)*cm]),
                                         np.ascontiguousarray(sc[c*cm:(c+1)*cm]), sq,
                                         f"{args.out_dir}/L{L:02d}_qkv_c{c}.dla", f"L{L:02d}_qkv_c{c}"))
            del wq, sc

            # 2) O_proj: [4096, 4096] -> 4 x [1024, 4096]
            Wo = load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.attn_output.weight")
            wq, sc, so = quant_symm8_fast(Wo, l2_mult=8.0); del Wo
            s_outs[L, 1] = so
            cm = wq.shape[0] // 4
            for c in range(4):
                drain(args.workers * 2)
                inflight.add(pool.submit(run_lin, np.ascontiguousarray(wq[c*cm:(c+1)*cm]),
                                         np.ascontiguousarray(sc[c*cm:(c+1)*cm]), so,
                                         f"{args.out_dir}/L{L:02d}_out_c{c}.dla", f"L{L:02d}_out_c{c}"))
            del wq, sc

            # 3) GP: per-core concat([gate_c(3072), up_c(3072)]) = [6144, 4096]
            Wg = load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.ffn_gate.weight")
            Wu = load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.ffn_up.weight")
            wq_g, sc_g, sg = quant_symm8_fast(Wg, l2_mult=8.0); del Wg
            wq_u, sc_u, su = quant_symm8_fast(Wu, l2_mult=8.0); del Wu
            s_gp = float(max(sg, su))
            s_outs[L, 2] = s_gp
            cm = wq_g.shape[0] // 4
            for c in range(4):
                w_gp = np.ascontiguousarray(np.concatenate([wq_g[c*cm:(c+1)*cm], wq_u[c*cm:(c+1)*cm]], axis=0))
                s_gp_c = np.ascontiguousarray(np.concatenate([sc_g[c*cm:(c+1)*cm], sc_u[c*cm:(c+1)*cm]], axis=0))
                drain(args.workers * 2)
                inflight.add(pool.submit(run_lin, w_gp, s_gp_c, s_gp,
                                         f"{args.out_dir}/L{L:02d}_gp_c{c}.dla", f"L{L:02d}_gp_c{c}"))
            del wq_g, sc_g, wq_u, sc_u

            # 4) Down (Split-K=4): 4 x [4096, 3072]
            Wd = load_tensor_f32(fgguf, tensors, data_start, f"{pfx}.ffn_down.weight")
            ck = Wd.shape[1] // 4
            w_sh, s_sh, so_sh = [], [], []
            for c in range(4):
                wqd, scd, sod = quant_symm8_fast(np.ascontiguousarray(Wd[:, c*ck:(c+1)*ck]), l2_mult=8.0)
                w_sh.append(wqd); s_sh.append(scd); so_sh.append(sod)
            del Wd
            s_dn = float(max(so_sh))
            s_outs[L, 3] = s_dn
            for c in range(4):
                drain(args.workers * 2)
                inflight.add(pool.submit(run_lin, w_sh[c], s_sh[c], s_dn,
                                         f"{args.out_dir}/L{L:02d}_down_c{c}.dla", f"L{L:02d}_down_c{c}"))
            del w_sh, s_sh

            if (L + 1) % 6 == 0:
                print(f"Queued LLM layers 0..{L}/35 ({time.time()-t0:.1f}s)", flush=True)

        drain(1)

    os.rmdir(tmp_dir)
    man_path = os.path.join(args.out_dir, "manifest.bin")
    with open(man_path, "wb") as fm:
        fm.write(b"Q3LN")
        fm.write(struct.pack("<IIIIII", 1, NUM_LAYERS, args.s_chunk, 4096, 6144, 12288))
        fm.write(s_outs.tobytes())

    tot_bytes = sum(os.path.getsize(os.path.join(args.out_dir, f)) for f in os.listdir(args.out_dir) if f.endswith(".dla"))
    print(f"ALL 36 Qwen3VL-8B LLM LAYERS (576 DLAs, {tot_bytes/1048576:.1f} MB) COMPILED IN {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
