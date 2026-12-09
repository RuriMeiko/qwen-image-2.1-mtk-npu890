#!/usr/bin/env python3
"""
Build Qwen-Image-2.1 v13 Fused SwiGLU MLP packs:
  --mode pro   : L00,L31 = 16A8W; L01..L30 = 8A8W-ALL (100% INT8 weights, 51.4ms/L!)
  --mode turbo : L00,L31 = 16A8W; L01..L03,L28..L30 = 8A8W-ALL (INT8 anchors);
                 L04..L27 (24 middle layers) = 8A4W-ALL (INT4 weights, 34.7ms/L, 72.6MB/L!)
  QKV and Out stay 100% INT8 in BOTH modes (reused directly from dla_1152_i8_fused!).
"""
import argparse, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_qwen21_npu import parse_gguf, tensor_nbytes, dequant_gguf, SafeTensorsReader, quantize_mse_optimal

NUM_LAYERS = 32

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--sdk-lib", required=True)
    ap.add_argument("--poc-lib", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["studio", "pro", "turbo"], required=True)
    ap.add_argument("--s-chunk", type=int, default=1152)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    ver, kvs, tensors, order, data_start = parse_gguf(args.gguf)
    lora = SafeTensorsReader(args.lora) if args.lora else None
    print(f"Building v13-{args.mode.upper()} Fused-MLP (ver=4, S={args.s_chunk}) -> {args.out_dir}", flush=True)

    s_outs = np.zeros((NUM_LAYERS, 4), dtype=np.float32)

    def compile_one_mlp(wg, sg, s_gate, wu, su, s_up, wd, sd, s_down, w_bits, mid_bits, mid_scale, out_dla, tag):
        M, H = wg.shape
        wg_p = os.path.join(tmp_dir, f"{tag}_wg.bin"); sg_p = os.path.join(tmp_dir, f"{tag}_sg.bin")
        wu_p = os.path.join(tmp_dir, f"{tag}_wu.bin"); su_p = os.path.join(tmp_dir, f"{tag}_su.bin")
        wd_p = os.path.join(tmp_dir, f"{tag}_wd.bin"); sd_p = os.path.join(tmp_dir, f"{tag}_sd.bin")
        wg.tofile(wg_p); sg.tofile(sg_p)
        wu.tofile(wu_p); su.tofile(su_p)
        wd.tofile(wd_p); sd.tofile(sd_p)
        tmp_dla = out_dla + ".tmp"
        env = os.environ.copy()
        env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
        lp = f"{args.poc_lib}:{args.sdk_lib}" if args.poc_lib else args.sdk_lib
        env["LD_LIBRARY_PATH"] = f"{lp}:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [args.compiler, tmp_dla, str(args.s_chunk), str(H), str(M),
               wg_p, sg_p, f"{s_gate:.9e}",
               wu_p, su_p, f"{s_up:.9e}",
               wd_p, sd_p, f"{s_down:.9e}",
               str(w_bits), str(mid_bits), f"{mid_scale:.9e}"]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        for p in (wg_p, sg_p, wu_p, su_p, wd_p, sd_p):
            if os.path.exists(p): os.remove(p)
        if r.returncode != 0:
            if os.path.exists(tmp_dla): os.remove(tmp_dla)
            print(f"COMPILE FAILED {tag}:", r.stdout, r.stderr, flush=True)
            sys.exit(1)
        os.replace(tmp_dla, out_dla)
        return out_dla

    # Fixed synthetic probe to calibrate per-layer mid_norm range safely (avoid clipping!)
    rng = np.random.default_rng(42)
    X_cal = rng.standard_normal((64, 4096)).astype(np.float32) * 1.5
    X_cal[:4] *= 6.0
    a_cal = np.max(np.abs(X_cal), axis=1, keepdims=True) + 1e-8

    t0 = time.time()
    max_inflight = max(args.workers * 2, 16)
    with open(args.gguf, "rb") as fgguf, ThreadPoolExecutor(max_workers=args.workers) as pool:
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
        layer_done = [0] * NUM_LAYERS

        def drain(target):
            while len(inflight) >= target:
                done, _ = wait(list(inflight.keys()), return_when=FIRST_COMPLETED)
                for fut in done:
                    L_idx = inflight.pop(fut)
                    fut.result()
                    layer_done[L_idx] += 1
                    if layer_done[L_idx] == 4:
                        print(f"Layer {L_idx:02d}/31 ready ({time.time()-t0:.1f}s)", flush=True)

        for L in range(NUM_LAYERS):
            pref = f"transformer_blocks.{L}"
            # QKV & Out ALWAYS 8-bit (matches dla_1152_i8_fused!)
            Wqkv = np.concatenate([load_merged(f"{pref}.attn.to_{p}.weight") for p in ("q", "k", "v")], axis=0)
            _, _, s_qkv = quantize_mse_optimal(Wqkv, bits=8); del Wqkv
            s_outs[L, 0] = s_qkv

            Wo = load_merged(f"{pref}.attn.to_out.0.weight")
            _, _, s_o = quantize_mse_optimal(Wo, bits=8); del Wo
            s_outs[L, 1] = s_o

            # Precision policy
            if args.mode == "studio" or L == 0 or L == 31:
                w_bits, mid_bits = 8, 16
            elif args.mode == "turbo" and (4 <= L <= 27):
                w_bits, mid_bits = 4, 8
            else:
                w_bits, mid_bits = 8, 8

            Wg = load_merged(f"{pref}.img_mlp.gate_layer.weight")
            Wu = load_merged(f"{pref}.img_mlp.proj.weight")
            Wd = load_merged(f"{pref}.img_mlp.out.weight")

            # Calibrate mid_scale for mid_bits=8 (headroom 1.8x p99.95, floor 9.0 -> zero saturation!)
            mid_scale = 1.0 / 256.0
            if mid_bits == 8:
                gc = X_cal @ Wg.T; uc = X_cal @ Wu.T
                mc = ((gc / (1.0 + np.exp(-np.clip(gc, -40, 40)))) * uc) / (a_cal * a_cal)
                p999 = float(np.percentile(np.abs(mc), 99.95))
                mid_max = max(p999 * 1.8, 9.0)
                mid_scale = mid_max / 127.0
                del gc, uc, mc

            wq_g, sc_g, s_gate = quantize_mse_optimal(Wg, bits=w_bits); del Wg
            wq_u, sc_u, s_up   = quantize_mse_optimal(Wu, bits=w_bits); del Wu

            ck = Wd.shape[1] // 4
            wd_shards, sd_shards, so_shards = [], [], []
            for c in range(4):
                wq_d, sc_d, so_d = quantize_mse_optimal(np.ascontiguousarray(Wd[:, c*ck:(c+1)*ck]), bits=w_bits)
                wd_shards.append(wq_d); sd_shards.append(sc_d); so_shards.append(so_d)
            del Wd

            s_down_fused = float(max(so_shards)) * 4.0
            s_outs[L, 2] = s_down_fused
            s_outs[L, 3] = 0.0

            cm = wq_g.shape[0] // 4
            for c in range(4):
                drain(max_inflight)
                fut = pool.submit(
                    compile_one_mlp,
                    np.ascontiguousarray(wq_g[c*cm:(c+1)*cm]), np.ascontiguousarray(sc_g[c*cm:(c+1)*cm]), s_gate,
                    np.ascontiguousarray(wq_u[c*cm:(c+1)*cm]), np.ascontiguousarray(sc_u[c*cm:(c+1)*cm]), s_up,
                    wd_shards[c], sd_shards[c], s_down_fused,
                    w_bits, mid_bits, mid_scale,
                    f"{args.out_dir}/L{L:02d}_mlp_c{c}.dla", f"L{L:02d}_mlp_c{c}"
                )
                inflight[fut] = L
            del wq_g, sc_g, wq_u, sc_u, wd_shards, sd_shards

        drain(1)

    os.rmdir(tmp_dir)
    man_path = os.path.join(args.out_dir, "manifest.bin")
    with open(man_path, "wb") as fm:
        fm.write(b"Q21N")
        fm.write(struct.pack("<III", 4, NUM_LAYERS, args.s_chunk))
        fm.write(s_outs.tobytes())
    print(f"DONE v13-{args.mode.upper()} (128 MLP DLAs, ver=4) IN {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
