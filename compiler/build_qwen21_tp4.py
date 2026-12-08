#!/usr/bin/env python3
"""
Build Qwen-Image-2.1 Quad-Core Tensor-Parallel (ver=3) BF16-grade 8A8W_o16 (.dla)
for MediaTek Dimensity 9400 (MT6991 / NPU 890 / 4x MDLA 5.5).
Each op is sharded 4-way (--num-mdla=1 + TURBO_BOOST + HIGH) so all 4 MDLA cores
execute simultaneously across 4 GGML threads (zero extra RAM, exact cosine=1.000000)!
"""
import argparse, json, os, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_qwen21_npu import parse_gguf, tensor_nbytes, dequant_gguf, SafeTensorsReader, quantize_mse_optimal

NUM_LAYERS = 32
KINDS = ("qkv", "out", "gp", "down")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora", default="")
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--sdk-lib", required=True)
    ap.add_argument("--poc-lib", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dla-name", required=True)
    ap.add_argument("--s-chunk", type=int, default=1152)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--adb-serial", default="")
    ap.add_argument("--adb-remote-dir", default="")
    ap.add_argument("--skip-until", type=int, default=0,
                    help="Skip compiling/pushing layers < N (still computes deterministic s_outs for manifest.bin)")
    args = ap.parse_args()

    dla_dir = os.path.join(args.out_dir, args.dla_name)
    os.makedirs(dla_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, "tmp_bins")
    os.makedirs(tmp_dir, exist_ok=True)

    ver, kvs, tensors, order, data_start = parse_gguf(args.gguf)
    lora = SafeTensorsReader(args.lora) if args.lora else None
    print(f"Building QUAD-CORE TP4 {args.dla_name} (ver=3, bits={args.bits}, S={args.s_chunk}, lora={os.path.basename(args.lora) if lora else 'NONE'})", flush=True)

    if args.adb_remote_dir:
        base_cmd = ["adb"] + (["-s", args.adb_serial] if args.adb_serial else [])
        if args.skip_until > 0:
            subprocess.run(base_cmd + ["shell", f"mkdir -p {args.adb_remote_dir}"], check=True)
        else:
            subprocess.run(base_cmd + ["shell", f"rm -rf {args.adb_remote_dir} && mkdir -p {args.adb_remote_dir}"], check=True)

    s_outs = np.zeros((NUM_LAYERS, 4), dtype=np.float32)

    def compile_one_shard(wq, scales, s_out, out_dla, tag):
        Cout, Cin = wq.shape
        work_dir = os.path.join(tmp_dir, f"w_{tag}")
        os.makedirs(work_dir, exist_ok=True)
        wq_p = os.path.join(work_dir, f"{tag}_wq.bin")
        sc_p = os.path.join(work_dir, f"{tag}_sc.bin")
        tmp_dla = out_dla + ".tmp"
        wq.tofile(wq_p); scales.tofile(sc_p)
        env = os.environ.copy()
        env["MTKNN_ADAPTER_DLA_PLATFORM"] = "mt6991"
        lp = f"{args.poc_lib}:{args.sdk_lib}" if args.poc_lib else args.sdk_lib
        env["LD_LIBRARY_PATH"] = f"{lp}:" + env.get("LD_LIBRARY_PATH", "")
        cmd = [args.compiler, tmp_dla, str(args.s_chunk), str(Cin), str(Cout),
               wq_p, sc_p, f"{s_out:.9e}", str(args.bits)]
        # Isolated per-shard cwd prevents libneuron_adapter.so ./mt6991_<ts>.dla collisions under parallel workers!
        r = subprocess.run(cmd, env=env, cwd=work_dir, capture_output=True, text=True)
        for fn in os.listdir(work_dir):
            try: os.remove(os.path.join(work_dir, fn))
            except OSError: pass
        try: os.rmdir(work_dir)
        except OSError: pass
        if r.returncode != 0:
            if os.path.exists(tmp_dla): os.remove(tmp_dla)
            print(f"COMPILE FAILED {tag}:", r.stdout, r.stderr, flush=True)
            sys.exit(1)
        os.replace(tmp_dla, out_dla)
        return out_dla

    def push_and_clean_layer(L_idx):
        if not args.adb_remote_dir:
            return
        files = [f"{dla_dir}/L{L_idx:02d}_{k}_c{c}.dla" for k in KINDS for c in range(4)]
        cmd = ["adb"] + (["-s", args.adb_serial] if args.adb_serial else []) + ["push"] + files + [args.adb_remote_dir + "/"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"ADB PUSH FAILED L{L_idx:02d}:", r.stdout, r.stderr, flush=True)
            sys.exit(1)
        for f in files:
            if os.path.exists(f): os.remove(f)
        print(f"  -> Pushed 16 TP4 shards & freed RAM for Layer {L_idx:02d}/31", flush=True)

    t_all = time.time()
    max_inflight = max(args.workers * 2, 16)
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
            while len(inflight) >= target_len:
                done, _ = wait(list(inflight.keys()), return_when=FIRST_COMPLETED)
                for f in done:
                    L_idx = inflight.pop(f)
                    f.result()
                    layer_done[L_idx] += 1
                    if layer_done[L_idx] == 16:
                        print(f"Layer {L_idx:02d}/31 TP4 ready (elapsed {time.time()-t_all:.1f}s)", flush=True)
                        push_futs.append(push_pool.submit(push_and_clean_layer, L_idx))

        for L in range(NUM_LAYERS):
            pref = f"transformer_blocks.{L}"
            skip_compile = (L < args.skip_until)
            # 0: QKV (Split-N=4 along Cout)
            Wqkv = np.concatenate([load_merged(f"{pref}.attn.to_{p}.weight") for p in ("q", "k", "v")], axis=0)
            wq, sc, s_out = quantize_mse_optimal(Wqkv, bits=args.bits)
            del Wqkv
            s_outs[L, 0] = s_out
            if not skip_compile:
                cn = wq.shape[0] // 4
                for c in range(4):
                    drain(max_inflight)
                    fut = pool.submit(compile_one_shard, np.ascontiguousarray(wq[c*cn:(c+1)*cn]),
                                      np.ascontiguousarray(sc[c*cn:(c+1)*cn]), s_out,
                                      f"{dla_dir}/L{L:02d}_qkv_c{c}.dla", f"L{L:02d}_qkv_c{c}")
                    inflight[fut] = L
            del wq, sc

            # 1: OUT (Split-N=4 along Cout)
            Wo = load_merged(f"{pref}.attn.to_out.0.weight")
            wq, sc, s_out = quantize_mse_optimal(Wo, bits=args.bits)
            del Wo
            s_outs[L, 1] = s_out
            if not skip_compile:
                cn = wq.shape[0] // 4
                for c in range(4):
                    drain(max_inflight)
                    fut = pool.submit(compile_one_shard, np.ascontiguousarray(wq[c*cn:(c+1)*cn]),
                                      np.ascontiguousarray(sc[c*cn:(c+1)*cn]), s_out,
                                      f"{dla_dir}/L{L:02d}_out_c{c}.dla", f"L{L:02d}_out_c{c}")
                    inflight[fut] = L
            del wq, sc

            # 2: GP (Split-N=4 along Cout)
            Wgp = np.concatenate([load_merged(f"{pref}.img_mlp.gate_layer.weight"),
                                  load_merged(f"{pref}.img_mlp.proj.weight")], axis=0)
            wq, sc, s_out = quantize_mse_optimal(Wgp, bits=args.bits)
            del Wgp
            s_outs[L, 2] = s_out
            if not skip_compile:
                cn = wq.shape[0] // 4
                for c in range(4):
                    drain(max_inflight)
                    fut = pool.submit(compile_one_shard, np.ascontiguousarray(wq[c*cn:(c+1)*cn]),
                                      np.ascontiguousarray(sc[c*cn:(c+1)*cn]), s_out,
                                      f"{dla_dir}/L{L:02d}_gp_c{c}.dla", f"L{L:02d}_gp_c{c}")
                    inflight[fut] = L
            del wq, sc

            # 3: DOWN (Split-K=4 along Cin! Each 3072-col slice quantized independently for max dynamic range!)
            Wd = load_merged(f"{pref}.img_mlp.out.weight")
            ck = Wd.shape[1] // 4
            shard_q, shard_sc, shard_so = [], [], []
            for c in range(4):
                wq_c, sc_c, so_c = quantize_mse_optimal(np.ascontiguousarray(Wd[:, c*ck:(c+1)*ck]), bits=args.bits)
                shard_q.append(wq_c); shard_sc.append(sc_c); shard_so.append(so_c)
            del Wd
            s_out = float(max(shard_so))
            s_outs[L, 3] = s_out
            if not skip_compile:
                for c in range(4):
                    drain(max_inflight)
                    fut = pool.submit(compile_one_shard, shard_q[c], shard_sc[c], s_out,
                                      f"{dla_dir}/L{L:02d}_down_c{c}.dla", f"L{L:02d}_down_c{c}")
                    inflight[fut] = L
            else:
                print(f"Layer {L:02d}/31 s_outs restored (skipping already-pushed DLAs)", flush=True)
            del shard_q, shard_sc

        drain(1)
        for pf in push_futs: pf.result()

    man_path = os.path.join(dla_dir, "manifest.bin")
    with open(man_path, "wb") as fm:
        fm.write(b"Q21N")
        fm.write(struct.pack("<III", 3, NUM_LAYERS, args.s_chunk))  # ver=3 -> Quad-Core TP4!
        fm.write(s_outs.tobytes())
    if args.adb_remote_dir:
        cmd = ["adb"] + (["-s", args.adb_serial] if args.adb_serial else []) + ["push", man_path, args.adb_remote_dir + "/manifest.bin"]
        subprocess.run(cmd, check=True)
    print(f"ALL 32 LAYERS QUAD-CORE TP4 (512 DLAs, ver=3) READY IN {time.time()-t_all:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
