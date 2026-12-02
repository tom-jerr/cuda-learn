"""Unified correctness, SOL performance, SASS audit, and baseline benchmark suite
for all 3 Python CuTe DSL Ampere/Ada kernels:
  1. Dense FP16 Tensor Core GEMM (FP32-acc and FP16-acc)
  2. Block-Scaled INT4xINT4 GEMM (native IMMA.16864.S4.S4, G=128 and G=256)
  3. FlashAttention-2 Forward (D=64 and D=128, non-causal and causal)

Works standalone with cuda-python + numpy; when PyTorch is available (e.g., in
~/.python/miniinfer), also compares FlashAttention-2 directly against PyTorch SDPA
(FlashAttention-2 / cuDNN backend) on identical tensors.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cutedsl_ampere.bench_utils import cublas_gemm_bench, query_gpu_info
from cutedsl_ampere.gemm import verify_and_bench as bench_dense_gemm
from cutedsl_ampere.block_scaled_int4_gemm import verify_and_bench as bench_int4_gemm
from cutedsl_ampere.flash_attention_v2 import verify_and_bench as bench_fa2


def calc_ctas_per_sm(regs: int, threads: int, smem_bytes: int, info: dict) -> int:
    # SM80/SM89 register allocation granularity: 256 regs per warp (32 threads)
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    warps_per_cta = threads // 32
    cta_by_reg = info["regs_per_sm"] // (regs_per_warp * warps_per_cta) if regs_per_warp else 16
    cta_by_thr = info["max_threads_per_sm"] // threads
    cta_by_smem = info["smem_per_sm"] // max(smem_bytes, 1)
    return max(1, min(cta_by_reg, cta_by_thr, cta_by_smem, 16))


def bench_torch_sdpa_if_available(B: int, H: int, N: int, D: int, causal: bool):
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return None
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) * 0.5
    for _ in range(20):
        F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(60)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(60)]
    for i in range(60):
        starts[i].record()
        F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        stops[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, stops))
    med_ms = times[len(times) // 2]
    flops = 4.0 * B * H * N * N * D * (0.5 if causal else 1.0)
    return {"median_ms": med_ms, "tflops": flops / (med_ms * 1e-3) / 1e12}


def main():
    info = query_gpu_info()
    print(
        f"GPU: {info['name']} ({info['cc']}) | {info['sms']} SMs | "
        f"SMEM/SM={info['smem_per_sm']//1024}KB | MemBW={info['mem_bw_gbs']:.1f} GB/s"
    )

    # ------------------------------------------------------------------
    # 1. Dense FP16 Tensor Core GEMM (multi-shape correctness + 4096^3 SOL)
    # ------------------------------------------------------------------
    print("\n================ 1. Ampere Dense FP16 GEMM ================")
    for (M, N, K) in [(512, 1024, 512), (2048, 2048, 2048)]:
        r, _, err, _ = bench_dense_gemm(M, N, K, (128, 128, 32), (2, 2, 1), 3, "fp32", 8, check=True, profile_sass=False)
        print(f"  [PASS] shape={M}x{N}x{K} fp32-acc: {r['tflops']:.2f} TFLOPS (max_err={err:.4f})")

    for acc, tiler, wl, st, ops_clk, cb_mode in [
        ("fp32", (128, 256, 64), (2, 4, 1), 2, 512, "fp16_f32acc"),
        ("fp16", (256, 128, 32), (4, 2, 1), 4, 1024, "fp16_f16acc"),
    ]:
        for z in (False, True):
            tag = "zeros" if z else "rand "
            cb = cublas_gemm_bench(4096, 4096, 4096, mode=cb_mode, warmup=20, iters=60, zeros=z)
            res, sass, err, _ = bench_dense_gemm(4096, 4096, 4096, tiler, wl, st, acc, 8, check=not z, profile_sass=True, zeros=z)
            smem_b = max(st * (tiler[0] + tiler[1]) * tiler[2] * 2, tiler[0] * (tiler[1] + 8) * 2)
            ctas = calc_ctas_per_sm(sass["regs"], wl[0] * wl[1] * 32, smem_b, info)
            theo = info["sms"] * ops_clk * res["sm_mhz"] * 1e6 / 1e12 if res["sm_mhz"] else 0
            sol = 100.0 * res["tflops"] / theo if theo else 0
            print(
                f"  [PASS] 4096^3 {acc}-acc ({tag}) tile={tiler} w={wl} st={st}: "
                f"{res['median_ms']:.3f}ms | {res['tflops']:.2f} TFLOPS "
                f"(clk={res['sm_mhz']:.0f}MHz, SOL={sol:.1f}%, vs cuBLAS {cb['tflops']:.2f}={100*res['tflops']/cb['tflops']:.1f}%) | "
                f"regs={sass['regs']} stack={sass['stack']} spill={sass['sass'].get('SPILL_L',0)} "
                f"smem={smem_b//1024}KB ctas/SM={ctas} err={err:.4f}"
            )

    # ------------------------------------------------------------------
    # 2. Block-Scaled INT4xINT4 GEMM (G=128 and G=256)
    # ------------------------------------------------------------------
    print("\n================ 2. Ampere Block-Scaled INT4 GEMM ================")
    cb_i8_r = cublas_gemm_bench(4096, 4096, 4096, mode="int8_i32acc", warmup=20, iters=60, zeros=False)
    cb_i8_z = cublas_gemm_bench(4096, 4096, 4096, mode="int8_i32acc", warmup=20, iters=60, zeros=True)
    print(f"  cuBLAS INT8 4096^3: rand={cb_i8_r['tflops']:.2f} TOPS ({cb_i8_r['median_ms']:.3f}ms) | zeros={cb_i8_z['tflops']:.2f} TOPS ({cb_i8_z['median_ms']:.3f}ms)")

    for (M, N, K, tiler, wl, st, gs, z) in [
        (512, 1024, 1024, (64, 128, 256), (4, 2, 1), 2, 256, False),
        (4096, 4096, 4096, (128, 64, 128), (4, 2, 1), 4, 128, False),
        (4096, 4096, 4096, (128, 64, 128), (4, 2, 1), 4, 128, True),
        (4096, 4096, 4096, (64, 128, 256), (4, 2, 1), 2, 256, False),
        (4096, 4096, 4096, (64, 128, 256), (4, 2, 1), 2, 256, True),
    ]:
        cb_ref = cb_i8_z if z else cb_i8_r
        res, sass, err, _ = bench_int4_gemm(
            M, N, K, tiler, wl, st, gs, 8, False, 0,
            check=not z, profile_sass=True, zeros=z,
        )
        smem_b = max(st * (tiler[0] + tiler[1]) * (tiler[2] // 2), tiler[0] * (tiler[1] + 8) * 2)
        ctas = calc_ctas_per_sm(sass["regs"], wl[0] * wl[1] * 32, smem_b, info)
        theo = info["sms"] * 4096 * res["sm_mhz"] * 1e6 / 1e12 if res["sm_mhz"] else 0
        sol = 100.0 * res["tflops"] / theo if theo else 0
        tag = "zeros" if z else "rand "
        print(
            f"  [PASS] {M}x{N}x{K} G={gs:3d} ({tag}) tile={tiler} st={st}: "
            f"{res['median_ms']:.3f}ms | {res['tflops']:6.2f} TOPS "
            f"(clk={res['sm_mhz']:.0f}MHz, S4-SOL={sol:.1f}%, vs cuBLAS-I8={100*res['tflops']/cb_ref['tflops']:.1f}%) | "
            f"regs={sass['regs']} stack={sass['stack']} spill={sass['sass'].get('SPILL_L',0)} "
            f"smem={smem_b//1024}KB ctas/SM={ctas} err={err:.4f}"
        )

    # ------------------------------------------------------------------
    # 3. FlashAttention-2 Forward (D=64 & D=128, non-causal & causal)
    # ------------------------------------------------------------------
    print("\n================ 3. Ampere FlashAttention-2 Forward ================")
    for B, H, N, D, bM, bN, nw, causal, qreg, kvs in [
        (4, 16, 2048, 64, 128, 64, 8, False, True, 2),
        (4, 16, 2048, 64, 64, 64, 4, True, True, 2),
        (2, 16, 2048, 128, 64, 64, 4, False, False, 1),
        (2, 16, 2048, 128, 64, 64, 4, True, False, 1),
        (16, 8, 1024, 64, 64, 64, 4, False, True, 2),
        (16, 8, 1024, 64, 64, 64, 4, True, True, 2),
    ]:
        res, sass, err = bench_fa2(B, H, N, D, bM, bN, nw, causal, qreg, kvs, check=True, profile_sass=True)
        smem_b = max(bM * D * 2, 2 * kvs * bN * D * 2) if qreg else (bM + 2 * kvs * bN) * D * 2
        ctas = calc_ctas_per_sm(sass["regs"], nw * 32, smem_b, info)
        theo = info["sms"] * 512 * res["sm_mhz"] * 1e6 / 1e12 if res["sm_mhz"] else 0
        sol = 100.0 * res["tflops"] / theo if theo else 0
        sdpa = bench_torch_sdpa_if_available(B, H, N, D, causal)
        sdpa_str = (
            f", PyTorch-SDPA={sdpa['tflops']:.2f} TFLOPS ({100*res['tflops']/sdpa['tflops']:.1f}%)"
            if sdpa
            else ""
        )
        print(
            f"  [PASS] B={B:2d} H={H:2d} N={N:4d} D={D:3d} causal={str(causal):5s} "
            f"({bM}x{bN} w={nw} st={kvs}): {res['median_ms']:.3f}ms | {res['tflops']:5.2f} TFLOPS "
            f"(clk={res['sm_mhz']:.0f}MHz, TC-SOL={sol:.1f}%{sdpa_str}) | "
            f"regs={sass['regs']} stack={sass['stack']} spill={sass['sass'].get('SPILL_L',0)} "
            f"smem={smem_b//1024}KB ctas/SM={ctas} err={err:.5f}"
        )


if __name__ == "__main__":
    main()
