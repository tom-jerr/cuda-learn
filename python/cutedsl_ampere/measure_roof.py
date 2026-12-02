"""Measure exact Tensor Core instruction throughput ceilings on this GPU via CuTe DSL.

Measures pure in-register sustained throughput (no GMEM/SMEM traffic) for:
  1. HMMA.16816.F32 (FP16 inputs, FP32 acc)
  2. HMMA.16816.F16 (FP16 inputs, FP16 acc)
  3. IMMA.16864.S4.S4 (INT4 inputs, INT32 acc)
Also compares against cuBLAS FP16 (F32/F16 acc) and INT8 baselines.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.typing import Float32, Int32, Uint32
from cuda.bindings import driver, runtime

from cutedsl_ampere.bench_utils import (
    GpuArray,
    benchmark_cuda,
    cublas_gemm_bench,
    inspect_cubin,
    make_dump_dir,
    query_gpu_info,
)


@dsl_user_op
def mma_m16n8k64_s4(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    res_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    out = llvm.inline_asm(
        res_ty,
        [
            Int32(a0).ir_value(loc=loc, ip=ip),
            Int32(a1).ir_value(loc=loc, ip=ip),
            Int32(a2).ir_value(loc=loc, ip=ip),
            Int32(a3).ir_value(loc=loc, ip=ip),
            Int32(b0).ir_value(loc=loc, ip=ip),
            Int32(b1).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(c2).ir_value(loc=loc, ip=ip),
            Int32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    res_ty = llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()])
    out = llvm.inline_asm(
        res_ty,
        [
            Int32(a0).ir_value(loc=loc, ip=ip),
            Int32(a1).ir_value(loc=loc, ip=ip),
            Int32(a2).ir_value(loc=loc, ip=ip),
            Int32(a3).ir_value(loc=loc, ip=ip),
            Int32(b0).ir_value(loc=loc, ip=ip),
            Int32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def mma_m16n8k16_f16(a0, a1, a2, a3, b0, b1, c0, c1, *, loc=None, ip=None):
    res_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    out = llvm.inline_asm(
        res_ty,
        [
            Int32(a0).ir_value(loc=loc, ip=ip),
            Int32(a1).ir_value(loc=loc, ip=ip),
            Int32(a2).ir_value(loc=loc, ip=ip),
            Int32(a3).ir_value(loc=loc, ip=ip),
            Int32(b0).ir_value(loc=loc, ip=ip),
            Int32(b1).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{$0, $1}, {$2, $3, $4, $5}, {$6, $7}, {$8, $9};",
        "=r,=r,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
    )


ITERS = 4096
UNROLL = 4  # 4 independent accumulators to saturate Tensor Core pipe


@cute.kernel
def roof_s4_kernel(out_ptr: cute.Pointer):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    a0 = Int32(0x11111111) ^ tidx
    a1 = Int32(0x22222222)
    a2 = Int32(0x11111111)
    a3 = Int32(0x22222222)
    b0 = Int32(0x11111111)
    b1 = Int32(0x22222222)
    c0, c1, c2, c3 = Int32(0), Int32(0), Int32(0), Int32(0)
    d0, d1, d2, d3 = Int32(1), Int32(1), Int32(1), Int32(1)
    e0, e1, e2, e3 = Int32(2), Int32(2), Int32(2), Int32(2)
    f0, f1, f2, f3 = Int32(3), Int32(3), Int32(3), Int32(3)
    for _ in range(ITERS):
        c0, c1, c2, c3 = mma_m16n8k64_s4(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
        d0, d1, d2, d3 = mma_m16n8k64_s4(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3)
        e0, e1, e2, e3 = mma_m16n8k64_s4(a0, a1, a2, a3, b0, b1, e0, e1, e2, e3)
        f0, f1, f2, f3 = mma_m16n8k64_s4(a0, a1, a2, a3, b0, b1, f0, f1, f2, f3)
    mOut = cute.make_tensor(out_ptr, cute.make_layout((1024 * 256,)))
    mOut[bidx * 256 + tidx] = c0 + c1 + c2 + c3 + d0 + e0 + f0


@cute.kernel
def roof_f16_f32_kernel(out_ptr: cute.Pointer):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    a0 = Int32(0x3C003C00)
    a1 = Int32(0x3C003C00)
    a2 = Int32(0x3C003C00)
    a3 = Int32(0x3C003C00)
    b0 = Int32(0x3C003C00)
    b1 = Int32(0x3C003C00)
    c0, c1, c2, c3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    e0, e1, e2, e3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    f0, f1, f2, f3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    for _ in range(ITERS):
        c0, c1, c2, c3 = mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
        d0, d1, d2, d3 = mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3)
        e0, e1, e2, e3 = mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, e0, e1, e2, e3)
        f0, f1, f2, f3 = mma_m16n8k16_f32(a0, a1, a2, a3, b0, b1, f0, f1, f2, f3)
    mOut = cute.make_tensor(out_ptr, cute.make_layout((1024 * 256,)))
    mOut[bidx * 256 + tidx] = c0 + c1 + c2 + c3 + d0 + e0 + f0


@cute.kernel
def roof_f16_f16_kernel(out_ptr: cute.Pointer):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    a0 = Int32(0x3C003C00)
    a1 = Int32(0x3C003C00)
    a2 = Int32(0x3C003C00)
    a3 = Int32(0x3C003C00)
    b0 = Int32(0x3C003C00)
    b1 = Int32(0x3C003C00)
    c0, c1 = Int32(0), Int32(0)
    d0, d1 = Int32(0), Int32(0)
    e0, e1 = Int32(0), Int32(0)
    f0, f1 = Int32(0), Int32(0)
    for _ in range(ITERS):
        c0, c1 = mma_m16n8k16_f16(a0, a1, a2, a3, b0, b1, c0, c1)
        d0, d1 = mma_m16n8k16_f16(a0, a1, a2, a3, b0, b1, d0, d1)
        e0, e1 = mma_m16n8k16_f16(a0, a1, a2, a3, b0, b1, e0, e1)
        f0, f1 = mma_m16n8k16_f16(a0, a1, a2, a3, b0, b1, f0, f1)
    mOut = cute.make_tensor(out_ptr, cute.make_layout((1024 * 256,)))
    mOut[bidx * 256 + tidx] = c0 + c1 + d0 + e0 + f0


@cute.jit
def launch_s4(out_ptr: cute.Pointer, blocks: cutlass.Constexpr[int]):
    roof_s4_kernel(out_ptr).launch(grid=(blocks, 1, 1), block=(256, 1, 1))


@cute.jit
def launch_f16_f32(out_ptr: cute.Pointer, blocks: cutlass.Constexpr[int]):
    roof_f16_f32_kernel(out_ptr).launch(grid=(blocks, 1, 1), block=(256, 1, 1))


@cute.jit
def launch_f16_f16(out_ptr: cute.Pointer, blocks: cutlass.Constexpr[int]):
    roof_f16_f16_kernel(out_ptr).launch(grid=(blocks, 1, 1), block=(256, 1, 1))


def main():
    info = query_gpu_info()
    print(f"GPU: {info['name']} ({info['cc']}), {info['sms']} SMs, MemBW={info['mem_bw_gbs']:.1f} GB/s")
    blocks = info["sms"] * 4  # 96 blocks * 8 warps = 768 warps
    warps_total = blocks * 8

    out_i32 = GpuArray.zeros((1024 * 256,), np.int32)
    out_f32 = GpuArray.zeros((1024 * 256,), np.float32)

    for name, fn, ptr, mma_ops in [
        ("HMMA.16816.F32 (FP16->F32)", launch_f16_f32, out_f32.cute_ptr(Float32), 2 * 16 * 8 * 16),
        ("HMMA.16816.F16 (FP16->F16)", launch_f16_f16, out_i32.cute_ptr(Int32), 2 * 16 * 8 * 16),
        ("IMMA.16864.S4  (INT4->S32)", launch_s4, out_i32.cute_ptr(Int32), 2 * 16 * 8 * 64),
    ]:
        compiled = cute.compile(fn, ptr, blocks)
        flops = warps_total * ITERS * UNROLL * mma_ops
        res = benchmark_cuda(lambda: compiled(ptr), flops=flops, warmup=10, iters=30)
        ops_per_sm_clk = (res["tflops"] * 1e12) / (info["sms"] * res["sm_mhz"] * 1e6) if res["sm_mhz"] else 0
        print(
            f"{name:28s}: {res['median_ms']:6.3f} ms | {res['tflops']:6.2f} TFLOPS/TOPS "
            f"(peak {res['tflops_max']:6.2f}) | clock={res['sm_mhz']:.0f} MHz | "
            f"{ops_per_sm_clk:.0f} OPs/SM/clk | {res['power_w']:.1f}W {res['temp_c']:.0f}C"
        )

    print("\n--- cuBLAS 4096x4096x4096 Baselines ---")
    for mode in ["fp16_f32acc", "fp16_f16acc", "int8_i32acc"]:
        r = cublas_gemm_bench(4096, 4096, 4096, mode=mode, warmup=10, iters=30)
        print(
            f"cuBLAS {mode:14s}: {r['median_ms']:6.3f} ms | {r['tflops']:6.2f} TFLOPS/TOPS "
            f"| clock={r['sm_mhz']:.0f} MHz | {r['power_w']:.1f}W"
        )


if __name__ == "__main__":
    main()
