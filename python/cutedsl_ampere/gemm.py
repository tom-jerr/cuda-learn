"""Ampere/Ada (SM80/SM89) Dense FP16 Tensor Core GEMM in Python CuTe DSL (v2 SOL-tuned).

Computes C[M, N] = A[M, K] @ B[N, K]^T (TN layout: A, B K-major; C N-major).
Optimizations verified by SASS inspection:
  - Warp-level SM80 MMA (`mma.sync.m16n8k16`) with FP32 or FP16 accumulator
  - Multi-stage `cp.async.cg` (128-bit) GMEM->SMEM pipeline
  - Compile-time stage-unrolled mainloop: eliminates dynamic SMEM stage modulo &
    swizzle address recomputation (SHF/LOP3/IMAD hoisted out of inner loop)
  - Register-level k-block prefetch (`ldmatrix.x4`) overlapped with HMMA
  - Swizzled CTA rasterization for L2 cache locality
  - SMEM-staged 128-bit coalesced epilogue (overlaid on A/B SMEM)
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple, Type

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync, warp

from cutedsl_ampere.bench_utils import (
    GpuArray,
    benchmark_cuda,
    cublas_gemm_bench,
    inspect_cubin,
    make_dump_dir,
    query_gpu_info,
)


class AmpereDenseGemm:
    """Parameterized Ampere/Ada TN FP16 GEMM kernel in CuTe DSL."""

    def __init__(
        self,
        cta_tiler: Tuple[int, int, int] = (128, 256, 32),
        warp_layout: Tuple[int, int, int] = (2, 4, 1),
        num_stages: int = 3,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        raster_group: int = 8,
    ):
        self.bM, self.bN, self.bK = cta_tiler
        self.cta_tiler = cta_tiler
        self.warp_layout = warp_layout  # warp_layout = (wM, wN, wK) 表示把多少个 warp 排布在 (M, N, K) 三个维度上
        self.num_stages = num_stages
        self.acc_dtype = acc_dtype
        self.raster_group = (
            raster_group  # 控制 Thread Block (CTA) 在输出矩阵 C 上的发射顺序
        )
        self.num_threads = warp_layout[0] * warp_layout[1] * warp_layout[2] * 32
        assert self.num_stages >= 2
        assert self.bK in (32, 64)
        assert self.bM % (warp_layout[0] * 16) == 0
        assert self.bN % (warp_layout[1] * 16) == 0

    def _make_smem_layout_ab(self, rows: int, cols: int, stages: int):
        # get_tensor(..., swizzle=sw) applies swizzle in BYTES (base_bits=4 -> 16B).
        sw_bits = 3 if cols >= 64 else 2
        atom_k = 64 if cols >= 64 else 32
        sw = cute.make_swizzle(sw_bits, 4, 3)
        """拆开看 3 个参数（以 rows=128, cols=64, stages=3 为例）：
            atom = (8, 64):(64, 1)（一块“砖”）：
                8 行 × 64 列、行主序（512 个 FP16 = 1024 字节），正好匹配 Swizzle<3,4,3> 的一个完整无 bank-conflict 周期。
            (rows, cols, stages) = (128, 64, 3)（目标总尺寸）：
                mode 0 需要铺 128 / 8 = 16 块砖；
                mode 1 需要铺 64 / 64 = 1 块砖；
                mode 2（pipeline stage 维）atom 原来没有这一维，自动补 1，铺 3 份。
            (0, 1, 2)（砖块在内存里的排列顺序 / order，数值越小 stride 越小、排在越内层）：
                先沿 mode 0（rows）连续摆 16 块砖 → stride = 512（即 1 块砖的大小），占 16 × 512 = 8192 个元素；
                再沿 mode 1（cols）摆（如果 cols=128 就有 2 块，stride = 8192）；
                最后沿 mode 2（stages）摆 3 份 → stride = 8192（整个 stage 的大小）
        """
        atom = cute.make_layout((8, atom_k), stride=(atom_k, 1))
        layout = cute.tile_to_shape(atom, (rows, cols, stages), (0, 1, 2))
        return layout, sw

    def _make_smem_layout_c(self):
        # sC 是 epilogue 复用 sA/sB 的 SMEM
        # 16B-aligned padded row-major staging buffer for epilogue C[bM, bN]
        # (+8 FP16 = +16B stride padding avoids bank conflicts and keeps 128-bit alignment).
        return cute.make_layout((self.bM, self.bN), stride=(self.bN + 8, 1))

    def _make_gmem_tiled_copy(self, atom, cols_k: int):
        """GMEM->SMEM block 维度的 copy 沿连续 K 维合并访存."""
        thr_k = cols_k // 8  # 一行需要多少个线程，一个线程执行 128 bit copy = 8 个 FP16
        thr_m = self.num_threads // thr_k  # 一共搬几行
        thr_layout = cute.make_layout((thr_m, thr_k), stride=(thr_k, 1))
        val_layout = cute.make_layout(
            (1, 8)  # 每个线程持有的 8 个值按 1 行 × 8 列 排布（与 K 维连续方向一致）
        )
        return cute.make_tiled_copy_tv(atom, thr_layout, val_layout)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K: cutlass.Int32,
    ):
        K_aligned = cute.assume(K, divby=64)
        N_aligned = cute.assume(N, divby=64)
        mA = cute.make_tensor(
            a_ptr, cute.make_layout((M, K_aligned), stride=(K_aligned, 1))
        )
        mB = cute.make_tensor(
            b_ptr, cute.make_layout((N_aligned, K_aligned), stride=(K_aligned, 1))
        )
        mC = cute.make_tensor(
            c_ptr, cute.make_layout((M, N_aligned), stride=(N_aligned, 1))
        )

        sA_layout, sA_sw = self._make_smem_layout_ab(self.bM, self.bK, self.num_stages)
        sB_layout, sB_sw = self._make_smem_layout_ab(self.bN, self.bK, self.num_stages)
        sC_layout = self._make_smem_layout_c()

        atom_g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        tiled_copy_A = self._make_gmem_tiled_copy(atom_g2s, self.bK)
        tiled_copy_B = self._make_gmem_tiled_copy(atom_g2s, self.bK)

        atom_s2g = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        thr_n_c = min(self.bN // 8, self.num_threads)  # N major
        thr_m_c = self.num_threads // thr_n_c
        tiled_copy_C = cute.make_tiled_copy_tv(
            atom_s2g,
            cute.make_layout((thr_m_c, thr_n_c), stride=(thr_n_c, 1)),
            cute.make_layout((1, 8)),  # 128 bit N major
        )

        mma_op = warp.MmaF16BF16Op(
            cutlass.Float16, self.acc_dtype, (16, 8, 16)
        )  # M 16 N 8 K 16
        perm_mnk = (
            self.warp_layout[0] * 16,
            self.warp_layout[1] * 16,  # 为了跑满 ldmatrix.x4，N 必须凑够 16
            16,
        )
        tiled_mma = cute.make_tiled_mma(
            mma_op, cute.make_layout(self.warp_layout), permutation_mnk=perm_mnk
        )

        grid_m = (M + self.bM - 1) // self.bM
        grid_n = (N + self.bN - 1) // self.bN
        rf = self.raster_group
        if grid_n < rf:
            rf = 1
        grid_dim = (grid_m * rf, (grid_n + rf - 1) // rf, 1)

        self.kernel(
            mA,
            mB,
            mC,
            sA_layout,
            sA_sw,
            sB_layout,
            sB_sw,
            sC_layout,
            tiled_copy_A,
            tiled_copy_B,
            tiled_copy_C,
            tiled_mma,
            grid_m,
            grid_n,
            rf,
        ).launch(grid=grid_dim, block=(self.num_threads, 1, 1))

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sA_layout: cute.Layout,
        sA_sw: cute.Swizzle,
        sB_layout: cute.Layout,
        sB_sw: cute.Swizzle,
        sC_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_copy_C: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        grid_m: cutlass.Int32,
        grid_n: cutlass.Int32,
        raster_factor: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # Swizzled CTA rasterization for L2 reuse
        tile_m = bidx // raster_factor
        tile_n = bidy * raster_factor + (bidx % raster_factor)

        if tile_m < grid_m and tile_n < grid_n:
            gA = cute.local_tile(mA, (self.bM, self.bK), (tile_m, None))
            gB = cute.local_tile(mB, (self.bN, self.bK), (tile_n, None))
            gC = cute.local_tile(mC, (self.bM, self.bN), (tile_m, tile_n))
            gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
            gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
            gC = cute.make_tensor(gC.iterator.align(16), gC.layout)

            @cute.struct
            class SharedAB:
                a: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(sA_layout)], 128
                ]
                b: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, cute.cosize(sB_layout)], 128
                ]

            @cute.struct
            class SharedC:
                c: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float16, self.bM * (self.bN + 8)], 128
                ]

            smem = utils.SmemAllocator()
            storage = smem.allocate(
                max(SharedAB.size_in_bytes(), SharedC.size_in_bytes()),
                byte_alignment=128,
            )
            sA = SharedAB(storage).a.get_tensor(sA_layout, swizzle=sA_sw)
            sB = SharedAB(storage).b.get_tensor(sB_layout, swizzle=sB_sw)
            sC = SharedC(storage).c.get_tensor(sC_layout)

            thr_copy_A = tiled_copy_A.get_slice(tidx)
            thr_copy_B = tiled_copy_B.get_slice(tidx)
            tAgA = thr_copy_A.partition_S(gA)
            tAsA = thr_copy_A.partition_D(sA)
            tBgB = thr_copy_B.partition_S(gB)
            tBsB = thr_copy_B.partition_D(sB)

            k_tile_count = cute.size(tAgA, mode=[3])
            num_stages = self.num_stages

            # Prologue: prefetch (num_stages - 1) K-tiles into SMEM
            for stage in cutlass.range(num_stages - 1, unroll_full=True):
                if stage < k_tile_count:
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, None, stage],
                        tAsA[None, None, None, stage],
                    )
                    cute.copy(
                        tiled_copy_B,
                        tBgB[None, None, None, stage],
                        tBsB[None, None, None, stage],
                    )
                cute.arch.cp_async_commit_group()

            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)  # (MMA, MMA_M, MMA_K, PIPE)
            tCsB = thr_mma.partition_B(sB)  # (MMA, MMA_N, MMA_K, PIPE)
            tCsC = thr_mma.partition_C(sC)  # (MMA, MMA_M, MMA_N)
            tCgC = thr_mma.partition_C(gC)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrC = tiled_mma.make_fragment_C(tCgC)
            tCrC.fill(0.0)

            atom_s2r_A = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16
            )
            atom_s2r_B = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16
            )
            tiled_s2r_A = cute.make_tiled_copy_A(atom_s2r_A, tiled_mma)
            tiled_s2r_B = cute.make_tiled_copy_B(atom_s2r_B, tiled_mma)
            thr_s2r_A = tiled_s2r_A.get_slice(tidx)
            thr_s2r_B = tiled_s2r_B.get_slice(tidx)
            tCsA_v = thr_s2r_A.partition_S(
                sA
            )  # 按 ldmatrix 的源端视角切分 SMEM：每个 lane 只需要拿到一行 16B 的起始 SMEM 地址，形状为 (CPY, CPY_M/N, CPY_K, PIPE)
            tCrA_v = thr_s2r_A.retile(
                tCrA
            )  # 已有寄存器 tCrA/tCrB 的视图，使其形状匹配 mma (CPY, CPY_M/N, CPY_K)
            tCsB_v = thr_s2r_B.partition_S(sB)
            tCrB_v = thr_s2r_B.retile(tCrB)

            num_k_block = cute.size(tCrA, mode=[2])

            # Wait for stage 0 and prefetch k_block 0 into registers
            cute.arch.cp_async_wait_group(num_stages - 2)
            cute.arch.sync_threads()
            cute.copy(tiled_s2r_A, tCsA_v[None, None, 0, 0], tCrA_v[None, None, 0])
            cute.copy(tiled_s2r_B, tCsB_v[None, None, 0, 0], tCrB_v[None, None, 0])

            # Fast steady-state mainloop: unrolled by num_stages so all SMEM stage
            # indices and XOR-swizzled base addresses are compile-time constants!
            # No predicate branches inside steady state: runs while
            # k_tile + (num_stages - 1) < k_tile_count.
            steady_tiles = k_tile_count - (num_stages - 1)
            full_groups = steady_tiles // num_stages
            k_base = cutlass.Int32(0)
            """
            cute.copy(tiled_s2r_B, tCsB_v[..., k, s], tCrB_v[..., k]) 用 ldmatrix.x4 往里写
            cute.gemm(..., tCrB[..., k], ...)
            """
            for _ in range(full_groups):
                for s in cutlass.range(num_stages, unroll_full=True):
                    read_s = s
                    next_read_s = (s + 1) % num_stages
                    write_s = (s + num_stages - 1) % num_stages
                    k_fetch = k_base + s + (num_stages - 1)

                    for k_block in cutlass.range(num_k_block, unroll_full=True):
                        if k_block == num_k_block - 1:
                            cute.arch.cp_async_wait_group(num_stages - 2)
                            cute.arch.sync_threads()

                        k_next = (k_block + 1) % num_k_block
                        s_for_load = (
                            next_read_s if k_block == num_k_block - 1 else read_s
                        )

                        cute.copy(
                            tiled_s2r_A,
                            tCsA_v[None, None, k_next, s_for_load],
                            tCrA_v[None, None, k_next],
                        )
                        cute.copy(
                            tiled_s2r_B,
                            tCsB_v[None, None, k_next, s_for_load],
                            tCrB_v[None, None, k_next],
                        )

                        if k_block == 0:
                            cute.copy(
                                tiled_copy_A,
                                tAgA[None, None, None, k_fetch],
                                tAsA[None, None, None, write_s],
                            )
                            cute.copy(
                                tiled_copy_B,
                                tBgB[None, None, None, k_fetch],
                                tBsB[None, None, None, write_s],
                            )
                            cute.arch.cp_async_commit_group()

                        cute.gemm(
                            tiled_mma,
                            tCrC,
                            tCrA[None, None, k_block],
                            tCrB[None, None, k_block],
                            tCrC,
                        )
                k_base = k_base + num_stages

            # Epilogue tail for remaining K-tiles (drains prefetched stages)
            rem_tiles = k_tile_count - k_base
            smem_read = cutlass.Int32(0)
            smem_write = cutlass.Int32(num_stages - 1)
            for r in range(rem_tiles):
                k_fetch = k_base + r + (num_stages - 1)
                for k_block in cutlass.range(num_k_block, unroll_full=True):
                    if k_block == num_k_block - 1:
                        cute.arch.cp_async_wait_group(num_stages - 2)
                        cute.arch.sync_threads()

                    k_next = (k_block + 1) % num_k_block
                    read_s = smem_read
                    if k_block == num_k_block - 1:
                        read_s = smem_read + 1
                        if read_s == num_stages:
                            read_s = 0

                    if r + 1 < rem_tiles or k_block < num_k_block - 1:
                        cute.copy(
                            tiled_s2r_A,
                            tCsA_v[None, None, k_next, read_s],
                            tCrA_v[None, None, k_next],
                        )
                        cute.copy(
                            tiled_s2r_B,
                            tCsB_v[None, None, k_next, read_s],
                            tCrB_v[None, None, k_next],
                        )

                    if k_block == 0:
                        if k_fetch < k_tile_count:
                            cute.copy(
                                tiled_copy_A,
                                tAgA[None, None, None, k_fetch],
                                tAsA[None, None, None, smem_write],
                            )
                            cute.copy(
                                tiled_copy_B,
                                tBgB[None, None, None, k_fetch],
                                tBsB[None, None, None, smem_write],
                            )
                        cute.arch.cp_async_commit_group()
                        smem_write = smem_write + 1
                        if smem_write == num_stages:
                            smem_write = 0

                    cute.gemm(
                        tiled_mma,
                        tCrC,
                        tCrA[None, None, k_block],
                        tCrB[None, None, k_block],
                        tCrC,
                    )
                smem_read = smem_read + 1
                if smem_read == num_stages:
                    smem_read = 0

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Epilogue: RMEM -> SMEM -> coalesced 128-bit GMEM
            tCrD = cute.make_rmem_tensor_like(tCrC, cutlass.Float16)
            tCrD.store(tCrC.load().to(cutlass.Float16))
            cute.autovec_copy(
                tCrD, tCsC
            )  # 把每个线程的 tCrD 自动向量化（STS.32）写进加了 +8 padding 的 sC（无 bank conflict
            cute.arch.sync_threads()

            thr_copy_C = tiled_copy_C.get_slice(tidx)
            tCsC_ep = thr_copy_C.partition_S(sC)
            tCgC_ep = thr_copy_C.partition_D(gC)
            tCrC_ep = cute.make_rmem_tensor_like(
                tCgC_ep
            )  # 分配中转用的 128-bit FP16 寄存器
            cute.copy(tiled_copy_C, tCsC_ep, tCrC_ep)
            cute.copy(tiled_copy_C, tCrC_ep, tCgC_ep)


def verify_and_bench(
    M: int,
    N: int,
    K: int,
    cta_tiler=(128, 256, 64),
    warp_layout=(2, 4, 1),
    num_stages=2,
    acc_mode="fp32",
    raster_group=8,
    check=True,
    profile_sass=True,
    zeros=False,
):
    acc_dtype = cutlass.Float32 if acc_mode == "fp32" else cutlass.Float16
    gemm = AmpereDenseGemm(cta_tiler, warp_layout, num_stages, acc_dtype, raster_group)

    if zeros:
        dA = GpuArray.zeros((M, K), np.float16)
        dB = GpuArray.zeros((N, K), np.float16)
    else:
        rng = np.random.default_rng(42)
        hA = (rng.standard_normal((M, K)) * 0.25).astype(np.float16)
        hB = (rng.standard_normal((N, K)) * 0.25).astype(np.float16)
        dA = GpuArray.from_numpy(hA)
        dB = GpuArray.from_numpy(hB)
    dC = GpuArray.zeros((M, N), np.float16)

    pA = dA.cute_ptr(cutlass.Float16, 16)
    pB = dB.cute_ptr(cutlass.Float16, 16)
    pC = dC.cute_ptr(cutlass.Float16, 16)

    dump_dir = make_dump_dir("gemm_") if profile_sass else ""
    opts = f"--keep-cubin --dump-dir {dump_dir}" if profile_sass else ""
    compiled = cute.compile(gemm, pA, pB, pC, M, N, K, options=opts)

    if check and not zeros:
        compiled(pA, pB, pC, M, N, K)
        out = dC.to_numpy()
        check_m = min(M, 128)
        ref = (hA[:check_m].astype(np.float32) @ hB.astype(np.float32).T).astype(
            np.float16
        )
        max_err = float(
            np.max(np.abs(out[:check_m].astype(np.float32) - ref.astype(np.float32)))
        )
        rel_err = max_err / (float(np.max(np.abs(ref.astype(np.float32)))) + 1e-6)
        tol = 0.05 if acc_mode == "fp16" else 0.01
        assert rel_err < tol, (
            f"Accuracy check failed: max_err={max_err}, rel_err={rel_err}"
        )
    else:
        max_err, rel_err = 0.0, 0.0

    flops = 2.0 * M * N * K
    res = benchmark_cuda(
        lambda: compiled(pA, pB, pC, M, N, K), flops=flops, warmup=15, iters=60
    )
    sass = inspect_cubin(dump_dir) if profile_sass else {}
    return res, sass, max_err, rel_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=4096)
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--acc", choices=["fp32", "fp16", "both"], default="both")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    info = query_gpu_info()
    print(
        f"GPU: {info['name']} ({info['cc']}), {info['sms']} SMs, SMEM/SM={info['smem_per_sm'] // 1024}KB"
    )

    modes = ["fp32", "fp16"] if args.acc == "both" else [args.acc]
    for mode in modes:
        cublas_mode = "fp16_f32acc" if mode == "fp32" else "fp16_f16acc"
        ops_per_sm_clk = 512 if mode == "fp32" else 1024
        cb = cublas_gemm_bench(
            args.M, args.N, args.K, mode=cublas_mode, warmup=15, iters=50
        )
        cb_peak = (
            info["sms"] * ops_per_sm_clk * cb["sm_mhz"] * 1e6 / 1e12
            if cb["sm_mhz"]
            else 0
        )
        print(
            f"\n=== Dense FP16 GEMM v2 ({mode} acc) {args.M}x{args.N}x{args.K} ===\n"
            f"  cuBLAS baseline: {cb['median_ms']:.3f} ms | {cb['tflops']:.2f} TFLOPS "
            f"(clock={cb['sm_mhz']:.0f} MHz, theo={cb_peak:.2f}, SOL={100 * cb['tflops'] / cb_peak:.1f}%)"
        )

        if args.sweep:
            configs = [
                ((128, 256, 32), (2, 4, 1), 3, 8),
                ((256, 128, 32), (4, 2, 1), 3, 8),
                ((128, 256, 64), (2, 4, 1), 2, 8),
                ((256, 128, 64), (4, 2, 1), 2, 8),
                ((128, 128, 64), (2, 2, 1), 3, 8),
                ((128, 128, 64), (4, 2, 1), 3, 8),
                ((128, 128, 32), (2, 2, 1), 3, 8),
                ((64, 128, 32), (2, 2, 1), 4, 8),
                ((128, 64, 32), (2, 2, 1), 4, 8),
            ]
        else:
            configs = [((128, 256, 32), (2, 4, 1), 3, 8)]

        for tiler, wl, st, rg in configs:
            smem_ab = st * (tiler[0] + tiler[1]) * tiler[2] * 2
            smem_c = tiler[0] * tiler[1] * 2
            if max(smem_ab, smem_c) > info["smem_per_block_optin"]:
                continue
            try:
                res, sass, max_err, rel_err = verify_and_bench(
                    args.M,
                    args.N,
                    args.K,
                    tiler,
                    wl,
                    st,
                    mode,
                    rg,
                    check=not args.no_check,
                    profile_sass=True,
                )
                theo = (
                    info["sms"] * ops_per_sm_clk * res["sm_mhz"] * 1e6 / 1e12
                    if res["sm_mhz"]
                    else 0
                )
                sol = 100.0 * res["tflops"] / theo if theo > 0 else 0
                vs_cb = 100.0 * res["tflops"] / cb["tflops"]
                print(
                    f"  tile={tiler} w={wl} st={st} rg={rg} | "
                    f"{res['median_ms']:.3f}ms {res['tflops']:5.2f} TFLOPS "
                    f"(vs cuBLAS={vs_cb:5.1f}%, clk={res['sm_mhz']:.0f}MHz, SOL={sol:5.1f}%) | "
                    f"regs={sass.get('regs')} stack={sass.get('stack')} "
                    f"smem={max(smem_ab, smem_c) // 1024}KB err={max_err:.4f}"
                )
            except Exception as e:
                print(f"  tile={tiler} w={wl} st={st} FAILED: {e}")


if __name__ == "__main__":
    main()
