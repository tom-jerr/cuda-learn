"""Ampere/Ada (SM80/SM89) Block-Scaled INT4 GEMM in Python CuTe DSL (v5 2-CTA/SM SOL-tuned).

Computes group-wise block-scaled INT4xINT4 GEMM:
    C[m, n] = sum_{g=0}^{K/G - 1} (SFA[g, m] * SFB[g, n]) * sum_{k=g*G}^{(g+1)*G - 1} A_s4[m, k] * B_s4[n, k]

v5 combines every winning optimization verified across v1-v4 SASS profiling:
  1. Native Ampere/Ada INT4 Tensor Core MMA (`IMMA.16864.S4.S4`) via inline PTX +
     CuTe DSL `cp.async.cg` + XOR-swizzled SMEM + `ldmatrix.m8n8.x4`.
  2. Zero-cost `RZ` init on group start (`k_block == 0`) — zero fill instructions.
  3. IEEE-754 magic-bias INT32->FP32 conversion (`bitcast_f32(x + 0x4B400000) - 12582912.0f`)
     replaces slow XU `I2FP` with full-rate FP32 pipe (selectable via `fast_cvt`).
  4. Compact live state (no `sfb` prefetch array, 2-slice A/B register double buffer)
     so `64x128x256` (w=4x2, 48KB SMEM) fits in **<= 128 regs/thread, 0 spills -> 2 CTAs/SM (16 warps/SM)**!
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.typing import Float32, Int32

from cutedsl_ampere.bench_utils import (
    GpuArray,
    benchmark_cuda,
    cublas_gemm_bench,
    inspect_cubin,
    make_dump_dir,
    query_gpu_info,
)


@dsl_user_op
def mma_m16n8k64_s4(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    *,
    loc=None,
    ip=None,
):
    """Native Ampere/Ada INT4 Tensor Core MMA: mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32."""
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
        has_side_effects=False,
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
def fast_i32_to_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    """Bit-exact INT32 -> FP32 for |x| <= 2^22 via IADD3 + bitcast + FADD (0 I2FP ops!)."""
    biased_i32 = (Int32(x) + Int32(0x4B400000)).ir_value(loc=loc, ip=ip)
    f_val = llvm.bitcast(T.f32(), biased_i32, loc=loc, ip=ip)
    return Float32(f_val) - Float32(12582912.0)


def pack_int4(arr_i8: np.ndarray) -> np.ndarray:
    """Pack signed int8 values in [-8, 7] along last dim into uint8 (2 nibbles/byte)."""
    assert arr_i8.shape[-1] % 2 == 0
    lo = (arr_i8[..., 0::2].astype(np.int32) & 0xF).astype(np.uint8)
    hi = (arr_i8[..., 1::2].astype(np.int32) & 0xF).astype(np.uint8)
    return (lo | (hi << 4)).astype(np.uint8)


class AmpereBlockScaledInt4Gemm:
    """Parameterized Ampere/Ada Block-Scaled INT4xINT4 GEMM in CuTe DSL (v5)."""

    def __init__(
        self,
        cta_tiler_mnk: Tuple[int, int, int] = (64, 128, 256),
        warp_layout: Tuple[int, int, int] = (4, 2, 1),
        num_stages: int = 2,
        group_size: int = 256,
        raster_group: int = 8,
        fast_cvt: bool = True,
    ):
        self.bM, self.bN, self.bK_s4 = cta_tiler_mnk
        self.group_size = group_size
        self.fast_cvt = fast_cvt
        assert self.bK_s4 in (128, 256)
        assert self.group_size % self.bK_s4 == 0
        self.tiles_per_group = self.group_size // self.bK_s4
        self.bK_u16 = self.bK_s4 // 4
        self.warp_layout = warp_layout
        self.num_stages = num_stages
        self.raster_group = raster_group
        self.num_threads = warp_layout[0] * warp_layout[1] * warp_layout[2] * 32
        assert self.num_stages >= 2
        assert self.bM % (warp_layout[0] * 16) == 0
        assert self.bN % (warp_layout[1] * 16) == 0

    def _make_smem_layout_ab(self, rows: int, cols_u16: int, stages: int):
        sw_bits = 3 if cols_u16 >= 64 else 2
        atom_k = 64 if cols_u16 >= 64 else 32
        sw = cute.make_swizzle(sw_bits, 4, 3)
        atom = cute.make_layout((8, atom_k), stride=(atom_k, 1))
        layout = cute.tile_to_shape(atom, (rows, cols_u16, stages), (0, 1, 2))
        return layout, sw

    def _make_smem_layout_c(self):
        return cute.make_layout((self.bM, self.bN), stride=(self.bN + 8, 1))

    def _make_gmem_tiled_copy(self, atom, cols_u16: int):
        thr_k = cols_u16 // 8
        thr_m = self.num_threads // thr_k
        thr_layout = cute.make_layout((thr_m, thr_k), stride=(thr_k, 1))
        val_layout = cute.make_layout((1, 8))
        return cute.make_tiled_copy_tv(atom, thr_layout, val_layout)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        M: cutlass.Int32,
        N: cutlass.Int32,
        K_s4: cutlass.Int32,
    ):
        K_u16 = cute.assume(K_s4 // 4, divby=32)
        num_groups = K_s4 // self.group_size
        M_al = cute.assume(M, divby=16)
        N_al = cute.assume(N, divby=16)

        mA = cute.make_tensor(a_ptr, cute.make_layout((M_al, K_u16), stride=(K_u16, 1)))
        mB = cute.make_tensor(b_ptr, cute.make_layout((N_al, K_u16), stride=(K_u16, 1)))
        mSFA = cute.make_tensor(sfa_ptr, cute.make_layout((num_groups, M_al), stride=(M_al, 1)))
        mSFB = cute.make_tensor(sfb_ptr, cute.make_layout((num_groups, N_al), stride=(N_al, 1)))
        mC = cute.make_tensor(c_ptr, cute.make_layout((M_al, N_al), stride=(N_al, 1)))

        sA_layout, sA_sw = self._make_smem_layout_ab(self.bM, self.bK_u16, self.num_stages)
        sB_layout, sB_sw = self._make_smem_layout_ab(self.bN, self.bK_u16, self.num_stages)
        sC_layout = self._make_smem_layout_c()

        atom_g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        tiled_copy_A = self._make_gmem_tiled_copy(atom_g2s, self.bK_u16)
        tiled_copy_B = self._make_gmem_tiled_copy(atom_g2s, self.bK_u16)

        atom_s2g = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        thr_n_c = min(self.bN // 8, self.num_threads)
        thr_m_c = self.num_threads // thr_n_c
        tiled_copy_C = cute.make_tiled_copy_tv(
            atom_s2g,
            cute.make_layout((thr_m_c, thr_n_c), stride=(thr_n_c, 1)),
            cute.make_layout((1, 8)),
        )

        mma_op_layout = warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16))
        perm_mnk = (
            self.warp_layout[0] * 16,
            self.warp_layout[1] * 16,
            16,
        )
        tiled_mma = cute.make_tiled_mma(
            mma_op_layout, cute.make_layout(self.warp_layout), permutation_mnk=perm_mnk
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
            mSFA,
            mSFB,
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
        mSFA: cute.Tensor,
        mSFB: cute.Tensor,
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

        tile_m = bidx // raster_factor
        tile_n = bidy * raster_factor + (bidx % raster_factor)

        if tile_m < grid_m and tile_n < grid_n:
            gA = cute.local_tile(mA, (self.bM, self.bK_u16), (tile_m, None))
            gB = cute.local_tile(mB, (self.bN, self.bK_u16), (tile_n, None))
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

            for stage in cutlass.range_constexpr(num_stages - 1):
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
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCsC = thr_mma.partition_C(sC)
            tCgC = thr_mma.partition_C(gC)

            sA_2k = cute.make_tensor(sA.iterator, cute.make_layout((self.bM, 32), stride=(32, 1)))
            sB_2k = cute.make_tensor(sB.iterator, cute.make_layout((self.bN, 32), stride=(32, 1)))
            tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA_2k))
            tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_2k))
            tCrA_i32 = cute.recast_tensor(tCrA, cutlass.Int32)
            tCrB_i32 = cute.recast_tensor(tCrB, cutlass.Int32)

            tCrC_f32 = tiled_mma.make_fragment_C(tCgC)
            tCrC_f32.fill(0.0)
            tCrC_i32 = cute.make_rmem_tensor_like(tCrC_f32, cutlass.Int32)

            num_m = cute.size(tCrC_f32, mode=[1])
            num_n = cute.size(tCrC_f32, mode=[2])
            num_k_block = cute.size(tCsA, mode=[2])

            cTile = cute.make_identity_tensor((self.bM, self.bN))
            tCcC = thr_mma.partition_C(cTile)
            m_base = tile_m * self.bM
            n_base = tile_n * self.bN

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
            tCsA_v = thr_s2r_A.partition_S(sA)
            tCrA_v = thr_s2r_A.retile(tCrA)
            tCsB_v = thr_s2r_B.partition_S(sB)
            tCrB_v = thr_s2r_B.retile(tCrB)

            cute.arch.cp_async_wait_group(num_stages - 2)
            cute.arch.sync_threads()
            cute.copy(tiled_s2r_A, tCsA_v[None, None, 0, 0], tCrA_v[None, None, 0])
            cute.copy(tiled_s2r_B, tCsB_v[None, None, 0, 0], tCrB_v[None, None, 0])

            zero_i32 = Int32(0)
            unroll_step = self.num_stages
            if cutlass.const_expr(self.tiles_per_group > 1 and self.num_stages % self.tiles_per_group != 0):
                unroll_step = self.num_stages * self.tiles_per_group

            steady_tiles = k_tile_count - (num_stages - 1)
            full_groups = steady_tiles // unroll_step
            k_base = cutlass.Int32(0)

            for _ in range(full_groups):
                for u in cutlass.range_constexpr(unroll_step):
                    read_s = u % num_stages
                    next_read_s = (u + 1) % num_stages
                    write_s = (u + num_stages - 1) % num_stages
                    t_idx = k_base + u
                    g_idx = t_idx // self.tiles_per_group
                    k_fetch = t_idx + (num_stages - 1)
                    is_grp_start = (u % self.tiles_per_group) == 0
                    is_grp_end = ((u + 1) % self.tiles_per_group) == 0

                    for k_block in cutlass.range_constexpr(num_k_block):
                        if cutlass.const_expr(k_block == num_k_block - 1):
                            cute.arch.cp_async_wait_group(num_stages - 2)
                            cute.arch.sync_threads()

                        k_next = (k_block + 1) % num_k_block
                        s_for_load = next_read_s if k_block == num_k_block - 1 else read_s
                        buf_cur = k_block % 2
                        buf_next = (k_block + 1) % 2

                        cute.copy(
                            tiled_s2r_A,
                            tCsA_v[None, None, k_next, s_for_load],
                            tCrA_v[None, None, buf_next],
                        )
                        cute.copy(
                            tiled_s2r_B,
                            tCsB_v[None, None, k_next, s_for_load],
                            tCrB_v[None, None, buf_next],
                        )

                        if cutlass.const_expr(k_block == 0):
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

                        if cutlass.const_expr(is_grp_start and k_block == 0):
                            for mi in cutlass.range_constexpr(num_m):
                                a0 = tCrA_i32[0, mi, buf_cur]
                                a1 = tCrA_i32[1, mi, buf_cur]
                                a2 = tCrA_i32[2, mi, buf_cur]
                                a3 = tCrA_i32[3, mi, buf_cur]
                                for ni in cutlass.range_constexpr(num_n):
                                    b0 = tCrB_i32[0, ni, buf_cur]
                                    b1 = tCrB_i32[1, ni, buf_cur]
                                    c0, c1, c2, c3 = mma_m16n8k64_s4(
                                        a0, a1, a2, a3, b0, b1,
                                        zero_i32, zero_i32, zero_i32, zero_i32,
                                    )
                                    tCrC_i32[0, mi, ni] = c0
                                    tCrC_i32[1, mi, ni] = c1
                                    tCrC_i32[2, mi, ni] = c2
                                    tCrC_i32[3, mi, ni] = c3
                        elif cutlass.const_expr(not (is_grp_end and k_block == num_k_block - 1)):
                            for mi in cutlass.range_constexpr(num_m):
                                a0 = tCrA_i32[0, mi, buf_cur]
                                a1 = tCrA_i32[1, mi, buf_cur]
                                a2 = tCrA_i32[2, mi, buf_cur]
                                a3 = tCrA_i32[3, mi, buf_cur]
                                for ni in cutlass.range_constexpr(num_n):
                                    b0 = tCrB_i32[0, ni, buf_cur]
                                    b1 = tCrB_i32[1, ni, buf_cur]
                                    c0, c1, c2, c3 = mma_m16n8k64_s4(
                                        a0, a1, a2, a3, b0, b1,
                                        tCrC_i32[0, mi, ni],
                                        tCrC_i32[1, mi, ni],
                                        tCrC_i32[2, mi, ni],
                                        tCrC_i32[3, mi, ni],
                                    )
                                    tCrC_i32[0, mi, ni] = c0
                                    tCrC_i32[1, mi, ni] = c1
                                    tCrC_i32[2, mi, ni] = c2
                                    tCrC_i32[3, mi, ni] = c3
                        else:
                            # Final k_block: zero extra scale-buffer regs -> stays <= 128 regs (2 CTAs/SM!)
                            for mi in cutlass.range_constexpr(num_m):
                                m_row = m_base + tCcC[0, mi, 0][0]
                                sa0 = mSFA[g_idx, m_row]
                                sa1 = mSFA[g_idx, m_row + 8]
                                a0 = tCrA_i32[0, mi, buf_cur]
                                a1 = tCrA_i32[1, mi, buf_cur]
                                a2 = tCrA_i32[2, mi, buf_cur]
                                a3 = tCrA_i32[3, mi, buf_cur]
                                for ni in cutlass.range_constexpr(num_n):
                                    b0 = tCrB_i32[0, ni, buf_cur]
                                    b1 = tCrB_i32[1, ni, buf_cur]
                                    c0, c1, c2, c3 = mma_m16n8k64_s4(
                                        a0, a1, a2, a3, b0, b1,
                                        tCrC_i32[0, mi, ni],
                                        tCrC_i32[1, mi, ni],
                                        tCrC_i32[2, mi, ni],
                                        tCrC_i32[3, mi, ni],
                                    )
                                    tCrC_i32[0, mi, ni] = c0
                                    tCrC_i32[1, mi, ni] = c1
                                    tCrC_i32[2, mi, ni] = c2
                                    tCrC_i32[3, mi, ni] = c3
                                for ni in cutlass.range_constexpr(num_n):
                                    n_col = n_base + tCcC[0, 0, ni][1]
                                    sb0 = mSFB[g_idx, n_col]
                                    sb1 = mSFB[g_idx, n_col + 1]
                                    if cutlass.const_expr(self.fast_cvt):
                                        f0 = fast_i32_to_f32(tCrC_i32[0, mi, ni])
                                        f1 = fast_i32_to_f32(tCrC_i32[1, mi, ni])
                                        f2 = fast_i32_to_f32(tCrC_i32[2, mi, ni])
                                        f3 = fast_i32_to_f32(tCrC_i32[3, mi, ni])
                                    else:
                                        f0 = Float32(tCrC_i32[0, mi, ni])
                                        f1 = Float32(tCrC_i32[1, mi, ni])
                                        f2 = Float32(tCrC_i32[2, mi, ni])
                                        f3 = Float32(tCrC_i32[3, mi, ni])
                                    tCrC_f32[0, mi, ni] = tCrC_f32[0, mi, ni] + f0 * (sa0 * sb0)
                                    tCrC_f32[1, mi, ni] = tCrC_f32[1, mi, ni] + f1 * (sa0 * sb1)
                                    tCrC_f32[2, mi, ni] = tCrC_f32[2, mi, ni] + f2 * (sa1 * sb0)
                                    tCrC_f32[3, mi, ni] = tCrC_f32[3, mi, ni] + f3 * (sa1 * sb1)

                k_base = k_base + unroll_step

            # Tail loop for remaining tiles
            rem_tiles = k_tile_count - k_base
            smem_read = cutlass.Int32(0)
            smem_write = cutlass.Int32(num_stages - 1)
            for r in range(rem_tiles):
                t_idx = k_base + r
                g_idx = t_idx // self.tiles_per_group
                k_fetch = t_idx + (num_stages - 1)
                if t_idx % self.tiles_per_group == 0:
                    tCrC_i32.fill(0)

                for k_block in cutlass.range_constexpr(num_k_block):
                    if cutlass.const_expr(k_block == num_k_block - 1):
                        cute.arch.cp_async_wait_group(num_stages - 2)
                        cute.arch.sync_threads()

                    k_next = (k_block + 1) % num_k_block
                    read_s = smem_read
                    if cutlass.const_expr(k_block == num_k_block - 1):
                        read_s = smem_read + 1
                        if read_s == num_stages:
                            read_s = 0
                    buf_cur = k_block % 2
                    buf_next = (k_block + 1) % 2

                    if r + 1 < rem_tiles or k_block < num_k_block - 1:
                        cute.copy(
                            tiled_s2r_A,
                            tCsA_v[None, None, k_next, read_s],
                            tCrA_v[None, None, buf_next],
                        )
                        cute.copy(
                            tiled_s2r_B,
                            tCsB_v[None, None, k_next, read_s],
                            tCrB_v[None, None, buf_next],
                        )

                    if cutlass.const_expr(k_block == 0):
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

                    for mi in cutlass.range_constexpr(num_m):
                        a0 = tCrA_i32[0, mi, buf_cur]
                        a1 = tCrA_i32[1, mi, buf_cur]
                        a2 = tCrA_i32[2, mi, buf_cur]
                        a3 = tCrA_i32[3, mi, buf_cur]
                        for ni in cutlass.range_constexpr(num_n):
                            b0 = tCrB_i32[0, ni, buf_cur]
                            b1 = tCrB_i32[1, ni, buf_cur]
                            c0, c1, c2, c3 = mma_m16n8k64_s4(
                                a0, a1, a2, a3, b0, b1,
                                tCrC_i32[0, mi, ni],
                                tCrC_i32[1, mi, ni],
                                tCrC_i32[2, mi, ni],
                                tCrC_i32[3, mi, ni],
                            )
                            tCrC_i32[0, mi, ni] = c0
                            tCrC_i32[1, mi, ni] = c1
                            tCrC_i32[2, mi, ni] = c2
                            tCrC_i32[3, mi, ni] = c3

                if (t_idx + 1) % self.tiles_per_group == 0:
                    for mi in cutlass.range_constexpr(num_m):
                        m_row = m_base + tCcC[0, mi, 0][0]
                        sa0 = mSFA[g_idx, m_row]
                        sa1 = mSFA[g_idx, m_row + 8]
                        for ni in cutlass.range_constexpr(num_n):
                            n_col = n_base + tCcC[0, 0, ni][1]
                            sb0 = mSFB[g_idx, n_col]
                            sb1 = mSFB[g_idx, n_col + 1]
                            if cutlass.const_expr(self.fast_cvt):
                                f0 = fast_i32_to_f32(tCrC_i32[0, mi, ni])
                                f1 = fast_i32_to_f32(tCrC_i32[1, mi, ni])
                                f2 = fast_i32_to_f32(tCrC_i32[2, mi, ni])
                                f3 = fast_i32_to_f32(tCrC_i32[3, mi, ni])
                            else:
                                f0 = Float32(tCrC_i32[0, mi, ni])
                                f1 = Float32(tCrC_i32[1, mi, ni])
                                f2 = Float32(tCrC_i32[2, mi, ni])
                                f3 = Float32(tCrC_i32[3, mi, ni])
                            tCrC_f32[0, mi, ni] = tCrC_f32[0, mi, ni] + f0 * (sa0 * sb0)
                            tCrC_f32[1, mi, ni] = tCrC_f32[1, mi, ni] + f1 * (sa0 * sb1)
                            tCrC_f32[2, mi, ni] = tCrC_f32[2, mi, ni] + f2 * (sa1 * sb0)
                            tCrC_f32[3, mi, ni] = tCrC_f32[3, mi, ni] + f3 * (sa1 * sb1)

                smem_read = smem_read + 1
                if smem_read == num_stages:
                    smem_read = 0

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Epilogue: FP32 RMEM -> FP16 SMEM -> 128-bit coalesced GMEM
            tCrD = cute.make_rmem_tensor_like(tCrC_f32, cutlass.Float16)
            tCrD.store(tCrC_f32.load().to(cutlass.Float16))
            cute.autovec_copy(tCrD, tCsC)
            cute.arch.sync_threads()

            thr_copy_C = tiled_copy_C.get_slice(tidx)
            tCsC_ep = thr_copy_C.partition_S(sC)
            tCgC_ep = thr_copy_C.partition_D(gC)
            tCrC_ep = cute.make_rmem_tensor_like(tCgC_ep)
            cute.copy(tiled_copy_C, tCsC_ep, tCrC_ep)
            cute.copy(tiled_copy_C, tCrC_ep, tCgC_ep)


def verify_and_bench(
    M: int,
    N: int,
    K: int,
    cta_tiler=(64, 128, 256),
    warp_layout=(4, 2, 1),
    num_stages=2,
    group_size=256,
    raster_group=8,
    fast_cvt=True,
    maxrreg=0,
    check=True,
    profile_sass=True,
    zeros=False,
):
    gemm = AmpereBlockScaledInt4Gemm(cta_tiler, warp_layout, num_stages, group_size, raster_group, fast_cvt)
    num_groups = K // group_size

    if zeros:
        dA = GpuArray.zeros((M, K // 2), np.uint8)
        dB = GpuArray.zeros((N, K // 2), np.uint8)
        dSFA = GpuArray.zeros((num_groups, M), np.float32)
        dSFB = GpuArray.zeros((num_groups, N), np.float32)
    else:
        rng = np.random.default_rng(7)
        hA_i8 = rng.integers(-8, 8, size=(M, K), dtype=np.int8)
        hB_i8 = rng.integers(-8, 8, size=(N, K), dtype=np.int8)
        hSFA = (rng.uniform(0.05, 0.25, size=(num_groups, M))).astype(np.float32)
        hSFB = (rng.uniform(0.05, 0.25, size=(num_groups, N))).astype(np.float32)
        dA = GpuArray.from_numpy(pack_int4(hA_i8))
        dB = GpuArray.from_numpy(pack_int4(hB_i8))
        dSFA = GpuArray.from_numpy(hSFA)
        dSFB = GpuArray.from_numpy(hSFB)

    dC = GpuArray.zeros((M, N), np.float16)
    pA = dA.cute_ptr(cutlass.Float16, 16)
    pB = dB.cute_ptr(cutlass.Float16, 16)
    pSFA = dSFA.cute_ptr(cutlass.Float32, 16)
    pSFB = dSFB.cute_ptr(cutlass.Float32, 16)
    pC = dC.cute_ptr(cutlass.Float16, 16)

    dump_dir = make_dump_dir("bs_int4_v5_") if profile_sass else ""
    opt_parts = []
    if profile_sass:
        opt_parts.append(f"--keep-cubin --dump-dir {dump_dir}")
    if maxrreg > 0:
        opt_parts.append(f"--ptxas-options=--maxrregcount={maxrreg}")
    opts = " ".join(opt_parts)
    compiled = cute.compile(gemm, pA, pB, pSFA, pSFB, pC, M, N, K, options=opts)

    if check and not zeros:
        compiled(pA, pB, pSFA, pSFB, pC, M, N, K)
        out = dC.to_numpy()
        cm = min(M, 128)
        cn = min(N, 256)
        ref = np.zeros((cm, cn), dtype=np.float32)
        for g in range(num_groups):
            k0, k1 = g * group_size, (g + 1) * group_size
            dot = hA_i8[:cm, k0:k1].astype(np.float32) @ hB_i8[:cn, k0:k1].astype(np.float32).T
            ref += dot * (hSFA[g, :cm, None] * hSFB[g, None, :cn])
        ref_f16 = ref.astype(np.float16)
        max_err = float(np.max(np.abs(out[:cm, :cn].astype(np.float32) - ref_f16.astype(np.float32))))
        rel_err = max_err / (float(np.max(np.abs(ref_f16.astype(np.float32)))) + 1e-6)
        assert rel_err < 0.01, f"INT4 block-scaled accuracy failed: max_err={max_err}, rel_err={rel_err}"
    else:
        max_err, rel_err = 0.0, 0.0

    flops = 2.0 * M * N * K
    res = benchmark_cuda(
        lambda: compiled(pA, pB, pSFA, pSFB, pC, M, N, K),
        flops=flops,
        warmup=20,
        iters=80,
    )
    sass = inspect_cubin(dump_dir) if profile_sass else {}
    return res, sass, max_err, rel_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=4096)
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--zeros", action="store_true")
    args = ap.parse_args()

    info = query_gpu_info()
    print(f"GPU: {info['name']} ({info['cc']}), {info['sms']} SMs, SMEM/SM={info['smem_per_sm']//1024}KB")
    cb_i8 = cublas_gemm_bench(args.M, args.N, args.K, mode="int8_i32acc", warmup=15, iters=60)
    print(f"cuBLAS INT8 baseline ({args.M}x{args.N}x{args.K}): {cb_i8['median_ms']:.3f} ms | {cb_i8['tflops']:.2f} TOPS (clk={cb_i8['sm_mhz']:.0f}MHz)")

    configs = [
        # (tiler, wl, st, gs, fast_cvt, maxrreg)
        ((64, 128, 128), (4, 2, 1), 4, 128, False, 128),
        ((64, 128, 128), (4, 2, 1), 4, 128, True, 128),
        ((64, 128, 256), (4, 2, 1), 2, 256, False, 128),
        ((64, 128, 256), (4, 2, 1), 2, 256, True, 128),
        ((64, 128, 256), (4, 2, 1), 2, 512, False, 128),
        ((64, 128, 256), (4, 2, 1), 2, 512, True, 128),
    ]
    print(f"\n=== Block-Scaled INT4xINT4 GEMM v5 (2-CTA/SM <=128 regs A/B test) zeros={args.zeros} ===")
    for tiler, wl, st, gs, fcvt, mr in configs:
        res, sass, max_err, _ = verify_and_bench(
            args.M, args.N, args.K, tiler, wl, st, gs, 8, fcvt, mr,
            check=not args.zeros, profile_sass=True, zeros=args.zeros,
        )
        theo = info["sms"] * 4096 * res["sm_mhz"] * 1e6 / 1e12 if res["sm_mhz"] else 0
        sol = 100.0 * res["tflops"] / theo if theo > 0 else 0
        print(
            f"  tile={tiler} G={gs:3d} fast_cvt={str(fcvt):5s} | "
            f"{res['median_ms']:.3f}ms {res['tflops']:6.2f} TOPS "
            f"(clk={res['sm_mhz']:.0f}MHz, S4-SOL={sol:5.1f}%, vs cuBLAS-I8={100*res['tflops']/cb_i8['tflops']:5.1f}%) | "
            f"regs={sass.get('regs'):3d} stack={sass.get('stack')} spill={sass.get('sass',{}).get('SPILL_L',0)} err={max_err:.4f}"
        )


if __name__ == "__main__":
    main()
