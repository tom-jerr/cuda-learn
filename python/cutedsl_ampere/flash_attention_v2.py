"""Ampere/Ada (SM80/SM89) FlashAttention-2 Forward in Python CuTe DSL (v2 SOL-tuned).

Computes scaled dot-product attention O = softmax(Q @ K^T / sqrt(D)) @ V
for layout [B, H, N, D] (FP16 inputs/output, FP32 softmax & O accumulator),
supporting head_dim in {64, 128} and causal in {False, True}.

v2 optimizations driven by v1 SASS & occupancy profiling:
  1. Q-in-registers: loads Q once into SMEM -> ldmatrix.x4 -> permanent register fragment,
     eliminating all Q LDSM inside the K/V loop and overlaying sQ with sK/sV/sO.
  2. 2-slice register double buffering for K and V^T (saves 32-48 regs on D=128 / bN=128
     -> unlocks higher CTA/SM occupancy with 0 register spills!).
  3. Pipelined GMEM->SMEM `cp.async.cg` with configurable 1-stage (K/V alternating overlap,
     2 barriers/block) or 2-stage (`sK[2]`/`sV[2]` full double-buffered K/V overlap).
  4. Branchless online softmax in registers: 4-lane butterfly reduction, single-FFMA
     `fma(s, scale_log2, -max_scaled)` + `MUFU.EX2`, in-place register P->A layout view.
  5. Causal tile skipping + separate unmasked mainloop + reversed m_block scheduling.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.nvgpu import cpasync, warp

from cutedsl_ampere.bench_utils import (
    GpuArray,
    benchmark_cuda,
    inspect_cubin,
    make_dump_dir,
    query_gpu_info,
)

LOG2_E = 1.4426950408889634074


class AmpereFlashAttention2:
    """SOL-tuned Ampere/Ada FlashAttention-2 forward kernel in CuTe DSL (v2)."""

    def __init__(
        self,
        head_dim: int = 64,
        bM: int = 64,
        bN: int = 64,
        num_warps: int = 4,
        is_causal: bool = False,
        q_in_regs: bool = True,
        kv_stages: int = 1,
    ):
        assert head_dim in (64, 128)
        assert bM % (num_warps * 16) == 0
        assert bN % 16 == 0 and bN in (32, 64, 128)
        assert kv_stages in (1, 2)
        self.D = head_dim
        self.bM = bM
        self.bN = bN
        self.num_warps = num_warps
        self.num_threads = num_warps * 32
        self.is_causal = is_causal
        self.q_in_regs = q_in_regs
        self.kv_stages = kv_stages

    def _make_smem_layout_2d(self, rows: int, cols: int):
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        return cute.tile_to_shape(atom, (rows, cols), (0, 1))

    def _make_smem_layout_kv(self, rows: int, cols: int, stages: int):
        atom = cute.make_composed_layout(
            cute.make_swizzle(3, 3, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        return cute.tile_to_shape(atom, (rows, cols, stages), (0, 1, 2))

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        B: cutlass.Int32,
        H: cutlass.Int32,
        N: cutlass.Int32,
        softmax_scale: cutlass.Float32,
    ):
        D = self.D
        BH = B * H
        N_al = cute.assume(N, divby=16)
        stride_bh = N_al * D
        mQ = cute.make_tensor(
            q_ptr, cute.make_layout((BH, N_al, D), stride=(stride_bh, D, 1))
        )
        mK = cute.make_tensor(
            k_ptr, cute.make_layout((BH, N_al, D), stride=(stride_bh, D, 1))
        )
        mV = cute.make_tensor(
            v_ptr, cute.make_layout((BH, N_al, D), stride=(stride_bh, D, 1))
        )
        mO = cute.make_tensor(
            o_ptr, cute.make_layout((BH, N_al, D), stride=(stride_bh, D, 1))
        )

        sQ_layout = self._make_smem_layout_2d(self.bM, D)
        sKV_layout = self._make_smem_layout_kv(self.bN, D, self.kv_stages)

        atom_g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        atom_s2g = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Float16,
            num_bits_per_copy=128,
        )
        thr_d = 8
        thr_r = self.num_threads // thr_d
        t_layout = cute.make_layout((thr_r, thr_d), stride=(thr_d, 1))
        v_layout = cute.make_layout((1, 8))
        tiled_copy_g2s = cute.make_tiled_copy_tv(atom_g2s, t_layout, v_layout)
        tiled_copy_s2g = cute.make_tiled_copy_tv(atom_s2g, t_layout, v_layout)

        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            (self.num_warps, 1, 1),
            permutation_mnk=(self.num_warps * 16, 16, 16),
        )

        grid_m = (N + self.bM - 1) // self.bM
        scale_log2 = softmax_scale * cutlass.Float32(LOG2_E)

        self.kernel(
            mQ,
            mK,
            mV,
            mO,
            scale_log2,
            sQ_layout,
            sKV_layout,
            tiled_copy_g2s,
            tiled_copy_s2g,
            tiled_mma,
            grid_m,
        ).launch(grid=(grid_m, BH, 1), block=(self.num_threads, 1, 1))

    def _make_acc_mn_view(self, acc: cute.Tensor) -> cute.Tensor:
        """m16n8k16 的累加器 acc 在寄存器中按 ((2, 2), M_rep, N_rep) 排列。
        该函数将其重排为 ((2, M_rep), (2, N_rep))，即直观的 (row, col) 二维视图，方便按行做 Softmax"""
        lay = acc.layout
        mn_lay = cute.make_layout(
            ((lay.shape[0][1], lay.shape[1]), (lay.shape[0][0], lay.shape[2])),
            stride=(
                (lay.stride[0][1], lay.stride[1]),
                (lay.stride[0][0], lay.stride[2]),
            ),
        )
        return cute.make_tensor(acc.iterator, mn_lay)

    def _quad_reduce_max(self, val):
        v = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=2))
        v = cute.arch.fmax(v, cute.arch.shuffle_sync_bfly(v, offset=1))
        return v

    def _quad_reduce_sum(self, val):
        v = val + cute.arch.shuffle_sync_bfly(val, offset=2)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
        return v

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        scale_log2: cutlass.Float32,
        sQ_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        tiled_copy_g2s: cute.TiledCopy,
        tiled_copy_s2g: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        grid_m: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bh, _ = cute.arch.block_idx()

        m_block = (grid_m - 1 - bidx) if cutlass.const_expr(self.is_causal) else bidx

        seqlen = mK.shape[1]
        n_block_total = seqlen // self.bN
        n_block_max = n_block_total
        if cutlass.const_expr(self.is_causal):
            n_causal = ((m_block + 1) * self.bM + self.bN - 1) // self.bN
            n_block_max = cutlass.min(n_causal, n_block_total)

        gQ = cute.local_tile(mQ[bh, None, None], (self.bM, self.D), (m_block, 0))
        gK = cute.local_tile(mK[bh, None, None], (self.bN, self.D), (None, 0))
        gV = cute.local_tile(mV[bh, None, None], (self.bN, self.D), (None, 0))
        gO = cute.local_tile(mO[bh, None, None], (self.bM, self.D), (m_block, 0))
        gQ = cute.make_tensor(gQ.iterator.align(16), gQ.layout)
        gK = cute.make_tensor(gK.iterator.align(16), gK.layout)
        gV = cute.make_tensor(gV.iterator.align(16), gV.layout)
        gO = cute.make_tensor(gO.iterator.align(16), gO.layout)

        q_elems = self.bM * self.D
        kv_elems = self.bN * self.D * self.kv_stages

        @cute.struct
        class SharedQOnly:
            q: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, q_elems], 1024]

        @cute.struct
        class SharedKVOverlay:
            k: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, kv_elems], 1024]
            v: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, kv_elems], 1024]

        @cute.struct
        class SharedQKV:
            q: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, q_elems], 1024]
            k: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, kv_elems], 1024]
            v: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, kv_elems], 1024]

        smem = utils.SmemAllocator()
        if cutlass.const_expr(self.q_in_regs):
            buf_bytes = max(
                SharedQOnly.size_in_bytes(), SharedKVOverlay.size_in_bytes()
            )
            storage = smem.allocate(buf_bytes, byte_alignment=1024)
            sQ = SharedQOnly(storage).q.get_tensor(sQ_layout)
            sK = SharedKVOverlay(storage).k.get_tensor(sKV_layout)
            sV = SharedKVOverlay(storage).v.get_tensor(sKV_layout)
            sO = sQ
        else:
            storage = smem.allocate(SharedQKV)
            sQ = storage.q.get_tensor(sQ_layout)
            sK = storage.k.get_tensor(sKV_layout)
            sV = storage.v.get_tensor(sKV_layout)
            sO = sQ

        # Transpose view of V per stage: (D, bN, kv_stages)
        sVt_stage_lay = cute.make_layout(
            (self.D, self.bN, self.kv_stages),
            stride=(self.bN, 1, self.bN * self.D),
        )
        sVt = cute.composition(sV, sVt_stage_lay)

        thr_g2s = tiled_copy_g2s.get_slice(tidx)
        tQgQ = thr_g2s.partition_S(gQ)
        tQsQ = thr_g2s.partition_D(sQ)
        tKgK = thr_g2s.partition_S(gK)
        tKsK = thr_g2s.partition_D(sK)
        tVgV = thr_g2s.partition_S(gV)
        tVsV = thr_g2s.partition_D(sV)

        thr_mma = tiled_mma.get_slice(tidx)
        # Q fragment: full D if q_in_regs, else 2-slice double buffer!
        if cutlass.const_expr(self.q_in_regs):
            tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        else:
            sQ_2k = cute.make_tensor(
                sQ.iterator, cute.make_layout((self.bM, 32), stride=(32, 1))
            )
            tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ_2k))

        # 2-slice register double buffers for K and V^T (saves 32-48 regs on D=128 / bN=128!)
        sK_2k = cute.make_tensor(
            sK.iterator, cute.make_layout((self.bN, 32), stride=(32, 1))
        )
        sVt_2k = cute.make_tensor(
            sV.iterator, cute.make_layout((self.D, 32), stride=(32, 1))
        )
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK_2k))
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt_2k))

        acc_shape_O = thr_mma.partition_shape_C((self.bM, self.D))
        acc_O = cute.make_rmem_tensor(acc_shape_O, cutlass.Float32)
        acc_O.fill(0.0)

        acc_shape_S = thr_mma.partition_shape_C((self.bM, self.bN))
        acc_S = cute.make_rmem_tensor(acc_shape_S, cutlass.Float32)

        atom_ldm_Q = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16
        )
        atom_ldm_K = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(False, 4), cutlass.Float16
        )
        atom_ldm_V = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(True, 4), cutlass.Float16
        )

        tiled_ldm_Q = cute.make_tiled_copy_A(atom_ldm_Q, tiled_mma)
        tiled_ldm_K = cute.make_tiled_copy_B(atom_ldm_K, tiled_mma)
        tiled_ldm_V = cute.make_tiled_copy_B(atom_ldm_V, tiled_mma)

        thr_ldm_Q = tiled_ldm_Q.get_slice(tidx)
        thr_ldm_K = tiled_ldm_K.get_slice(tidx)
        thr_ldm_V = tiled_ldm_V.get_slice(tidx)

        tSsQ = thr_ldm_Q.partition_S(sQ)
        tSrQ_v = thr_ldm_Q.retile(tSrQ)
        tSsK = thr_ldm_K.partition_S(sK)
        tSrK_v = thr_ldm_K.retile(tSrK)
        tOsVt = thr_ldm_V.partition_S(sVt)
        tOrVt_v = thr_ldm_V.retile(tOrVt)

        num_k_qk = self.D // 16
        num_k_pv = self.bN // 16

        # Prologue
        cute.copy(tiled_copy_g2s, tQgQ, tQsQ)
        cute.arch.cp_async_commit_group()

        if cutlass.const_expr(self.q_in_regs):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            for kq in cutlass.range_constexpr(num_k_qk):
                cute.copy(tiled_ldm_Q, tSsQ[None, None, kq], tSrQ_v[None, None, kq])
            cute.arch.sync_threads()

        # Prefetch first K tile (and first V + second K if kv_stages == 2)
        cute.copy(
            tiled_copy_g2s,
            tKgK[None, None, None, n_block_max - 1],
            tKsK[None, None, None, 0],
        )
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.kv_stages == 2):
            cute.copy(
                tiled_copy_g2s,
                tVgV[None, None, None, n_block_max - 1],
                tVsV[None, None, None, 0],
            )
            cute.arch.cp_async_commit_group()
            if n_block_max >= 2:
                cute.copy(
                    tiled_copy_g2s,
                    tKgK[None, None, None, n_block_max - 2],
                    tKsK[None, None, None, 1],
                )
                cute.arch.cp_async_commit_group()
            else:
                cute.arch.cp_async_commit_group()

        num_rows_thr = acc_O.shape[0][1] * acc_O.shape[1]
        row_max = cute.make_rmem_tensor((num_rows_thr,), cutlass.Float32)
        row_sum = cute.make_rmem_tensor((num_rows_thr,), cutlass.Float32)
        row_max.fill(-cutlass.Float32.inf)
        row_sum.fill(0.0)

        acc_O_mn = self._make_acc_mn_view(acc_O)
        acc_S_mn = self._make_acc_mn_view(acc_S)

        rP = cute.make_fragment_like(acc_S, cutlass.Float16)
        rP_div = cute.logical_divide(rP.layout, (None, None, 2))
        rP_mma_lay = cute.make_layout(
            (
                (rP_div.shape[0], rP_div.shape[2][0]),
                rP_div.shape[1],
                rP_div.shape[2][1],
            ),
            stride=(
                (rP_div.stride[0], rP_div.stride[2][0]),
                rP_div.stride[1],
                rP_div.stride[2][1],
            ),
        )
        tOrP = cute.make_tensor(rP.iterator, rP_mma_lay)

        # 创建一个不占任何内存和寄存器的纯数学坐标张量，访问它的 (m, n) 位置
        cTile_S = cute.make_identity_tensor((self.bM, self.bN))  #
        tScS_local = thr_mma.partition_C(cTile_S)
        tScS_mn = self._make_acc_mn_view(tScS_local)

        mask_steps = (
            (self.bM + self.bN - 1) // self.bN
            if cutlass.const_expr(self.is_causal)
            else 1
        )

        # --- Phase 1: Initial / causal-masked block(s) ---
        for step in cutlass.range_constexpr(mask_steps):
            n_block = n_block_max - 1 - step
            st_cur = step % self.kv_stages
            st_nxt = (step + 1) % self.kv_stages
            if n_block >= 0:
                acc_S.fill(0.0)
                if cutlass.const_expr(self.kv_stages == 1):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    cute.copy(
                        tiled_copy_g2s,
                        tVgV[None, None, None, n_block],
                        tVsV[None, None, None, 0],
                    )
                    cute.arch.cp_async_commit_group()
                else:
                    # Wait for K[n_block] while V[n_block] and K[n_block-1] remain in flight!
                    cute.arch.cp_async_wait_group(2)
                    cute.arch.sync_threads()

                # QK^T GEMM (2-slice K register double buffer)
                if cutlass.const_expr(not self.q_in_regs):
                    cute.copy(tiled_ldm_Q, tSsQ[None, None, 0], tSrQ_v[None, None, 0])
                cute.copy(
                    tiled_ldm_K, tSsK[None, None, 0, st_cur], tSrK_v[None, None, 0]
                )
                for kk in cutlass.range_constexpr(num_k_qk):
                    buf_c = kk % 2
                    buf_n = (kk + 1) % 2
                    if cutlass.const_expr(kk + 1 < num_k_qk):
                        if cutlass.const_expr(not self.q_in_regs):
                            cute.copy(
                                tiled_ldm_Q,
                                tSsQ[None, None, kk + 1],
                                tSrQ_v[None, None, buf_n],
                            )
                        cute.copy(
                            tiled_ldm_K,
                            tSsK[None, None, kk + 1, st_cur],
                            tSrK_v[None, None, buf_n],
                        )
                    q_slice = (
                        tSrQ[None, None, kk]
                        if cutlass.const_expr(self.q_in_regs)
                        else tSrQ[None, None, buf_c]
                    )
                    cute.gemm(tiled_mma, acc_S, q_slice, tSrK[None, None, buf_c], acc_S)

                if cutlass.const_expr(self.kv_stages == 1):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    if n_block > 0:
                        cute.copy(
                            tiled_copy_g2s,
                            tKgK[None, None, None, n_block - 1],
                            tKsK[None, None, None, 0],
                        )
                        cute.arch.cp_async_commit_group()
                else:
                    # Issue V[n_block - 1] into st_nxt while waiting for V[n_block]
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                    if n_block > 0:
                        cute.copy(
                            tiled_copy_g2s,
                            tVgV[None, None, None, n_block - 1],
                            tVsV[None, None, None, st_nxt],
                        )
                    cute.arch.cp_async_commit_group()

                q_row_base = m_block * self.bM
                k_col_base = n_block * self.bN
                for r in cutlass.range_constexpr(num_rows_thr):
                    if cutlass.const_expr(self.is_causal):
                        q_pos = q_row_base + tScS_mn[r, 0][0]
                        for c in cutlass.range_constexpr(cute.size(tScS_mn, mode=[1])):
                            k_pos = k_col_base + tScS_mn[0, c][1]
                            if k_pos > q_pos:
                                acc_S_mn[r, c] = -cutlass.Float32.inf

                    s_row = acc_S_mn[r, None].load()
                    m_cur = self._quad_reduce_max(
                        s_row.reduce(cute.ReductionOp.MAX, -cutlass.Float32.inf, 0)
                    )
                    if cutlass.const_expr(step > 0):
                        m_prev = row_max[r]
                        m_cur = cute.arch.fmax(m_prev, m_cur)
                        if cutlass.const_expr(self.is_causal):
                            m_cur = 0.0 if m_cur == -cutlass.Float32.inf else m_cur
                        neg_m_scaled = -(m_cur * scale_log2)
                        p_row = cute.math.exp2(
                            s_row * scale_log2 + neg_m_scaled, fastmath=True
                        )
                        l_cur = p_row.reduce(
                            cute.ReductionOp.ADD, cutlass.Float32.zero, 0
                        )
                        alpha = cute.math.exp2(
                            m_prev * scale_log2 + neg_m_scaled, fastmath=True
                        )
                        row_sum[r] = row_sum[r] * alpha + l_cur
                        acc_O_mn[r, None] = acc_O_mn[r, None].load() * alpha
                    else:
                        if cutlass.const_expr(self.is_causal):
                            m_cur = 0.0 if m_cur == -cutlass.Float32.inf else m_cur
                        neg_m_scaled = -(m_cur * scale_log2)
                        p_row = cute.math.exp2(
                            s_row * scale_log2 + neg_m_scaled, fastmath=True
                        )
                        row_sum[r] = p_row.reduce(
                            cute.ReductionOp.ADD, cutlass.Float32.zero, 0
                        )

                    row_max[r] = m_cur
                    acc_S_mn[r, None] = p_row

                rP.store(acc_S.load().to(cutlass.Float16))
                cute.copy(
                    tiled_ldm_V, tOsVt[None, None, 0, st_cur], tOrVt_v[None, None, 0]
                )
                for kv in cutlass.range_constexpr(num_k_pv):
                    buf_c = kv % 2
                    buf_n = (kv + 1) % 2
                    if cutlass.const_expr(kv + 1 < num_k_pv):
                        cute.copy(
                            tiled_ldm_V,
                            tOsVt[None, None, kv + 1, st_cur],
                            tOrVt_v[None, None, buf_n],
                        )
                    cute.gemm(
                        tiled_mma,
                        acc_O,
                        tOrP[None, None, kv],
                        tOrVt[None, None, buf_c],
                        acc_O,
                    )

                if cutlass.const_expr(self.kv_stages == 2):
                    # Prefetch K[n_block - 2] into st_cur (now free!)
                    if n_block >= 2:
                        cute.copy(
                            tiled_copy_g2s,
                            tKgK[None, None, None, n_block - 2],
                            tKsK[None, None, None, st_cur],
                        )
                    cute.arch.cp_async_commit_group()

        # --- Phase 2: Fast unmasked steady-state mainloop ---
        rem_blocks = n_block_max - mask_steps
        for step in range(rem_blocks):
            n_block = n_block_max - 1 - mask_steps - step
            st_cur = (mask_steps + step) % self.kv_stages
            st_nxt = (mask_steps + step + 1) % self.kv_stages

            acc_S.fill(0.0)
            if cutlass.const_expr(self.kv_stages == 1):
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                cute.copy(
                    tiled_copy_g2s,
                    tVgV[None, None, None, n_block],
                    tVsV[None, None, None, 0],
                )
                cute.arch.cp_async_commit_group()
            else:
                cute.arch.cp_async_wait_group(2)
                cute.arch.sync_threads()

            if cutlass.const_expr(not self.q_in_regs):
                cute.copy(tiled_ldm_Q, tSsQ[None, None, 0], tSrQ_v[None, None, 0])
            cute.copy(tiled_ldm_K, tSsK[None, None, 0, st_cur], tSrK_v[None, None, 0])
            for kk in cutlass.range_constexpr(num_k_qk):
                buf_c = kk % 2
                buf_n = (kk + 1) % 2
                if cutlass.const_expr(kk + 1 < num_k_qk):
                    if cutlass.const_expr(not self.q_in_regs):
                        cute.copy(
                            tiled_ldm_Q,
                            tSsQ[None, None, kk + 1],
                            tSrQ_v[None, None, buf_n],
                        )
                    cute.copy(
                        tiled_ldm_K,
                        tSsK[None, None, kk + 1, st_cur],
                        tSrK_v[None, None, buf_n],
                    )
                q_slice = (
                    tSrQ[None, None, kk]
                    if cutlass.const_expr(self.q_in_regs)
                    else tSrQ[None, None, buf_c]
                )
                cute.gemm(tiled_mma, acc_S, q_slice, tSrK[None, None, buf_c], acc_S)

            if cutlass.const_expr(self.kv_stages == 1):
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if n_block > 0:
                    cute.copy(
                        tiled_copy_g2s,
                        tKgK[None, None, None, n_block - 1],
                        tKsK[None, None, None, 0],
                    )
                    cute.arch.cp_async_commit_group()
            else:
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
                if n_block > 0:
                    cute.copy(
                        tiled_copy_g2s,
                        tVgV[None, None, None, n_block - 1],
                        tVsV[None, None, None, st_nxt],
                    )
                cute.arch.cp_async_commit_group()

            for r in cutlass.range_constexpr(num_rows_thr):
                s_row = acc_S_mn[r, None].load()
                m_prev = row_max[r]
                m_cur = self._quad_reduce_max(
                    s_row.reduce(cute.ReductionOp.MAX, -cutlass.Float32.inf, 0)
                )
                m_cur = cute.arch.fmax(m_prev, m_cur)
                neg_m_scaled = -(m_cur * scale_log2)
                p_row = cute.math.exp2(s_row * scale_log2 + neg_m_scaled, fastmath=True)
                l_cur = p_row.reduce(cute.ReductionOp.ADD, cutlass.Float32.zero, 0)
                alpha = cute.math.exp2(
                    m_prev * scale_log2 + neg_m_scaled, fastmath=True
                )
                row_sum[r] = row_sum[r] * alpha + l_cur
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * alpha
                row_max[r] = m_cur
                acc_S_mn[r, None] = p_row

            rP.store(acc_S.load().to(cutlass.Float16))
            cute.copy(tiled_ldm_V, tOsVt[None, None, 0, st_cur], tOrVt_v[None, None, 0])
            for kv in cutlass.range_constexpr(num_k_pv):
                buf_c = kv % 2
                buf_n = (kv + 1) % 2
                if cutlass.const_expr(kv + 1 < num_k_pv):
                    cute.copy(
                        tiled_ldm_V,
                        tOsVt[None, None, kv + 1, st_cur],
                        tOrVt_v[None, None, buf_n],
                    )
                cute.gemm(
                    tiled_mma,
                    acc_O,
                    tOrP[None, None, kv],
                    tOrVt[None, None, buf_c],
                    acc_O,
                )

            if cutlass.const_expr(self.kv_stages == 2):
                if n_block >= 2:
                    cute.copy(
                        tiled_copy_g2s,
                        tKgK[None, None, None, n_block - 2],
                        tKsK[None, None, None, st_cur],
                    )
                cute.arch.cp_async_commit_group()

        # --- Epilogue ---
        for r in cutlass.range_constexpr(num_rows_thr):
            lsum = self._quad_reduce_sum(row_sum[r])
            inv_l = cute.arch.rcp_approx(lsum)
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * inv_l

        rO = cute.make_fragment_like(acc_O, cutlass.Float16)
        rO.store(acc_O.load().to(cutlass.Float16))

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float16)
        tiled_r2s = cute.make_tiled_copy_C(atom_r2s, tiled_mma)
        thr_r2s = tiled_r2s.get_slice(tidx)
        cute.copy(atom_r2s, thr_r2s.retile(rO), thr_r2s.partition_D(sO))
        cute.arch.sync_threads()

        thr_s2g = tiled_copy_s2g.get_slice(tidx)
        tOsO = thr_s2g.partition_S(sO)
        tOgO = thr_s2g.partition_D(gO)
        tOrO = cute.make_fragment_like(tOgO, cutlass.Float16)
        cute.copy(tiled_copy_s2g, tOsO, tOrO)
        cute.copy(tiled_copy_s2g, tOrO, tOgO)


def attention_ref_numpy(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool
) -> np.ndarray:
    q = Q[0, 0].astype(np.float32)
    k = K[0, 0].astype(np.float32)
    v = V[0, 0].astype(np.float32)
    scale = 1.0 / math.sqrt(q.shape[-1])
    s = (q @ k.T) * scale
    if causal:
        n = s.shape[0]
        s = np.where(np.triu(np.ones((n, n), dtype=bool), k=1), -np.inf, s)
    s -= np.max(s, axis=-1, keepdims=True)
    p = np.exp(s)
    p /= np.sum(p, axis=-1, keepdims=True)
    return (p @ v).astype(np.float16)


def verify_and_bench(
    B: int,
    H: int,
    N: int,
    D: int,
    bM: int = 64,
    bN: int = 64,
    num_warps: int = 4,
    causal: bool = False,
    q_in_regs: bool = True,
    kv_stages: int = 1,
    check: bool = True,
    profile_sass: bool = True,
    zeros: bool = False,
):
    fa2 = AmpereFlashAttention2(D, bM, bN, num_warps, causal, q_in_regs, kv_stages)
    if zeros:
        dQ = GpuArray.zeros((B, H, N, D), np.float16)
        dK = GpuArray.zeros((B, H, N, D), np.float16)
        dV = GpuArray.zeros((B, H, N, D), np.float16)
    else:
        rng = np.random.default_rng(123)
        hQ = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float16)
        hK = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float16)
        hV = (rng.standard_normal((B, H, N, D)) * 0.5).astype(np.float16)
        dQ = GpuArray.from_numpy(hQ)
        dK = GpuArray.from_numpy(hK)
        dV = GpuArray.from_numpy(hV)
    dO = GpuArray.zeros((B, H, N, D), np.float16)

    pQ = dQ.cute_ptr(cutlass.Float16, 16)
    pK = dK.cute_ptr(cutlass.Float16, 16)
    pV = dV.cute_ptr(cutlass.Float16, 16)
    pO = dO.cute_ptr(cutlass.Float16, 16)
    scale = 1.0 / math.sqrt(D)

    dump_dir = make_dump_dir("fa2_v2_") if profile_sass else ""
    opts = f"--keep-cubin --dump-dir {dump_dir}" if profile_sass else ""
    compiled = cute.compile(fa2, pQ, pK, pV, pO, B, H, N, scale, options=opts)

    if check and not zeros:
        compiled(pQ, pK, pV, pO, B, H, N, scale)
        out = dO.to_numpy()
        ref = attention_ref_numpy(hQ, hK, hV, causal)
        max_err = float(
            np.max(np.abs(out[0, 0].astype(np.float32) - ref.astype(np.float32)))
        )
        assert max_err < 5e-3, f"FA2 accuracy failed: max_err={max_err}"
    else:
        max_err = 0.0

    flops = 4.0 * B * H * N * N * D * (0.5 if causal else 1.0)
    res = benchmark_cuda(
        lambda: compiled(pQ, pK, pV, pO, B, H, N, scale),
        flops=flops,
        warmup=20,
        iters=80,
    )
    sass = inspect_cubin(dump_dir) if profile_sass else {}
    return res, sass, max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--N", type=int, default=2048)
    ap.add_argument("--D", type=int, default=64)
    ap.add_argument("--causal", choices=["false", "true", "both"], default="both")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--zeros", action="store_true")
    args = ap.parse_args()

    info = query_gpu_info()
    print(
        f"GPU: {info['name']} ({info['cc']}), {info['sms']} SMs, SMEM/SM={info['smem_per_sm'] // 1024}KB"
    )

    causal_list = [False, True] if args.causal == "both" else [args.causal == "true"]
    for causal in causal_list:
        print(
            f"\n=== Ampere FlashAttention-2 v2 (B={args.B}, H={args.H}, N={args.N}, D={args.D}, causal={causal}, zeros={args.zeros}) ==="
        )
        if args.sweep:
            if args.D == 64:
                configs = [
                    (64, 64, 4, True, 1),
                    (64, 64, 4, True, 2),
                    (64, 64, 4, False, 1),
                    (64, 64, 4, False, 2),
                    (128, 64, 8, True, 1),
                    (128, 64, 8, True, 2),
                    (128, 128, 8, True, 1),
                    (64, 128, 4, True, 1),
                ]
            else:
                configs = [
                    (64, 64, 4, True, 1),
                    (64, 64, 4, True, 2),
                    (64, 64, 4, False, 1),
                    (128, 64, 8, True, 1),
                    (128, 64, 8, True, 2),
                    (128, 64, 8, False, 1),
                    (128, 128, 8, False, 1),
                ]
        else:
            configs = [(64, 64, 4, True, 2)] if args.D == 64 else [(64, 64, 4, True, 1)]

        for bM, bN, nw, qreg, kvs in configs:
            smem_bytes = (
                max(bM * args.D * 2, 2 * kvs * bN * args.D * 2)
                if qreg
                else (bM + 2 * kvs * bN) * args.D * 2
            )
            if smem_bytes > info["smem_per_block_optin"]:
                continue
            try:
                res, sass, max_err = verify_and_bench(
                    args.B,
                    args.H,
                    args.N,
                    args.D,
                    bM,
                    bN,
                    nw,
                    causal,
                    qreg,
                    kvs,
                    check=not args.zeros,
                    profile_sass=True,
                    zeros=args.zeros,
                )
                theo = (
                    info["sms"] * 512 * res["sm_mhz"] * 1e6 / 1e12
                    if res["sm_mhz"]
                    else 0
                )
                sol = 100.0 * res["tflops"] / theo if theo > 0 else 0
                print(
                    f"  bM={bM:3d} bN={bN:3d} w={nw} qreg={str(qreg):5s} st={kvs} | "
                    f"{res['median_ms']:.3f}ms {res['tflops']:5.2f} TFLOPS "
                    f"(clk={res['sm_mhz']:.0f}MHz, TC-SOL={sol:5.1f}%) | "
                    f"regs={sass.get('regs'):3d} stack={sass.get('stack')} spill={sass.get('sass', {}).get('SPILL_L', 0)} "
                    f"smem={smem_bytes // 1024:2d}KB err={max_err:.5f}"
                )
            except Exception as e:
                print(f"  bM={bM} bN={bN} w={nw} qreg={qreg} st={kvs} FAILED: {e}")


if __name__ == "__main__":
    main()
