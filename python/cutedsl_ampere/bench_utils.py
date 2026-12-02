"""Minimal benchmark, GPU tensor, cuBLAS baseline, and CUBIN/SASS profiling helpers.

Works with pure cuda-python + numpy (no PyTorch required) AND accepts torch.Tensor
via `.data_ptr()` when PyTorch is available.
"""

from __future__ import annotations

import ctypes
import glob
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from cuda.bindings import driver, runtime

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr


def _check_rt(res):
    if isinstance(res, tuple):
        err = res[0]
        if err != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA runtime error: {err}")
        if len(res) == 1:
            return None
        return res[1:] if len(res) > 2 else res[1]
    if res != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA runtime error: {res}")
    return None


class GpuArray:
    """Lightweight owning CUDA device buffer backed by cudaMalloc."""

    def __init__(self, shape: tuple[int, ...], dtype: np.dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self.ptr = _check_rt(runtime.cudaMalloc(max(self.nbytes, 16)))

    @classmethod
    def from_numpy(cls, arr: np.ndarray) -> "GpuArray":
        arr = np.ascontiguousarray(arr)
        g = cls(arr.shape, arr.dtype)
        if g.nbytes > 0:
            _check_rt(
                runtime.cudaMemcpy(
                    g.ptr,
                    arr.ctypes.data,
                    g.nbytes,
                    runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
            )
        return g

    @classmethod
    def zeros(cls, shape: tuple[int, ...], dtype: np.dtype) -> "GpuArray":
        g = cls(shape, dtype)
        if g.nbytes > 0:
            _check_rt(runtime.cudaMemset(g.ptr, 0, g.nbytes))
        return g

    def to_numpy(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=self.dtype)
        if self.nbytes > 0:
            _check_rt(
                runtime.cudaMemcpy(
                    out.ctypes.data,
                    self.ptr,
                    self.nbytes,
                    runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                )
            )
        return out

    def cute_ptr(self, cute_dtype, align: int = 16):
        return make_ptr(cute_dtype, self.ptr, cute.AddressSpace.gmem, assumed_align=align)

    def __del__(self):
        ptr = getattr(self, "ptr", 0)
        if ptr:
            try:
                runtime.cudaFree(ptr)
            except Exception:
                pass
            self.ptr = 0


def query_gpu_info() -> dict:
    prop = _check_rt(runtime.cudaGetDeviceProperties(0))
    def attr(a):
        return _check_rt(runtime.cudaDeviceGetAttribute(a, 0))
    sm_count = prop.multiProcessorCount
    bus_w = attr(runtime.cudaDeviceAttr.cudaDevAttrGlobalMemoryBusWidth)
    mem_khz = attr(runtime.cudaDeviceAttr.cudaDevAttrMemoryClockRate)
    return {
        "name": prop.name.decode(),
        "cc": f"sm_{prop.major}{prop.minor}",
        "sms": sm_count,
        "smem_per_sm": prop.sharedMemPerMultiprocessor,
        "smem_per_block_optin": prop.sharedMemPerBlockOptin,
        "regs_per_sm": prop.regsPerMultiprocessor,
        "max_threads_per_sm": prop.maxThreadsPerMultiProcessor,
        "mem_bw_gbs": 2.0 * (mem_khz * 1e3) * (bus_w / 8.0) / 1e9,
    }


def sample_live_clock_mhz() -> tuple[float, float, float]:
    """Return (sm_clock_mhz, power_w, temp_c) from nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.current.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        return 0.0, 0.0, 0.0


def benchmark_cuda(
    fn: Callable[[], None],
    flops: float,
    warmup: int = 20,
    iters: int = 100,
    bytes_moved: float = 0.0,
) -> dict:
    """Measure median/min kernel latency with CUDA events and live SM clock."""
    import threading
    import time

    # Spin up laptop/boost GPU clocks (~150ms or at least `warmup` calls)
    t0 = time.perf_counter()
    for _ in range(warmup):
        fn()
    _check_rt(runtime.cudaDeviceSynchronize())
    while time.perf_counter() - t0 < 0.15:
        for _ in range(5):
            fn()
        _check_rt(runtime.cudaDeviceSynchronize())

    starts = [_check_rt(runtime.cudaEventCreate()) for _ in range(iters)]
    stops = [_check_rt(runtime.cudaEventCreate()) for _ in range(iters)]

    clock_samples = []
    stop_flag = threading.Event()

    def _poll_clock():
        while not stop_flag.is_set():
            c, p, t = sample_live_clock_mhz()
            if c > 0:
                clock_samples.append((c, p, t))
            time.sleep(0.02)

    poller = threading.Thread(target=_poll_clock, daemon=True)
    poller.start()

    for i in range(iters):
        _check_rt(runtime.cudaEventRecord(starts[i], 0))
        fn()
        _check_rt(runtime.cudaEventRecord(stops[i], 0))
    _check_rt(runtime.cudaEventSynchronize(stops[-1]))
    stop_flag.set()
    poller.join(timeout=1.0)

    if clock_samples:
        sm_mhz = float(np.max([x[0] for x in clock_samples]))
        power_w = float(np.max([x[1] for x in clock_samples]))
        temp_c = float(np.max([x[2] for x in clock_samples]))
    else:
        sm_mhz, power_w, temp_c = sample_live_clock_mhz()

    times_ms = []
    for i in range(iters):
        ms = _check_rt(runtime.cudaEventElapsedTime(starts[i], stops[i]))
        times_ms.append(ms)
        runtime.cudaEventDestroy(starts[i])
        runtime.cudaEventDestroy(stops[i])

    arr = np.array(times_ms, dtype=np.float64)
    med_ms = float(np.median(arr))
    min_ms = float(np.min(arr))
    tflops_med = flops / (med_ms * 1e-3) / 1e12
    tflops_peak = flops / (min_ms * 1e-3) / 1e12
    bw_gbs = (bytes_moved / (med_ms * 1e-3) / 1e9) if bytes_moved > 0 else 0.0
    return {
        "median_ms": med_ms,
        "min_ms": min_ms,
        "tflops": tflops_med,
        "tflops_max": tflops_peak,
        "bw_gbs": bw_gbs,
        "sm_mhz": sm_mhz,
        "power_w": power_w,
        "temp_c": temp_c,
    }


def inspect_cubin(dump_dir: str, gpu_info: Optional[dict] = None) -> dict:
    """Parse cuobjdump resource usage + nvdisasm instruction mix for latest cubin."""
    cubins = sorted(glob.glob(os.path.join(dump_dir, "*.cubin")), key=os.path.getmtime)
    if not cubins:
        return {"error": f"no cubin found in {dump_dir}"}
    cubin = cubins[-1]
    res_out = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", cubin],
        text=True,
    )
    regs = int(m.group(1)) if (m := re.search(r"REG:(\d+)", res_out)) else 0
    stack = int(m.group(1)) if (m := re.search(r"STACK:(\d+)", res_out)) else 0
    smem = int(m.group(1)) if (m := re.search(r"SHARED:(\d+)", res_out)) else 0
    local = int(m.group(1)) if (m := re.search(r"LOCAL:(\d+)", res_out)) else 0

    sass = subprocess.check_output(
        ["/usr/local/cuda/bin/nvdisasm", cubin],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    counts = {}
    for pat, key in [
        (r"\bHMMA\.", "HMMA"),
        (r"\bIMMA\.", "IMMA"),
        (r"\bLDSM\.", "LDSM"),
        (r"\bLDGSTS\.", "LDGSTS"),
        (r"\bBAR\.SYNC\b", "BAR"),
        (r"\bMUFU\.EX2\b", "EX2"),
        (r"\bFFMA\b", "FFMA"),
        (r"\bHFMA2\b", "HFMA2"),
        (r"\bSTS\b|\bSTS\.", "STS"),
        (r"\bLDS\b|\bLDS\.", "LDS"),
        (r"\bSTG\b|\bSTG\.", "STG"),
        (r"\bLDG\b|\bLDG\.", "LDG"),
        (r"\bSTL\b|\bSTL\.|\bLDL\b|\bLDL\.", "SPILL_L"),
    ]:
        c = len(re.findall(pat, sass))
        if c:
            counts[key] = c
    return {
        "cubin": os.path.basename(cubin),
        "regs": regs,
        "stack": stack,
        "local": local,
        "static_smem": smem,
        "sass": counts,
    }


def make_dump_dir(prefix: str = "cutedsl_prof_") -> str:
    return tempfile.mkdtemp(prefix=prefix, dir="/tmp")


def cublas_gemm_bench(
    M: int,
    N: int,
    K: int,
    mode: str = "fp16_f32acc",
    warmup: int = 20,
    iters: int = 100,
    zeros: bool = False,
) -> dict:
    """Benchmark cuBLAS TN GEMM (A[M,K] row-major x B[N,K] row-major -> C[M,N] row-major)."""
    cublas = ctypes.CDLL("/usr/local/cuda/lib64/libcublas.so")
    handle = ctypes.c_void_p()
    assert cublas.cublasCreate_v2(ctypes.byref(handle)) == 0
    if mode == "fp16_f32acc":
        ab_t, c_t, comp_t, ab_b, c_b, alpha, beta = 2, 2, 68, 2, 2, ctypes.c_float(1.0), ctypes.c_float(0.0)
        np_dt = np.float16
    elif mode == "fp16_f16acc":
        ab_t, c_t, comp_t, ab_b, c_b, alpha, beta = 2, 2, 64, 2, 2, ctypes.c_uint16(0x3C00), ctypes.c_uint16(0)
        np_dt = np.float16
    elif mode == "int8_i32acc":
        ab_t, c_t, comp_t, ab_b, c_b, alpha, beta = 3, 10, 72, 1, 4, ctypes.c_int32(1), ctypes.c_int32(0)
        np_dt = np.int8
    else:
        raise ValueError(mode)

    if zeros:
        gA = GpuArray.zeros((M, K), np_dt)
        gB = GpuArray.zeros((N, K), np_dt)
    else:
        rng = np.random.default_rng(42)
        if np_dt == np.int8:
            gA = GpuArray.from_numpy(rng.integers(-8, 8, size=(M, K), dtype=np.int8))
            gB = GpuArray.from_numpy(rng.integers(-8, 8, size=(N, K), dtype=np.int8))
        else:
            gA = GpuArray.from_numpy((rng.standard_normal((M, K)) * 0.25).astype(np.float16))
            gB = GpuArray.from_numpy((rng.standard_normal((N, K)) * 0.25).astype(np.float16))
    dC = _check_rt(runtime.cudaMalloc(M * N * c_b))
    _check_rt(runtime.cudaMemset(dC, 0, M * N * c_b))

    def run():
        st = cublas.cublasGemmEx(
            handle, 1, 0,  # OP_T, OP_N
            N, M, K,
            ctypes.byref(alpha),
            ctypes.c_void_p(gB.ptr), ab_t, K,
            ctypes.c_void_p(gA.ptr), ab_t, K,
            ctypes.byref(beta),
            ctypes.c_void_p(dC), c_t, N,
            comp_t, 99,
        )
        assert st == 0, f"cublasGemmEx failed: {st}"

    res = benchmark_cuda(run, flops=2.0 * M * N * K, warmup=warmup, iters=iters)
    runtime.cudaFree(dC)
    cublas.cublasDestroy_v2(handle)
    return res
