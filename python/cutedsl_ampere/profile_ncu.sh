#!/usr/bin/env bash
# Profile all 3 Python CuTe DSL Ampere/Ada kernels with Nsight Compute (ncu).
# Usage:
#   bash python/cutedsl_ampere/profile_ncu.sh
#
# Note: On WSL2 / Linux, if ncu fails with ERR_NVGPUCTRPERM:
#   - WSL2: Windows NVIDIA Control Panel -> Developer -> Manage GPU Performance Counters
#           -> "Allow access to the GPU performance counters to all users"
#   - Native Linux: `sudo modprobe nvidia NVreg_RestrictProfilingToAdminUsers=0`
#                   or run under `sudo`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${HERE}/ncu_results"
mkdir -p "${OUT_DIR}"

PYTHON="${PYTHON:-python3}"

METRICS="gpu__time_duration.sum,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__t_sector_hit_rate.pct,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
smsp__warps_active.avg.pct_of_peak_sustained_active"

run_ncu() {
  local name="$1"
  shift
  local csv="${OUT_DIR}/ncu_${name}.csv"
  echo ">>> Profiling ${name} ..."
  set +e
  ncu --target-processes all \
      --launch-skip 3 --launch-count 1 \
      --metrics "${METRICS}" \
      --csv --log-file "${csv}" \
      "${PYTHON}" "$@"
  local st=$?
  set -e
  if grep -q "ERR_NVGPUCTRPERM" "${csv}" 2>/dev/null; then
    echo "[ERR_NVGPUCTRPERM] GPU hardware performance counters are restricted on this host." >&2
    echo "See header comments in ${BASH_SOURCE[0]} for WSL2/Linux unlock steps." >&2
    return 2
  fi
  if [[ ${st} -ne 0 ]]; then
    cat "${csv}" >&2
    return "${st}"
  fi
  echo "Saved ${csv}"
}

run_ncu "dense_gemm_fp32acc" "${HERE}/gemm.py" --M 4096 --N 4096 --K 4096 --acc fp32 --no-check
run_ncu "dense_gemm_fp16acc" "${HERE}/gemm.py" --M 4096 --N 4096 --K 4096 --acc fp16 --no-check
run_ncu "block_scaled_int4"  "${HERE}/block_scaled_int4_gemm.py" --M 4096 --N 4096 --K 4096
run_ncu "flash_attn_v2_d64"  "${HERE}/flash_attention_v2.py" --B 4 --H 16 --N 2048 --D 64 --causal false
run_ncu "flash_attn_v2_d128" "${HERE}/flash_attention_v2.py" --B 2 --H 16 --N 2048 --D 128 --causal true

echo "All NCU CSV profiles written to ${OUT_DIR}"
