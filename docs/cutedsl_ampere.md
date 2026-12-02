# Python CuTe DSL on Ampere/Ada (SM80 / SM89): 环境要求、三大算子实现与持续 Profile 调优记录

本文记录基于 **NVIDIA CUTLASS CuTe Python DSL (`nvidia-cutlass-dsl` 4.4.x)** 在 Ampere/Ada 架构（实测平台：**RTX 4060 Laptop GPU, SM89, 24 SMs, 100 KB SMEM/SM, 256 GB/s**）上从零实现并持续 profile 调优三大核心算子的完整过程：

1. **Dense FP16 Tensor Core GEMM**（`FP32` / `FP16` accumulator）：[`python/cutedsl_ampere/gemm.py`](../python/cutedsl_ampere/gemm.py)
2. **Block-Scaled INT4×INT4 GEMM**（原生 `IMMA.16864.S4.S4` + per-group `SFA*SFB`）：[`python/cutedsl_ampere/block_scaled_int4_gemm.py`](../python/cutedsl_ampere/block_scaled_int4_gemm.py)
3. **FlashAttention-2 Forward**（`D=64/128`, non-causal / causal）：[`python/cutedsl_ampere/flash_attention_v2.py`](../python/cutedsl_ampere/flash_attention_v2.py)

辅助设施：[`bench_utils.py`](../python/cutedsl_ampere/bench_utils.py)、[`measure_roof.py`](../python/cutedsl_ampere/measure_roof.py)、[`run_all.py`](../python/cutedsl_ampere/run_all.py)、[`profile_ncu.sh`](../python/cutedsl_ampere/profile_ncu.sh)。

---

## 1. Python CuTe DSL 硬件与软件要求

### 硬件要求
- **最低架构**：**NVIDIA Ampere (SM80 / SM86)** 及以上（包括 **Ada SM89**、**Hopper SM90/SM90a**、**Blackwell SM100/SM103/SM120**）。
- **架构能力分界**：
  - **Ampere (SM80/SM86) / Ada (SM89)**：warp 级 `mma.sync` (`HMMA.16816`, `IMMA.16864.S4.S4`) + `cp.async` (`LDGSTS`) + `ldmatrix` (`LDSM`) + XOR-swizzled SMEM。无 TMA、无 WGMMA、无 Blackwell `tcgen05` 硬件 MXFP4 block-scaled MMA（因此 INT4 block-scaled 需以 `IMMA.16864.S4.S4` + 软件 group 级 FP32 缩放实现）。
  - **Hopper (SM90a)**：额外支持 TMA + WGMMA + Warp Specialization。
  - **Blackwell (SM100+/SM120)**：额外支持 `tcgen05`、TMEM、硬件原生 MXFP4/NVFP4 block-scaled MMA。

### 软件要求与安装
- **Python**：`>= 3.10`（官方支持 3.10–3.14）。
- **操作系统**：Linux (`x86_64` / `aarch64`) 或 WSL2；Windows 部分环境支持。
- **驱动与 CUDA**：支持 CUDA 12.x / 13.x runtime；`nvidia-cutlass-dsl` wheel 内置 MLIR/LLVM/PTX 编译链，**不强依赖本地 `nvcc`**（但 `cuobjdump` / `nvdisasm` / `ncu` 需 CUDA Toolkit / Nsight Compute）。
- **安装命令**：
  ```bash
  pip install nvidia-cutlass-dsl              # 核心 CuTe Python DSL
  pip install cuda-python numpy               # 零 PyTorch 依赖即可运行
  # 可选：CUDA 13 扩展与工具链 / PyTorch 集成
  pip install "nvidia-cutlass-dsl[cu13,tools]"
  ```
- **本机验证环境**：
  - 系统 Python 3.10.12：`nvidia-cutlass-dsl 4.4.2`, `cuda-python 13.2.0`, `numpy 2.2.6`
  - 项目 venv `~/.python/miniinfer`：`torch 2.10.0+cu128`, `nvidia-cutlass-dsl 4.4.1`, `cuda-python 12.9.4`, `tvm_ffi 0.1.13.post3`
  - CUDA Toolkit 13.0 (`/usr/local/cuda`) + Nsight Compute 2026.1.0 (`/usr/bin/ncu`)

---

## 2. 本机硬件理论上限（RTX 4060 Laptop GPU, SM89, 24 SMs）

通过 [`measure_roof.py`](../python/cutedsl_ampere/measure_roof.py) 实测纯寄存器指令吞吐，确认 RTX 4060 Laptop (AD107, 24 SMs) 的精确每 SM 每周期吞吐：

| 指令 / 精度 | 每 SM 每周期 OPs | @ 1890 MHz | @ 2430 MHz (Boost) | 备注 |
|---|---:|---:|---:|---|
| `HMMA.16816.F32` (FP16→FP32) | 512 FLOPs | 23.22 TFLOPS | **29.86 TFLOPS** | 消费级 Ada 半速 FP32 acc |
| `HMMA.16816.F16` (FP16→FP16) | 1024 FLOPs | 46.45 TFLOPS | **59.72 TFLOPS** | FP16 acc 吞吐翻倍 |
| `IMMA.16832.S8` (INT8→S32) | 2048 OPs | 92.90 TOPS | **119.44 TOPS** | cuBLAS INT8 基线参考 |
| `IMMA.16864.S4` (INT4→S32) | 4096 OPs | 185.79 TOPS | **238.88 TOPS** | 原生 INT4 Tensor Core |
| `IMMA.S4 + I2FP` 联合上限 (`G=256`) | — | ~123 TOPS | **~158 TOPS** | 受 16/SM/clk XU `I2FP` 限制 |
| `IMMA.S4 + I2FP` 联合上限 (`G=128`) | — | ~93 TOPS | **~119 TOPS** | 每 128 K 缩放一次 |
| `HMMA.F32 + MUFU.EX2` FA2 上限 (`D=64/128`) | — | ~20.6 / 21.8 | **~26.5 / 28.1 TFLOPS** | 16/SM/clk SFU `EX2` 开销 |

> **笔记本功耗墙说明**：本机 GPU 动态功耗上限约 77W。使用真实随机数据满载 Tensor Core 时会触发动态降频（~1900–2350 MHz），而全零输入（低翻转功耗）可维持满 Boost（2415–2430 MHz）。因此所有对比均在**相同输入分布（rand 对 rand、zeros 对 zeros）**下进行。

---

## 3. Profile 迭代与调优记录

> **Nsight Compute (`ncu`) 状态**：本机 WSL2 执行 `ncu` 返回 `ERR_NVGPUCTRPERM`（Windows 侧 NVIDIA 控制面板未开放 GPU Performance Counters 给非管理员）。已在 [`profile_ncu.sh`](../python/cutedsl_ampere/profile_ncu.sh) 提供一键 NCU 采集脚本与解锁指引；实际迭代全程采用 **`--keep-cubin` + `cuobjdump --dump-resource-usage` + `nvdisasm` SASS 指令级剖析 + CUDA Event + 实时 SM 频率采样**。

### 3.1 Ampere Dense FP16 GEMM (`4096×4096×4096`)
- **v1**（动态 `smem_read`/`smem_write` 取模）：FP32-acc **25.49 TFLOPS**，FP16-acc **39.64 TFLOPS**。`nvdisasm` 暴露出主循环内每 K-tile 有 ~60 条 `SHF/LOP3/IMAD/IADD3.X` 动态地址重算指令，在 FP16-acc 下成为发射瓶颈。
- **v2（编译期 stage 展开 + 128B 对齐 + padded epilogue + L2 swizzle + 2-slice 寄存器预取）**：主循环内 `SHF/LOP3` 彻底外提，`HMMA` 与 `LDSM`/`LDGSTS` 1:1 交错，`stack=0, spill=0`：
  - **FP32-acc** (`128×256×64`, `w=2×4`, `st=2`, `regs=244`)：
    - Random：**24.96–27.45 TFLOPS**（**109.5%–114.5% cuBLAS**）
    - Zeros：**26.89–28.80 TFLOPS**（**97.0%–98.5% cuBLAS**，达理论峰值 **90.1%–97.0%**）
  - **FP16-acc** (`256×128×32`, `w=4×2`, `st=4`, `regs=178`)：
    - Random：**37.18–44.92 TFLOPS**（**100.3%–115.4% cuBLAS**）
    - Zeros：**51.44–55.55 TFLOPS**（**102.1%–107.3% cuBLAS**，达理论峰值 **86.1%–93.6%**）

### 3.2 Ampere Block-Scaled INT4×INT4 GEMM (`4096×4096×4096`)
利用 CuTe DSL `Float16` 布局模板与 `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`（`16×32B` A / `8×32B` B）字节级完全同构的特性，复用 `cp.async.cg` + XOR-swizzle + `ldmatrix.x4`，配合 `@dsl_user_op` 内联 PTX 发射原生 `IMMA.16864.S4.S4`：
- **v1**（4-slice A/B + 20 个坐标寄存器）：`regs=255, stack=144, spill=72` → **119.68 TOPS**（`G=256`）。
- **v2**（2-slice A/B 双缓冲 + 直接 identity offset）：`spill` 从 72 降至 8 → **138.37 TOPS**（`0.993 ms`，`G=256`）。
- **v3–v5（`RZ` 零初始化 + 消除 `sfb` 预取数组 + `64×128×256` `w=4×2` `st=2` 压至 `regs=128, stack=0, spill=0, 48 KB SMEM → 2 CTAs/SM = 16 warps/SM`）**：
  - 同时通过 A/B 实测验证：在 2 CTA/SM 下原生 1 指令 `I2FP` 比 2 指令 IEEE-754 magic-bias (`IADD3+FADD`) 更快（减少 FMA/INT 管线发射压力，148.0 vs 141.9 TOPS）。
  - **`G=256`**：Random **116.5–138.4 TOPS**（**129%–153% cuBLAS INT8**），Zeros **146.2–148.4 TOPS**（**`0.926 ms`，141%–143% cuBLAS INT8，达 `IMMA+I2FP` 联合理论上限 ~158 TOPS 的 93.6%**）。
  - **`G=128`**（`128×64×128, w=4×2, st=4, regs=150, stack=0, spill=0`）：Zeros **112.2–117.6 TOPS**（**108%–113% cuBLAS INT8，达 `G=128` 联合理论上限 ~119 TOPS 的 ~95%–99%**）。

### 3.3 Ampere FlashAttention-2 Forward (`D=64 / 128`, non-causal & causal)
- **v1**（Q 常驻寄存器 + `sQ` 与 `sK/sV/sO` 复用 SMEM + `V^T` `ldmatrix.x4.trans` + 寄存器原位 `P→A` 视图 + 单 `FFMA` `exp2` + causal 逆序 `m_block` 负载均衡）：`D=64` 22.4–22.8 TFLOPS，`D=128` 23.0 TFLOPS，`stack=0`。
- **v2（2-slice K/V^T 寄存器双缓冲 + `kv_stages=2` 全双缓冲 K/V 流水，`D=64` 压至 `regs=127–128 → 2–3 CTAs/SM`）**：

| 配置 (`B, H, N, D, causal`) | 瓦片 (`bM×bN, w, st`) | 本实现 (TFLOPS) | PyTorch SDPA (TFLOPS) | 相对 SDPA | `regs / stack / CTAs` | 最大误差 |
|---|---|---:|---:|---:|---|---:|
| `4, 16, 2048, 64, False` | `128×64, w=8, st=2` | **23.57** | 25.34 | 93.0% | `128 / 0 / 2` | `3e-5` |
| `4, 16, 2048, 64, True` | `64×64, w=4, st=2` | **23.61** | 23.13 | **102.1%** | `127 / 0 / 3` | `4.9e-4` |
| `2, 16, 2048, 128, False` | `64×64, w=4, st=1` | **24.45** | 23.60 | **103.6%** | `168 / 0 / 2` | `3e-5` |
| `2, 16, 2048, 128, True` | `64×64, w=4, st=1` | **24.19** | 23.08 | **104.8%** | `168 / 0 / 2` | `4.9e-4` |
| `16, 8, 1024, 64, False` | `64×64, w=4, st=2` | **24.35** | 26.99 | 90.2% | `127 / 0 / 3` | `3e-5` |
| `16, 8, 1024, 64, True` | `64×64, w=4, st=2` | **21.95** | 22.95 | 95.6% | `127 / 0 / 3` | `4.9e-4` |

---

## 4. 一键复现与 NCU 采集命令

```bash
# 1. 全量正确性 + SASS 资源审计 + cuBLAS / PyTorch SDPA 对比
python3 python/cutedsl_ampere/run_all.py
# 若使用含 PyTorch 的 venv（额外对比 PyTorch SDPA）：
~/.python/miniinfer/bin/python python/cutedsl_ampere/run_all.py

# 2. 单独跑硬件理论上限微基准
python3 python/cutedsl_ampere/measure_roof.py

# 3. 单独 sweep 任一算子
python3 python/cutedsl_ampere/gemm.py --M 4096 --N 4096 --K 4096 --acc both --sweep
python3 python/cutedsl_ampere/block_scaled_int4_gemm.py --M 4096 --N 4096 --K 4096 --zeros
python3 python/cutedsl_ampere/flash_attention_v2.py --B 2 --H 16 --N 2048 --D 128 --causal both --sweep

# 4. 解锁 GPU Performance Counters 后采集 Nsight Compute 硬件指标
bash python/cutedsl_ampere/profile_ncu.sh
```
