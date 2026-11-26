# 内存 / 显存 / GEMM 带宽与算力基准

测 CPU 内存带宽、GPU 显存带宽、PCIe 拷贝（H2D/D2H，pinned + pageable）、
GEMM 算力（FP64/FP32/TF32/FP16/BF16）和 H2D+kernel+D2H pipeline。

GEMM 用 PyTorch `torch.mm`（真实模型走的 cuBLASLt 派发路径）；
GPU 拷贝用 Python + ctypes 直接绑定 `libcudart`（不需要 torch/cupy）；
VRAM 内部带宽和 pipeline 用一个小的 CUDA 模块（`nvcc` 编成 `.so`）。

## 要求

- Linux（原生或 WSL2）+ NVIDIA GPU，`nvidia-smi` 正常
- CUDA toolkit（提供 `nvcc`、`libcudart`、可选的 `libcublas`）
- Python 3 + numpy（必需）
- PyTorch（仅 GEMM 部分需要；wheel 的 CUDA 版本须被当前驱动支持）

## 文件

| 文件 | 说明 |
|---|---|
| `mem_bench.py` | 主脚本：host 内存、H2D/D2H（pinned + pageable）、GEMM（PyTorch）、pipeline |
| `vram_bench.cu` | VRAM copy kernel + 2-stream pipeline，编成 `libvram.so` |
| `tflops_bench.cu` | 可选交叉验证：裸 cuBLAS GEMM TFLOPS，编成 `libtflops.so`（主流程不依赖） |
| `libvram.so` / `libtflops.so` | 编译产物，**与 GPU 架构绑定，换机器/换卡必须重新编译** |

## 快速开始

```bash
# 1. 查 GPU compute capability
nvidia-smi --query-gpu=compute_cap --format=csv,noheader   # 例如 12.0
# sm 版本 = 去掉小数点：12.0 -> sm_120，9.0 -> sm_90，8.9 -> sm_89

# 2. 编译（把下面的 sm_120 换成你卡的架构；新版 CUDA 也可直接 -arch=native）
nvcc -O3 -arch=sm_120 -shared -o libvram.so vram_bench.cu
# 可选（裸 cuBLAS 交叉验证用）：
nvcc -O3 -arch=sm_120 -Xcompiler -fPIC -shared -o libtflops.so tflops_bench.cu -lcublas

# 3. 运行（需要装好 numpy；GEMM 部分需要 torch）
python mem_bench.py
```

输出为一张带宽表（GB/s）+ GEMM TFLOPS 表（每行带正确性自检 `[ok]` /
`[CORRECTNESS FAIL]`）+ pipeline 吞吐。出现 `CORRECTNESS FAIL` 时该行的
数字不可信，先按"坑"一节排查再下结论。

## 测量方法

每个指标统一为：warmup 若干次 + 多次正式迭代，取中位数（VRAM 取最优值）。
所有拷贝/GEMM 数据先填成非零（`0x01` 或 0.5），防止空操作被优化掉。
GEMM 每种 dtype 带正确性自检：输入全填 0.5 时 `C[0]` 必须等于 `n/4`
（0.5² × n），±5% 容差，不符打印 `CORRECTNESS FAIL`。

### 1. Host DRAM（`host 1c` / `host MP` 列）

- **单核**：numpy `array.copy()` 循环计时（`time.perf_counter`）。
  单核受 LSU 吞吐限制（常见 10–20 GB/s 量级），**不代表内存峰值**。
- **多核（MP）**：`multiprocessing` 起 min(核数, 16) 个进程，各自独立
  buffer 并行 copy，带宽求和。
- 均按 读+写 合计计算（copy = 读一遍 + 写一遍）。

### 2. VRAM 内部带宽（`VRAM R+W` 列）

- `vram_bench.cu` 的 `copy_kernel`：`float4` 向量拷贝，每线程一个
  float4（16 B），256 线程/块。计时用 CUDA events。
- 按 读+写 合计。naive copy kernel 通常只能跑到显存理论峰值的
  40–70%，属正常现象（短测时钟未拉满 + kernel 非带宽最优）。

### 3. H2D / D2H PCIe 拷贝（`H2D` / `D2H` / `H2D unp` / `D2H unp` 列）

- **pinned**：`cudaHostAlloc` + `cudaMemcpyAsync` + 独立 stream +
  CUDA events 计时。
- **pageable**：CUDA 不允许 async 拷贝，用同步 `cudaMemcpy` + 墙钟
  计时，且 **dst/src 方向必须与 kind 严格一致**（见"坑"第 2 条）。
- pageable 通常只有 pinned 的 40–60%。**生产代码必须用 pinned 内存。**

### 4. GEMM TFLOPS（PyTorch）

- 方阵 n×n（默认 8192，`n**3` 太大会 OOM 就调小），`c = a @ b`，
  cuBLAS 由 torch 内部调度：FP64/FP32/FP16/BF16 直接选 dtype；TF32 用
  `torch.backends.cuda.matmul.allow_tf32` 开关。
- A/B 填 0.5（各 dtype 精确可表示，n 项求和 n/4 不溢出 fp16/bf16）。
- 3 次 warmup + N 次迭代，墙钟计时（`perf_counter` + `cuda.synchronize`）。
- 正确性自检：`C[0]` 必须等于 `n/4`，±5% 容差。
- 注：不要用旧版 `cublasGemmEx`/`cublasSgemm` API 评估硬件——在某些
  栈上它对新架构 GPU 会派发到未优化的 fallback kernel，比 cuBLASLt/torch
  低一个数量级（见"坑"第 12 条）。

### 5. H2D + kernel + D2H pipeline（最后一行）

- 1 GiB 数据、双缓冲：stream0 做 H2D、stream1 跑 kernel + D2H，
  对比"纯顺序"与"拷贝+计算重叠"两种模式的等效吞吐（按 H2D 方向计）。
- 大块（GiB 级）单次拷贝常已打满 PCIe，重叠可能不涨反降；
  重叠收益通常要靠更细粒度的 chunk 才能体现。

## 与理论值对照

- **PCIe**：pinned H2D/D2H 应接近链路单向理论值（如 PCIe 5.0 x16 ≈ 63
  GB/s/向、x8 ≈ 31；桌面 GPU 常用 x8/x16，`nvidia-smi -q -d LINK` 可查）。
- **显存**：理论峰值 = 总线位宽 × 有效频率 × 2（DDR）。naive copy 见
  上节 2 的折扣。
- **Host DRAM**：理论 GB/s ≈ DIMM 频率(MT/s) × 通道数 / 1000。
  `host MP` 低于 70% 才值得按下方清单继续查。

## Host RAM 速度排查清单

按顺序执行，从上到下定位：

1. **DIMM 数量与通道数**（最常见瓶颈）
   `sudo dmidecode -t memory | rg -i 'size:|speed:|locator:|bank'`
   通道数 = 每个内存控制器的 DIMM 数；只插 1 条带宽减半。
   同规格 DIMM 成对插不同 controller 的槽位。
2. **实际运行频率**：对比 DIMM 标称（如 6000）与 dmidecode 报出的
   Speed；BIOS 未开 XMP/EXPO 会跑在默认低频。
3. **理论上限对照**：见上节公式。`host MP` 低于 70% 才继续。
4. **NUMA**：`numactl -H`。多路机器用
   `numactl --cpunodebind=N --membind=N` 绑到内存所在节点。
5. **CPU 调频**：`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`，
   powersave 会压低频率影响 memcpy。
6. **标准基准对照**：STREAM（copy/triad）或 `floyd`，与本脚本互验。
7. **容器/VM 环境**：DMI/EDAC 在容器里可能不可读，需到宿主机查。

## 还可以测什么（扩展清单）

| 指标 | 工具/方法 | 备注 |
|---|---|---|
| 磁盘顺序/随机 I/O | `fio`（seq + `--direct=1` 4K randread） | |
| 网络吞吐 | `iperf3` | 需要对端 |
| 内存延迟 | `mlc --latency_matrix` 或 `lmbench` | 与带宽互补 |
| CPU 单/多核 | `sysbench cpu`、`openssl speed -evp aes-256-gcm` | |
| 裸 cuBLAS 交叉验证 | `tflops_bench.cu` → `libtflops.so` | 独立于 torch，对比不同 cuBLAS 版本 |

## 坑（本项目实际踩过）

通用坑：

1. **pageable 内存不能用 `cudaMemcpyAsync`**：返回
   `cudaErrorInvalidValue`，必须用同步 `cudaMemcpy`。
2. **pageable 拷贝时 dst/src 必须与 kind 严格匹配**：pinned 指针 CUDA
   能自动识别类型，方向传反也能"碰巧"跑通；pageable 指针无法识别，
   传反立即报 invalid value。
3. **ctypes 里 `malloc` 的 restype 必须设为 `c_void_p`**，否则 64 位
   指针被截断成 32 位。本项目已改为直接用 Python 侧缓冲区。
4. **`cudaHostFree` 不存在**，正确名称是 `cudaFreeHost`。
5. **C 语言 `2.0-4.0` 是减法不是 2^-4**：早期 fill 值因此全是 -2/-8 等
   大数，fp16 累加溢出成 inf。用 0.5 这类显式小字面量。
6. **`.so` 里用 `stderr`/`fprintf` 必须加 `-Xcompiler -fPIC`**，
   否则链接失败（relocation against `stderr`）。

环境相关坑（特定 CUDA/驱动/WSL 组合上记录，遇到时按"正确性自检"定位）：

7. **cuBLAS 某些 compute type 会返回 SUCCESS 但结果全错**（曾遇：
   `CUBLAS_COMPUTE_16F` 返回 success 但 C 全 0、kernel 几乎不执行，
   测出的"TFLOPS"荒谬）。每个 compute type 都必须过 `C[0]=n/4` 自检。
8. **`cudaMemset2D` pitch=1 曾出现静默漏写**（buffer 后半段保持 0）。
   填充输入一律用 kernel，不依赖 `cudaMemset2D`。
9. **重复 `cublasCreate`/`cublasDestroy` 在某些驱动栈上会在
   `cublasDestroy` 内 segfault**：`libtflops.so` 用进程级单例 handle，
   创建一次不再销毁。
10. **nsys 在某些环境（如部分 WSL2 配置）看不到任何 CUDA kernel**
    （`cuda_gpu_kern_sum` 恒为空），排查 GEMM 别只依赖它；
    用正确性自检 + gdb + 事件/墙钟交叉验证。
11. **WSL2 特有：`import torch` 时 CUDA JIT segfault**。根因示例：
    apt 包 `libnvidia-compute-*` 在 `/usr/lib/x86_64-linux-gnu` 留下
    与 Windows 侧驱动不匹配的旧版 `libnvidia-ptxjitcompiler`，WSL
    `libcuda` JIT 时 dlopen 到它即崩。诊断：`ldconfig -p | grep ptxjit`
    看解析到哪个版本；修复：`apt purge` 所有 `libnvidia-compute-*` /
    `nvidia-firmware-*` / `nvidia-kernel-common-*` 包（WSL2 的驱动
    来自 Windows 侧，这些 Linux apt 驱动包无用且有害），无需 preload。
12. **旧版 cublas API 与 cuBLASLt 可差一个数量级**：版本号相同
    （`cublasGetVersion` 两边一致）时，`cublasGemmEx`/`cublasSgemm`
    （libcublas.so）对新架构 GPU 可能派发到未优化的 fallback kernel，
    实测 FP16 比 `torch.mm`（cuBLASLt 启发式）低 10 倍以上，FP32 同样。
    差异是 API 的 kernel 派发路径，不是 cuBLAS 版本。性能排查先确认
    走的是哪条 API 路径。
