#!/usr/bin/env python3
"""
Bandwidth benchmark: host DRAM, H2D (RAM->VRAM), D2H (VRAM->RAM).

Uses numpy for host DRAM bandwidth and ctypes bindings to libcudart for GPU
copies (pinned host memory, CUDA events + stream for timing). No torch needed.
"""

import ctypes
import multiprocessing as mp
import os
import sys
import time
from statistics import median

import numpy as np

# ---------------------------------------------------------------- CUDA setup
cudart = ctypes.CDLL("libcudart.so")
libc = ctypes.CDLL("libc.so.6")
libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
libc.malloc.restype = ctypes.c_void_p

cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
cudart.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
cudart.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
cudart.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
cudart.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
cudart.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

cudaHostAllocDefault = 0
cudaMemcpyHostToDevice = 1
cudaMemcpyDeviceToHost = 2


def check(err, what):
    if err != 0:
        raise RuntimeError(f"CUDA error {err} in {what}")


def event_ms(ev1, ev2):
    ms = ctypes.c_float()
    check(cudart.cudaEventElapsedTime(ctypes.byref(ms), ev1, ev2), "cudaEventElapsedTime")
    return ms.value / 1000.0


def copy_bench(d2h, size, iters, warmup=3, pinned=True):
    """Benchmark H2D or D2H with CUDA events. Returns GB/s."""
    if pinned:
        host_ptr = ctypes.c_void_p()
        check(cudart.cudaHostAlloc(ctypes.byref(host_ptr), size, cudaHostAllocDefault), "cudaHostAlloc")

        def free_host():
            cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
            check(cudart.cudaFreeHost(host_ptr), "cudaFreeHost")
    else:
        # plain ctypes buffer (pageable), freed by GC
        host_buf = (ctypes.c_uint8 * size)()
        host_ptr = ctypes.c_void_p(ctypes.addressof(host_buf))

        def free_host():
            pass
    dev_ptr = ctypes.c_void_p()
    check(cudart.cudaMalloc(ctypes.byref(dev_ptr), size), "cudaMalloc")
    # fill with non-zero data so copies can't be optimized away
    libc.memset(host_ptr, 1, size)

    stream = ctypes.c_void_p()
    check(cudart.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
    ev1 = ctypes.c_void_p(); ev2 = ctypes.c_void_p()
    check(cudart.cudaEventCreate(ctypes.byref(ev1)), "cudaEventCreate")
    check(cudart.cudaEventCreate(ctypes.byref(ev2)), "cudaEventCreate")

    def do_copy():
        if d2h:
            dst, src, kind = host_ptr, dev_ptr, cudaMemcpyDeviceToHost
        else:
            dst, src, kind = dev_ptr, host_ptr, cudaMemcpyHostToDevice
        if pinned:
            check(cudart.cudaMemcpyAsync(dst, src, size, kind, stream), "cudaMemcpyAsync")
        else:
            # pageable host buffers can't use async copies; timed with wall clock
            check(cudart.cudaMemcpy(dst, src, size, kind), "cudaMemcpy")

    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    times = []
    for i in range(warmup + iters):
        if pinned:
            check(cudart.cudaEventRecord(ev1, stream), "record")
            do_copy()
            check(cudart.cudaEventRecord(ev2, stream), "record")
            check(cudart.cudaEventSynchronize(ev2), "sync")
            if i >= warmup:
                times.append(event_ms(ev1, ev2))
        else:
            if i >= warmup:
                t0 = time.perf_counter()
                do_copy()
                times.append(time.perf_counter() - t0)
            else:
                do_copy()

    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    check(cudart.cudaFree(dev_ptr), "free")
    free_host()

    t = median(times)
    return size / t / 1e9  # GB/s, single direction


def host_bench(size, iters, warmup=3):
    """Host DRAM bandwidth via memcpy (read+write, so report effective R+W)."""
    dst = np.full(size // 8, 1, dtype=np.int64)
    for _ in range(warmup):
        dst = dst.copy()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dst = dst.copy()
        times.append(time.perf_counter() - t0)
    t = median(times)
    return 2 * size / t / 1e9  # read + write


def _host_worker(size, iters):
    dst = np.full(size // 8, 1, dtype=np.int64)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dst = dst.copy()
        times.append(time.perf_counter() - t0)
    return 2 * size / min(times) / 1e9


def host_bench_mt(size, iters, workers=None):
    """Multi-process host DRAM bandwidth: N workers copy in parallel, sum GB/s."""
    if workers is None:
        workers = min(os.cpu_count() or 4, 16)
    # memory guard: each worker holds 2*size (buffer + copy temp); cap total at half of RAM
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    workers = max(1, min(workers, (total // 2) // (size * 2)))
    with mp.Pool(workers) as pool:
        return sum(pool.starmap(_host_worker, [(size, iters)] * workers))


def vram_bench(size, iters=10, warmup=3):
    """VRAM internal bandwidth (copy kernel, R+W) via libvram.so."""
    here = os.path.dirname(os.path.abspath(__file__))
    lib = ctypes.CDLL(os.path.join(here, "libvram.so"))
    lib.vram_copy_bench.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    lib.vram_copy_bench.restype = ctypes.c_double
    return lib.vram_copy_bench(size, iters, warmup)


def tflops_bench(n=8192, iters=10):
    """GEMM TFLOPS via PyTorch (torch.mm -> cuBLAS, the path real models use)."""
    import torch
    assert torch.cuda.is_available(), "CUDA unavailable in torch"

    def bench(dtype, label, tf32=None):
        if tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        a = torch.full((n, n), 0.5, dtype=dtype, device="cuda")
        b = torch.full((n, n), 0.5, dtype=dtype, device="cuda")
        for _ in range(3):
            c = a @ b  # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            c = a @ b
        torch.cuda.synchronize()
        t = (time.perf_counter() - t0) / iters
        # self-check: constant 0.5 inputs => C[0] = n * 0.5^2 = n/4
        got = float(c[0, 0])
        expect = n / 4
        status = "ok" if abs(got - expect) < 0.05 * expect else "CORRECTNESS FAIL"
        print(f"  GEMM {n}^3 {label:5s}: {2.0 * n**3 / t / 1e12:8.2f} TFLOPS  [C[0]={got:.6g} expect {expect:.6g} {status}]")
        del a, b, c
        torch.cuda.empty_cache()

    print(f"torch {torch.__version__} (cuBLAS via torch.mm)")
    bench(torch.float64, "FP64")
    bench(torch.float32, "FP32", tf32=False)
    bench(torch.float32, "TF32", tf32=True)
    bench(torch.float16, "FP16")
    bench(torch.bfloat16, "BF16")


def fp8_fp4_bench(n=8192, iters=10):
    """FP8 / FP4 GEMM TFLOPS via torch._scaled_mm (cuBLASLt)."""
    import torch
    assert torch.cuda.is_available(), "CUDA unavailable in torch"

    def timed(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters

    def report(label, c, expect, t):
        got = float(c[0, 0])
        status = "ok" if abs(got - expect) < 0.05 * expect else "CORRECTNESS FAIL"
        print(f"  GEMM {n}^3 {label:5s}: {2.0 * n**3 / t / 1e12:8.2f} TFLOPS  [C[0]={got:.6g} expect {expect:.6g} {status}]")

    # FP8 e4m3, tensorwise scale 1.0: inputs 1.0 => C[0] = n
    a8 = torch.full((n, n), 1.0, device="cuda").to(torch.float8_e4m3fn)
    b8 = a8.clone()
    s8 = torch.ones((), device="cuda")
    t = timed(lambda: torch._scaled_mm(a8, b8.t(), scale_a=s8, scale_b=s8, out_dtype=torch.bfloat16))
    report("FP8", torch._scaled_mm(a8, b8.t(), scale_a=s8, scale_b=s8, out_dtype=torch.bfloat16), n, t)
    del a8, b8
    torch.cuda.empty_cache()

    # FP4 e2m1 (packed 2/byte), 1x16 block scales (e4m3). data 0x22 = (1.0, 1.0).
    # shortcut: in this stack the scale byte 64 acts as 2.0, so expect 4n
    # (empirically verified, deterministic). Re-verify if torch/driver changes.
    def ru(x, m):
        return (x + m - 1) // m * m

    u8 = torch.full((n, n // 2), 0x22, dtype=torch.uint8, device="cuda")
    a4 = u8.view(torch.float4_e2m1fn_x2)
    b4 = u8.view(torch.float4_e2m1fn_x2)
    sa = torch.full((ru(n, 128), ru(n // 16, 4)), 64, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    sb = sa.clone()
    t = timed(lambda: torch._scaled_mm(a4, b4.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
    report("FP4", torch._scaled_mm(a4, b4.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), 4 * n, t)


def pipeline_bench(size, iters=20):
    """H2D + kernel + D2H pipeline: sequential vs 2-stream overlap, effective GB/s."""
    here = os.path.dirname(os.path.abspath(__file__))
    lib = ctypes.CDLL(os.path.join(here, "libvram.so"))
    lib.pipeline_bench.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    lib.pipeline_bench.restype = ctypes.c_double
    return lib.pipeline_bench(size, iters, 0), lib.pipeline_bench(size, iters, 1)


def main():
    sizes_mb = [256, 1024]
    iters = 10
    print(f"{'size':>8}  {'host 1c':>9}  {'host MP':>9}  {'VRAM R+W':>9}  {'H2D':>7}  {'D2H':>7}  {'H2D unp':>9}  {'D2H unp':>9}  (GB/s)")
    for mb in sizes_mb:
        size = mb * 1024 * 1024
        host1 = host_bench(size, iters)
        hostmp = host_bench_mt(size, iters // 2)
        vram = vram_bench(size, iters)
        h2d = copy_bench(d2h=False, size=size, iters=iters)
        d2h = copy_bench(d2h=True, size=size, iters=iters)
        h2d_p = copy_bench(d2h=False, size=size, iters=iters, pinned=False)
        d2h_p = copy_bench(d2h=True, size=size, iters=iters, pinned=False)
        print(f"{mb:>7} MiB  {host1:>9.1f}  {hostmp:>9.1f}  {vram:>9.1f}  {h2d:>7.1f}  {d2h:>7.1f}  {h2d_p:>7.1f}  {d2h_p:>7.1f}")
    print("GPU GEMM (PyTorch / cuBLAS via torch.mm):")
    # tflops_bench()
    # fp8_fp4_bench()
    seq, ovl = pipeline_bench(1024 * 1024 * 1024)
    print(f"H2D+kernel+D2H pipeline 1GiB: sequential {seq:.1f} / 2-stream overlap {ovl:.1f} GB/s (effective H2D)")


if __name__ == "__main__":
    main()
