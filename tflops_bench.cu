// GEMM TFLOPS benchmark via cuBLASLt + heuristic algo selection — the same
// dispatch path torch.mm uses. (The legacy cublasGemmEx/cublasSgemm API can
// dispatch to an unoptimized fallback kernel on new-arch GPUs on some stacks,
// ~10x slower than cuBLASLt; see README pitfall 12.)
// Build: nvcc -O3 -arch=sm_120 -Xcompiler -fPIC -shared -o libtflops.so tflops_bench.cu -lcublasLt
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) {     fprintf(stderr, "[tflops] CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

#define CHECK_CUBLAS(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "[tflops] cuBLAS error %d at line %d\n", (int)_s, __LINE__); exit(1); } } while (0)

template <typename T> __global__ static void fill_kernel(T* d, T v, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}

// KNOWN ENV BUGS found while calibrating this benchmark (CUDA 13.0 / driver
// 620.x / WSL2 / sm_120 5060 Ti):
//  1. cublasGemmEx with CUBLAS_COMPUTE_16F + CUDA_R_16F in/out returns
//     CUBLAS_STATUS_SUCCESS but writes an ALL-ZERO C and the GEMM barely
//     executes -> measured "TFLOPS" is absurd. Use CUBLAS_COMPUTE_32F instead
//     (verified: C[0] matches the analytic value).
//  2. cudaMemset2D(dst, pitch=1, ...) silently leaves part of the buffer
//     unwritten (tested: back half stays zero). Fill inputs with a kernel.
//  3. The fill value must be small AND correct. An earlier version wrote
//     `2.0f-6.0f` intending 2^-6 but in C that is subtraction (-4.0); the large
//     inputs overflowed fp16/bf16 accumulation to inf and tripped cuBLAS fast
//     paths. Fill with 0.5 (exact in every dtype, sum n/4 stays in range).
// mode: 0=FP64, 1=FP32, 2=TF32, 3=FP16(fp32 compute), 4=BF16(fp32 compute)
// One process-wide handle: on some driver stacks repeated create/destroy
// segfaults (verified via gdb), so the handle is created once and never destroyed.
static cublasLtHandle_t g_lt = nullptr;
static void *g_ws = nullptr;
static void ensure_handle() {
    if (!g_lt) {
        CHECK_CUBLAS(cublasLtCreate(&g_lt));
        CHECK_CUDA(cudaMalloc(&g_ws, 64u << 20));  // 64 MiB workspace for Lt heuristics
    }
}

extern "C" double gemm_tflops(int mode, int n, int iters) {
    ensure_handle();

    size_t elem = (mode == 0) ? 8 : (mode >= 3 ? 2 : 4);
    size_t sz = (size_t)n * n * elem;
    void *A, *B, *C;
    CHECK_CUDA(cudaMalloc(&A, sz));
    CHECK_CUDA(cudaMalloc(&B, sz));
    CHECK_CUDA(cudaMalloc(&C, sz));
    // Fill both inputs with 0.5: exactly representable in FP64/FP32/TF32/FP16/BF16
    // and the n-term sum (n * 0.5^2 = n/4) stays in range for every dtype at n<=8192
    // (fp16 max is 65504; 8192/4 = 2048). C[0] then = n/4 is the self-check target.
    {
        int block = 256;
        size_t grid = (sz / elem + block - 1) / block;
        size_t n_el = sz / elem;
        switch (mode) {
        case 0: fill_kernel<double><<<grid, block>>>((double*)A, 0.5, n_el); break;
        case 3: fill_kernel<__half><<<grid, block>>>((__half*)A, __float2half(0.5f), n_el); break;
        case 4: fill_kernel<__nv_bfloat16><<<grid, block>>>((__nv_bfloat16*)A, __float2bfloat16(0.5f), n_el); break;
        default: fill_kernel<float><<<grid, block>>>((float*)A, 0.5f, n_el); break;
        }
        switch (mode) {
        case 0: fill_kernel<double><<<grid, block>>>((double*)B, 0.5, n_el); break;
        case 3: fill_kernel<__half><<<grid, block>>>((__half*)B, __float2half(0.5f), n_el); break;
        case 4: fill_kernel<__nv_bfloat16><<<grid, block>>>((__nv_bfloat16*)B, __float2bfloat16(0.5f), n_el); break;
        default: fill_kernel<float><<<grid, block>>>((float*)B, 0.5f, n_el); break;
        }
        cudaDeviceSynchronize();
    }

    // cuBLASLt + heuristic algo = same dispatch path as torch.mm.
    // torch computes C = A_rm @ B_rm (row-major); column-major Lt computes
    // C^T = B^T @ A^T, so the operands are passed in reverse.
    cudaDataType_t t = (mode == 0) ? CUDA_R_64F
                     : (mode == 3) ? CUDA_R_16F
                     : (mode == 4) ? CUDA_R_16BF : CUDA_R_32F;
    cublasComputeType_t ct = (mode == 0) ? CUBLAS_COMPUTE_64F
                           : (mode == 2) ? CUBLAS_COMPUTE_32F_FAST_TF32
                                         : CUBLAS_COMPUTE_32F;
    cudaDataType_t st = (mode == 0) ? CUDA_R_64F : CUDA_R_32F;

    cublasLtMatmulDesc_t op;
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&op, ct, st));
    cublasOperation_t nn = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &nn, sizeof(nn)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn)));
    cublasLtMatrixLayout_t La, Lb, Lc;
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&La, t, n, n, n));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Lb, t, n, n, n));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&Lc, t, n, n, n));
    cublasLtMatmulPreference_t pref;
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws_bytes = 64u << 20;
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                      &ws_bytes, sizeof(ws_bytes)));
    cublasLtMatmulHeuristicResult_t heur[4];
    int nres = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(g_lt, op, Lb, La, Lc, Lc, pref, 4, heur, &nres));
    if (nres < 1) { fprintf(stderr, "[tflops] mode %d: no cuBLASLt heuristic\n", mode); exit(1); }
    cublasLtMatmulAlgo_t algo = heur[0].algo;

    float falpha = 1.f, fbeta = 0.f;
    double dalpha = 1.0, dbeta = 0.0;
    cudaEvent_t e1, e2;
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);

    auto call = [&]() {
        const void *alpha = (mode == 0) ? (const void*)&dalpha : (const void*)&falpha;
        const void *beta  = (mode == 0) ? (const void*)&dbeta  : (const void*)&fbeta;
        CHECK_CUBLAS(cublasLtMatmul(g_lt, op, alpha, B, Lb, A, La, beta, C, Lc, C, Lc,
                                    &algo, g_ws, ws_bytes, 0));
    };

    for (int i = 0; i < 3; ++i) call();  // warmup
    cudaEventRecord(e1);
    for (int i = 0; i < iters; ++i) call();
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e1, e2));

    // correctness self-check: constant 0.5 inputs => C[0] = n * 0.5^2 = n/4
    {
        float got = 0.f;
        size_t rb = (mode == 0) ? 8 : (mode >= 3 ? 2 : 4);
        CHECK_CUDA(cudaMemcpy(&got, C, rb, cudaMemcpyDeviceToHost));
        if (mode == 0) got = (float)*(double*)&got;
        else if (mode == 3) { __half hv = *(__half*)&got; got = __half2float(hv); }
        else if (mode == 4) { __nv_bfloat16 bv = *(__nv_bfloat16*)&got; got = __bfloat162float(bv); }
        double expect = n / 4.0;
        if (fabs(got - expect) > 0.05 * expect)
            fprintf(stderr, "[tflops] mode %d CORRECTNESS FAIL: C[0]=%.6g expect %.6g\n", mode, got, expect);
        else
            fprintf(stderr, "[tflops] mode %d check ok (C[0]=%.6g expect %.6g)\n", mode, got, expect);
    }

    cudaFree(A); cudaFree(B); cudaFree(C);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    return 2.0 * n * (double)n * n / (ms / 1000.0) / 1e12;
}
