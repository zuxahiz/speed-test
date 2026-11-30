// VRAM internal bandwidth benchmark, exposed to Python via ctypes.
// Build: nvcc -O3 -arch=sm_120 -shared -o libvram.so vram_bench.cu
// nvcc -O3 -arch=sm_70 -Xcompiler -fPIC -shared -o libvram.so vram_bench.cu
#include <cuda_runtime.h>
#include <ctime>

__global__ void copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void scale_kernel(float4* __restrict__ d, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float4 v = d[i];
        v.x *= 2.f; v.y *= 2.f; v.z *= 2.f; v.w *= 2.f;
        d[i] = v;
    }
}

// H2D copy + kernel + D2H copy pipeline. Returns effective H2D GB/s
// (bytes moved one way per iteration, total time / total bytes).
// overlap=0: single stream, strictly sequential.
// overlap=1: two streams + double buffering, copy i+1 overlaps kernel i.
extern "C" double pipeline_bench(size_t bytes, int iters, int overlap) {
    size_t n4 = bytes / sizeof(float4);
    void *H[2], *D[2];
    cudaHostAlloc(&H[0], bytes, 0);
    cudaHostAlloc(&H[1], bytes, 0);
    cudaMalloc(&D[0], bytes);
    cudaMalloc(&D[1], bytes);
    cudaMemset(D[0], 1, bytes);
    cudaMemset(D[1], 1, bytes);

    int block = 256;
    size_t grid = (n4 + block - 1) / block;
    cudaStream_t s[2];
    cudaStreamCreate(&s[0]);
    cudaStreamCreate(&s[1]);
    for (int i = 0; i < 3; ++i)  // warmup
        copy_kernel<<<grid, block, 0, s[0]>>>((float4*)H[0], (float4*)D[0], n4);
    cudaDeviceSynchronize();

    auto step = [&](int k, cudaStream_t st) {
        cudaMemcpyAsync(D[k], H[k], bytes, cudaMemcpyHostToDevice, st);
        scale_kernel<<<grid, block, 0, st>>>((float4*)D[k], n4);
        cudaMemcpyAsync(H[k], D[k], bytes, cudaMemcpyDeviceToHost, st);
    };

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);

    float ms = 0;
    if (!overlap) {
        for (int i = 0; i < iters; ++i) {
            cudaEventRecord(e0, s[0]);
            step(0, s[0]);
            cudaEventRecord(e1, s[0]);
            cudaEventSynchronize(e1);
            float t;
            cudaEventElapsedTime(&t, e0, e1);
            ms += t;
        }
    } else {
        // issue everything async (2 streams), wall clock ~= GPU time
        double t0 = clock() / CLOCKS_PER_SEC;
        for (int i = 0; i < iters; ++i) step(i & 1, s[i & 1]);
        cudaStreamSynchronize(s[0]);
        cudaStreamSynchronize(s[1]);
        ms = (float)((clock() / CLOCKS_PER_SEC - t0) * 1000.0);
    }

    for (int k = 0; k < 2; ++k) {
        cudaFreeHost(H[k]);
        cudaFree(D[k]);
        cudaStreamDestroy(s[k]);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    return (double)iters * bytes / (ms / 1000.0) / 1e9;
}

extern "C" double vram_copy_bench(size_t bytes, int iters, int warmup) {
    size_t n4 = bytes / sizeof(float4);
    float4 *a, *b;
    cudaMalloc(&a, bytes);
    cudaMalloc(&b, bytes);
    cudaMemset(a, 1, bytes);

    int block = 256;
    size_t grid = (n4 + block - 1) / block;
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaEvent_t e1, e2;
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);

    auto run = [&]() { copy_kernel<<<grid, block, 0, stream>>>(a, b, n4); };

    for (int i = 0; i < warmup; ++i) run();
    float ms = 0;
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(e1, stream);
        run();
        cudaEventRecord(e2, stream);
        cudaEventSynchronize(e2);
        float t;
        cudaEventElapsedTime(&t, e1, e2);
        ms = (i == 0) ? t : (t < ms ? t : ms);  // best time
    }
    cudaFree(a);
    cudaFree(b);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    cudaStreamDestroy(stream);
    return 2.0 * bytes / (ms / 1000.0) / 1e9;  // read+write, GB/s
}
