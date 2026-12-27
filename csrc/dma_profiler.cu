#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

__global__ void fma_compute_kernel(float* __restrict__ data, size_t n, int iters) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float x = data[i];
        #pragma unroll 4
        for (int k = 0; k < iters; ++k) {
            x = fmaf(x, 1.000001f, 0.000001f);
        }
        data[i] = x;
    }
}

__global__ void router_logits_kernel(float* __restrict__ logits, int batch_size, int num_experts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_experts;
    if (idx < total) {
        logits[idx] = 0.125f * static_cast<float>((idx % num_experts) + 1);
    }
}

__global__ void expert_work_kernel(const float* __restrict__ logits, float* __restrict__ out,
                                   int batch_size, int hidden_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * hidden_dim;
    if (idx < total) {
        int b = idx / hidden_dim;
        float gate = logits[b * 8];
        float v = static_cast<float>(idx % 64) * 0.01f;
        for (int k = 0; k < 16; ++k) {
            v = fmaf(v, 1.0001f, gate * 0.001f);
        }
        out[idx] = v;
    }
}

static double measure_h2d_gbps(void* dst, const void* src, size_t bytes, bool async_stream, int reps) {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    // Warmup
    CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, stream));
    for (int r = 0; r < reps; ++r) {
        if (async_stream) {
            CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
        } else {
            CHECK_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
        }
    }
    CHECK_CUDA(cudaEventRecord(ev1, stream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));

    double total_gb = (static_cast<double>(bytes) * reps) / 1e9;
    return total_gb / (ms / 1e3);
}

static double measure_d2h_gbps(void* dst, const void* src, size_t bytes, int reps) {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, stream));
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    }
    CHECK_CUDA(cudaEventRecord(ev1, stream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));

    double total_gb = (static_cast<double>(bytes) * reps) / 1e9;
    return total_gb / (ms / 1e3);
}

struct OverlapResult {
    double serial_pageable_ms;
    double serial_pinned_ms;
    double overlap_2stream_ms;
    double compute_only_ms;
    double h2d_only_ms;
    double checksum;
};

static OverlapResult run_overlap_bench(size_t chunk_bytes, int num_chunks, int compute_iters) {
    size_t chunk_elems = chunk_bytes / sizeof(float);
    size_t total_bytes = chunk_bytes * num_chunks;

    float* h_pageable = static_cast<float*>(std::malloc(total_bytes));
    float* h_pinned = nullptr;
    CHECK_CUDA(cudaMallocHost(&h_pinned, total_bytes));
    for (size_t i = 0; i < chunk_elems * num_chunks; ++i) {
        float val = 1.0f;
        h_pageable[i] = val;
        h_pinned[i] = val;
    }

    float* d_buf[2] = {nullptr, nullptr};
    CHECK_CUDA(cudaMalloc(&d_buf[0], chunk_bytes));
    CHECK_CUDA(cudaMalloc(&d_buf[1], chunk_bytes));

    int threads = 256;
    int blocks = 256;

    // 1. Serial pageable
    auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < num_chunks; ++c) {
        CHECK_CUDA(cudaMemcpy(d_buf[0], h_pageable + c * chunk_elems, chunk_bytes,
                              cudaMemcpyHostToDevice));
        fma_compute_kernel<<<blocks, threads>>>(d_buf[0], chunk_elems, compute_iters);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    double serial_pageable_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 2. Serial pinned (single stream)
    cudaStream_t s_single;
    CHECK_CUDA(cudaStreamCreate(&s_single));
    t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < num_chunks; ++c) {
        CHECK_CUDA(cudaMemcpyAsync(d_buf[0], h_pinned + c * chunk_elems, chunk_bytes,
                                   cudaMemcpyHostToDevice, s_single));
        fma_compute_kernel<<<blocks, threads, 0, s_single>>>(d_buf[0], chunk_elems, compute_iters);
    }
    CHECK_CUDA(cudaStreamSynchronize(s_single));
    t1 = std::chrono::steady_clock::now();
    double serial_pinned_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK_CUDA(cudaStreamDestroy(s_single));

    // 3. Double-buffered 2-stream overlap
    cudaStream_t copy_stream, compute_stream;
    CHECK_CUDA(cudaStreamCreate(&copy_stream));
    CHECK_CUDA(cudaStreamCreate(&compute_stream));
    cudaEvent_t copy_done[2], compute_done[2];
    for (int i = 0; i < 2; ++i) {
        CHECK_CUDA(cudaEventCreate(&copy_done[i]));
        CHECK_CUDA(cudaEventCreate(&compute_done[i]));
    }

    t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < num_chunks; ++c) {
        int slot = c & 1;
        if (c >= 2) {
            CHECK_CUDA(cudaStreamWaitEvent(copy_stream, compute_done[slot], 0));
        }
        CHECK_CUDA(cudaMemcpyAsync(d_buf[slot], h_pinned + c * chunk_elems, chunk_bytes,
                                   cudaMemcpyHostToDevice, copy_stream));
        CHECK_CUDA(cudaEventRecord(copy_done[slot], copy_stream));

        CHECK_CUDA(cudaStreamWaitEvent(compute_stream, copy_done[slot], 0));
        fma_compute_kernel<<<blocks, threads, 0, compute_stream>>>(d_buf[slot], chunk_elems, compute_iters);
        CHECK_CUDA(cudaEventRecord(compute_done[slot], compute_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    t1 = std::chrono::steady_clock::now();
    double overlap_2stream_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Checksum of last chunk
    std::vector<float> h_check(chunk_elems);
    CHECK_CUDA(cudaMemcpy(h_check.data(), d_buf[(num_chunks - 1) & 1], chunk_bytes,
                          cudaMemcpyDeviceToHost));
    double checksum = 0.0;
    for (size_t i = 0; i < 1024; ++i) checksum += h_check[i];

    // 4. Compute-only and H2D-only baselines
    t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < num_chunks; ++c) {
        fma_compute_kernel<<<blocks, threads, 0, compute_stream>>>(d_buf[0], chunk_elems, compute_iters);
    }
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    t1 = std::chrono::steady_clock::now();
    double compute_only_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < num_chunks; ++c) {
        CHECK_CUDA(cudaMemcpyAsync(d_buf[c & 1], h_pinned + c * chunk_elems, chunk_bytes,
                                   cudaMemcpyHostToDevice, copy_stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(copy_stream));
    t1 = std::chrono::steady_clock::now();
    double h2d_only_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (int i = 0; i < 2; ++i) {
        CHECK_CUDA(cudaEventDestroy(copy_done[i]));
        CHECK_CUDA(cudaEventDestroy(compute_done[i]));
    }
    CHECK_CUDA(cudaStreamDestroy(copy_stream));
    CHECK_CUDA(cudaStreamDestroy(compute_stream));
    CHECK_CUDA(cudaFree(d_buf[0]));
    CHECK_CUDA(cudaFree(d_buf[1]));
    CHECK_CUDA(cudaFreeHost(h_pinned));
    std::free(h_pageable);

    return {serial_pageable_ms, serial_pinned_ms, overlap_2stream_ms,
            compute_only_ms, h2d_only_ms, checksum};
}

static void run_d2h_bypass_bench(int batch_size, int layers, int hidden_dim,
                                 double* out_sync_ms, double* out_bypass_ms) {
    const int num_experts = 8;
    float* d_logits = nullptr;
    float* d_out = nullptr;
    float* h_logits = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, batch_size * num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, batch_size * hidden_dim * sizeof(float)));
    CHECK_CUDA(cudaMallocHost(&h_logits, batch_size * num_experts * sizeof(float)));

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // Warmup
    router_logits_kernel<<<1, 128, 0, stream>>>(d_logits, batch_size, num_experts);
    expert_work_kernel<<<(batch_size * hidden_dim + 255) / 256, 256, 0, stream>>>(
        d_logits, d_out, batch_size, hidden_dim);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Sync D2H per layer (SGLang #44656 / llama.cpp #25859 pattern)
    auto t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < layers; ++l) {
        router_logits_kernel<<<1, 128, 0, stream>>>(d_logits, batch_size, num_experts);
        CHECK_CUDA(cudaMemcpyAsync(h_logits, d_logits, batch_size * num_experts * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        expert_work_kernel<<<(batch_size * hidden_dim + 255) / 256, 256, 0, stream>>>(
            d_logits, d_out, batch_size, hidden_dim);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::steady_clock::now();
    *out_sync_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Bypassed device-only routing (sync once at end)
    t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < layers; ++l) {
        router_logits_kernel<<<1, 128, 0, stream>>>(d_logits, batch_size, num_experts);
        expert_work_kernel<<<(batch_size * hidden_dim + 255) / 256, 256, 0, stream>>>(
            d_logits, d_out, batch_size, hidden_dim);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    t1 = std::chrono::steady_clock::now();
    *out_bypass_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFreeHost(h_logits));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_logits));
}

int main(int argc, char** argv) {
    int compute_iters = 256;
    if (argc >= 2) {
        compute_iters = std::atoi(argv[1]);
        if (compute_iters <= 0) compute_iters = 256;
    }

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    // 1. Bandwidth sweep (64 MB)
    const size_t bw_bytes = 64ULL * 1024 * 1024;
    void* d_bw = nullptr;
    void* h_page = std::malloc(bw_bytes);
    void* h_reg = std::malloc(bw_bytes);
    void* h_pin = nullptr;
    std::memset(h_page, 1, bw_bytes);
    std::memset(h_reg, 2, bw_bytes);
    CHECK_CUDA(cudaMalloc(&d_bw, bw_bytes));
    CHECK_CUDA(cudaMallocHost(&h_pin, bw_bytes));
    std::memset(h_pin, 3, bw_bytes);

    double pageable_gbps = measure_h2d_gbps(d_bw, h_page, bw_bytes, false, 4);
    CHECK_CUDA(cudaHostRegister(h_reg, bw_bytes, cudaHostRegisterDefault));
    double pinned_reg_gbps = measure_h2d_gbps(d_bw, h_reg, bw_bytes, true, 4);
    CHECK_CUDA(cudaHostUnregister(h_reg));
    double pinned_alloc_gbps = measure_h2d_gbps(d_bw, h_pin, bw_bytes, true, 4);
    double d2h_pinned_gbps = measure_d2h_gbps(h_pin, d_bw, bw_bytes, 4);

    CHECK_CUDA(cudaFreeHost(h_pin));
    CHECK_CUDA(cudaFree(d_bw));
    std::free(h_reg);
    std::free(h_page);

    // 2. Overlap benchmark (8 x 16 MB = 128 MB)
    OverlapResult ov = run_overlap_bench(16ULL * 1024 * 1024, 8, compute_iters);

    // 3. Batch-adaptive D2H sync bypass (B in {1, 4, 8, 16})
    int batches[4] = {1, 4, 8, 16};
    double sync_ms[4] = {0};
    double bypass_ms[4] = {0};
    for (int i = 0; i < 4; ++i) {
        run_d2h_bypass_bench(batches[i], 28, 4096, &sync_ms[i], &bypass_ms[i]);
    }

    std::printf("{\n");
    std::printf("  \"device\": \"%s\",\n", prop.name);
    std::printf("  \"bandwidth_64mb_gbps\": {\n");
    std::printf("    \"pageable_h2d\": %.3f,\n", pageable_gbps);
    std::printf("    \"cudaHostRegister_h2d\": %.3f,\n", pinned_reg_gbps);
    std::printf("    \"cudaMallocHost_h2d\": %.3f,\n", pinned_alloc_gbps);
    std::printf("    \"pinned_d2h\": %.3f\n", d2h_pinned_gbps);
    std::printf("  },\n");
    std::printf("  \"overlap_128mb\": {\n");
    std::printf("    \"compute_iters\": %d,\n", compute_iters);
    std::printf("    \"serial_pageable_ms\": %.3f,\n", ov.serial_pageable_ms);
    std::printf("    \"serial_pinned_ms\": %.3f,\n", ov.serial_pinned_ms);
    std::printf("    \"overlap_2stream_ms\": %.3f,\n", ov.overlap_2stream_ms);
    std::printf("    \"compute_only_ms\": %.3f,\n", ov.compute_only_ms);
    std::printf("    \"h2d_only_ms\": %.3f,\n", ov.h2d_only_ms);
    std::printf("    \"checksum\": %.3f\n", ov.checksum);
    std::printf("  },\n");
    std::printf("  \"d2h_bypass\": [\n");
    for (int i = 0; i < 4; ++i) {
        double sp = bypass_ms[i] > 0.0 ? sync_ms[i] / bypass_ms[i] : 0.0;
        std::printf("    {\"batch\": %d, \"sync_ms\": %.3f, \"bypass_ms\": %.3f, \"speedup\": %.3f}%s\n",
                    batches[i], sync_ms[i], bypass_ms[i], sp, i < 3 ? "," : "");
    }
    std::printf("  ]\n");
    std::printf("}\n");
    return 0;
}
