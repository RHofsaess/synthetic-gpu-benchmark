// src/gflops_fma_benchmark.cpp
#include "gflops_fma_benchmark.h"
#include <cuda_fp16.h>
#include <iostream>

__global__ void fp32FmaKernel(float *a, float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] * b[i] + a[i];
}

__global__ void fp64FmaKernel(double *a, double *b, double *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] * b[i] + a[i];
}

__global__ void fp16FmaKernel(half *a, half *b, half *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __hadd(__hmul(a[i], b[i]), a[i]);
}

GflopsFmaBenchmark::GflopsFmaBenchmark(const std::string& precision)
    : BenchmarkBase("GFLOPS FMA (" + precision + ")"), precision_(precision) {}

void GflopsFmaBenchmark::RunFixedGFLOPS() {
    const int n = 100000000;
    void *a, *b, *c;
    size_t size = n * (precision_ == "FP32" ? sizeof(float) :
                       precision_ == "FP64" ? sizeof(double) : sizeof(half));

    cudaMalloc(&a, size);
    cudaMalloc(&b, size);
    cudaMalloc(&c, size);

    nvtxRangePushA("Fixed GFLOPS FMA Test");
    StartTimer();
    if (precision_ == "FP32") {
        fp32FmaKernel<<<(n + 255) / 256, 256>>>((float*)a, (float*)b, (float*)c, n);
    } else if (precision_ == "FP64") {
        fp64FmaKernel<<<(n + 255) / 256, 256>>>((double*)a, (double*)b, (double*)c, n);
    } else if (precision_ == "FP16") {
        fp16FmaKernel<<<(n + 255) / 256, 256>>>((half*)a, (half*)b, (half*)c, n);
    }
    cudaDeviceSynchronize();
    StopTimer();
    nvtxRangePop();

    double gflops = (2.0 * n) / (time_ms_ / 1000.0 * 1e9);
    metrics_.push_back("Fixed GFLOPS (FMA): " + std::to_string(gflops));

    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
}

void GflopsFmaBenchmark::RunMaxThroughput() {
    const double min_time_ms = 1000.0;
    int n = 1024;
    double max_gflops = 0.0;
    double current_time_ms = 0.0;

    nvtxRangePushA("Max Throughput FMA Test");
    while (current_time_ms < min_time_ms) {
        void *a, *b, *c;
        size_t size = n * (precision_ == "FP32" ? sizeof(float) :
                           precision_ == "FP64" ? sizeof(double) : sizeof(half));

        cudaMalloc(&a, size);
        cudaMalloc(&b, size);
        cudaMalloc(&c, size);

        StartTimer();
        if (precision_ == "FP32") {
            fp32FmaKernel<<<(n + 255) / 256, 256>>>((float*)a, (float*)b, (float*)c, n);
        } else if (precision_ == "FP64") {
            fp64FmaKernel<<<(n + 255) / 256, 256>>>((double*)a, (double*)b, (double*)c, n);
        } else if (precision_ == "FP16") {
            fp16FmaKernel<<<(n + 255) / 256, 256>>>((half*)a, (half*)b, (half*)c, n);
        }
        cudaDeviceSynchronize();
        StopTimer();
        current_time_ms = GetElapsedTime();

        double gflops = (2.0 * n) / (current_time_ms / 1000.0 * 1e9);
        if (gflops > max_gflops) max_gflops = gflops;

        cudaFree(a);
        cudaFree(b);
        cudaFree(c);

        n *= 2;
    }
    nvtxRangePop();

    metrics_.push_back("Max Throughput GFLOPS (FMA): " + std::to_string(max_gflops));
    score_ = max_gflops;
}

void GflopsFmaBenchmark::Run() {
    RunFixedGFLOPS();
    RunMaxThroughput();
    PrintResults();
}
