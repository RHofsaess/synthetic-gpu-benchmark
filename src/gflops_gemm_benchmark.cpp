// src/gflops_gemm_benchmark.cpp
#include "gflops_gemm_benchmark.h"
#include <cuda_fp16.h>
#include <iostream>

template<typename T>
__global__ void gemmKernel(T *A, T *B, T *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        T sum = 0;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

GflopsGemmBenchmark::GflopsGemmBenchmark(const std::string& precision)
    : BenchmarkBase("GFLOPS GEMM (" + precision + ")"), precision_(precision) {}

void GflopsGemmBenchmark::RunFixedGFLOPS() {
    const int n = 512;
    int M = n, N = n, K = n;
    void *A, *B, *C;
    size_t size = M * N * (precision_ == "FP32" ? sizeof(float) :
                           precision_ == "FP64" ? sizeof(double) : sizeof(half));

    cudaMalloc(&A, size);
    cudaMalloc(&B, size);
    cudaMalloc(&C, size);

    nvtxRangePushA("Fixed GFLOPS GEMM Test");
    StartTimer();
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    if (precision_ == "FP32") {
        gemmKernel<<<grid, block>>>((float*)A, (float*)B, (float*)C, M, N, K);
    } else if (precision_ == "FP64") {
        gemmKernel<<<grid, block>>>((double*)A, (double*)B, (double*)C, M, N, K);
    } else if (precision_ == "FP16") {
        gemmKernel<<<grid, block>>>((half*)A, (half*)B, (half*)C, M, N, K);
    }
    cudaDeviceSynchronize();
    StopTimer();
    nvtxRangePop();

    double gflops = (2.0 * M * N * K) / (time_ms_ / 1000.0 * 1e9);
    metrics_.push_back("Fixed GFLOPS (GEMM): " + std::to_string(gflops));

    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
}

void GflopsGemmBenchmark::RunMaxThroughput() {
    const double min_time_ms = 1000.0;
    int n = 32;
    double max_gflops = 0.0;
    double current_time_ms = 0.0;

    nvtxRangePushA("Max Throughput GEMM Test");
    while (current_time_ms < min_time_ms) {
        int M = n, N = n, K = n;
        void *A, *B, *C;
        size_t size = M * N * (precision_ == "FP32" ? sizeof(float) :
                               precision_ == "FP64" ? sizeof(double) : sizeof(half));

        cudaMalloc(&A, size);
        cudaMalloc(&B, size);
        cudaMalloc(&C, size);

        StartTimer();
        dim3 block(16, 16);
        dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
        if (precision_ == "FP32") {
            gemmKernel<<<grid, block>>>((float*)A, (float*)B, (float*)C, M, N, K);
        } else if (precision_ == "FP64") {
            gemmKernel<<<grid, block>>>((double*)A, (double*)B, (double*)C, M, N, K);
        } else if (precision_ == "FP16") {
            gemmKernel<<<grid, block>>>((half*)A, (half*)B, (half*)C, M, N, K);
        }
        cudaDeviceSynchronize();
        StopTimer();
        current_time_ms = GetElapsedTime();

        double gflops = (2.0 * M * N * K) / (current_time_ms / 1000.0 * 1e9);
        if (gflops > max_gflops) max_gflops = gflops;

        cudaFree(A);
        cudaFree(B);
        cudaFree(C);

        n *= 2;
    }
    nvtxRangePop();

    metrics_.push_back("Max Throughput GFLOPS (GEMM): " + std::to_string(max_gflops));
    score_ = max_gflops;
}

void GflopsGemmBenchmark::Run() {
    RunFixedGFLOPS();
    RunMaxThroughput();
    PrintResults();
}
