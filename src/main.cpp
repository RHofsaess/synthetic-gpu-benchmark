// src/main.cpp
#include "gflops_fma_benchmark.h"
#include "gflops_gemm_benchmark.h"
#include <vector>

int main() {
    std::vector<BenchmarkBase*> benchmarks = {
        new GflopsFmaBenchmark("FP32"),
        new GflopsFmaBenchmark("FP64"),
        new GflopsFmaBenchmark("FP16"),
        new GflopsGemmBenchmark("FP32"),
        new GflopsGemmBenchmark("FP64"),
        new GflopsGemmBenchmark("FP16"),
    };

    for (auto benchmark : benchmarks) {
        benchmark->Run();
        delete benchmark;
    }

    return 0;
}