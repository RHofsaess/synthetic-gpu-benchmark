// include/gflops_gemm_benchmark.h
#pragma once
#include "benchmark_base.h"

class GflopsGemmBenchmark : public BenchmarkBase {
public:
    GflopsGemmBenchmark(const std::string& precision);
    void Run() override;

private:
    std::string precision_;
    void RunFixedGFLOPS();
    void RunMaxThroughput();
};
