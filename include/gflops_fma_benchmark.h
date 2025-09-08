// include/gflops_fma_benchmark.h
#pragma once
#include "benchmark_base.h"

class GflopsFmaBenchmark : public BenchmarkBase {
public:
    GflopsFmaBenchmark(const std::string& precision);
    void Run() override;

private:
    std::string precision_;
    void RunFixedGFLOPS();
    void RunMaxThroughput();
};