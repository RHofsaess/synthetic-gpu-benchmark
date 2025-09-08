// include/benchmark_base.h
#pragma once
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <nvToolsExt.h>

class BenchmarkBase {
public:
    BenchmarkBase(const std::string& name);
    virtual ~BenchmarkBase();

    virtual void Run() = 0;
    void PrintResults() const;

protected:
    std::string name_;
    double time_ms_;
    double score_;
    std::vector<std::string> metrics_;

    void StartTimer();
    void StopTimer();
    double GetElapsedTime() const;

private:
    cudaEvent_t start_event_;
    cudaEvent_t stop_event_;
};