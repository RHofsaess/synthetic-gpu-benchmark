// src/benchmark_base.cpp
#include "benchmark_base.h"
#include <iostream>

BenchmarkBase::BenchmarkBase(const std::string& name)
    : name_(name), time_ms_(0.0), score_(0.0) {
    cudaEventCreate(&start_event_);
    cudaEventCreate(&stop_event_);
}

BenchmarkBase::~BenchmarkBase() {
    cudaEventDestroy(start_event_);
    cudaEventDestroy(stop_event_);
}

void BenchmarkBase::StartTimer() {
    cudaEventRecord(start_event_);
}

void BenchmarkBase::StopTimer() {
    cudaEventRecord(stop_event_);
    cudaEventSynchronize(stop_event_);
    cudaEventElapsedTime(&time_ms_, start_event_, stop_event_);
}

double BenchmarkBase::GetElapsedTime() const {
    return time_ms_;
}

void BenchmarkBase::PrintResults() const {
    std::cout << "Benchmark: " << name_ << std::endl;
    std::cout << "  Time: " << time_ms_ << " ms" << std::endl;
    std::cout << "  Score: " << score_ << std::endl;
    for (const auto& metric : metrics_) {
        std::cout << "  " << metric << std::endl;
    }
}
