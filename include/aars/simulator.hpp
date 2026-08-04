#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aars {

enum class SchedulingStrategy {
    fifo,
    utilization_aware,
};

struct TensorSpec {
    std::string name;
    std::size_t bytes;
};

struct KernelSpec {
    std::string name;
    double duration_ms;
    unsigned compute_units;
    std::vector<std::size_t> dependencies;
};

struct Workload {
    std::string name;
    std::vector<TensorSpec> tensors;
    std::vector<KernelSpec> kernels;
};

struct AcceleratorConfig {
    unsigned compute_units = 64;
    std::size_t memory_bytes = 16ULL * 1024 * 1024 * 1024;
};

struct SimulationResult {
    SchedulingStrategy strategy;
    double makespan_ms;
    double utilization_percent;
    double allocated_megabytes;
    std::size_t kernels_executed;
    std::size_t synchronization_events;
};

class TensorAllocator {
public:
    explicit TensorAllocator(std::size_t capacity_bytes);
    ~TensorAllocator();

    TensorAllocator(const TensorAllocator&) = delete;
    TensorAllocator& operator=(const TensorAllocator&) = delete;

    void allocate(const TensorSpec& tensor);
    void release_all();
    std::size_t allocated_bytes() const;

private:
    struct Allocation;
    std::size_t capacity_bytes_;
    std::size_t allocated_bytes_ = 0;
    std::vector<Allocation> allocations_;
};

class RuntimeSimulator {
public:
    explicit RuntimeSimulator(AcceleratorConfig config = {});
    SimulationResult run(
        const std::vector<Workload>& workloads,
        SchedulingStrategy strategy) const;

private:
    AcceleratorConfig config_;
};

std::vector<Workload> create_ai_workloads();
const char* strategy_name(SchedulingStrategy strategy);

}  // namespace aars