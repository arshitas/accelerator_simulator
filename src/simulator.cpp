#include "aars/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef AARS_USE_HIP
#include <hip/hip_runtime.h>
#endif

namespace aars {

struct TensorAllocator::Allocation {
    std::size_t bytes;
#ifdef AARS_USE_HIP
    void* device_ptr;
#endif
};

TensorAllocator::TensorAllocator(std::size_t capacity_bytes)
    : capacity_bytes_(capacity_bytes) {}

TensorAllocator::~TensorAllocator() {
    release_all();
}

void TensorAllocator::allocate(const TensorSpec& tensor) {
    if (tensor.bytes == 0) {
        throw std::invalid_argument("tensor allocation must be non-zero");
    }
    if (tensor.bytes > capacity_bytes_ - allocated_bytes_) {
        throw std::runtime_error("accelerator memory capacity exceeded");
    }

#ifdef AARS_USE_HIP
    void* device_ptr = nullptr;
    const hipError_t status = hipMalloc(&device_ptr, tensor.bytes);
    if (status != hipSuccess) {
        throw std::runtime_error(
            std::string("hipMalloc failed: ") + hipGetErrorString(status));
    }
    allocations_.push_back({tensor.bytes, device_ptr});
#else
    allocations_.push_back({tensor.bytes});
#endif
    allocated_bytes_ += tensor.bytes;
}

void TensorAllocator::release_all() {
#ifdef AARS_USE_HIP
    for (const Allocation& allocation : allocations_) {
        hipFree(allocation.device_ptr);
    }
#endif
    allocations_.clear();
    allocated_bytes_ = 0;
}

std::size_t TensorAllocator::allocated_bytes() const {
    return allocated_bytes_;
}

namespace {

struct KernelState {
    const KernelSpec* spec;
    std::size_t workload_index;
    std::size_t kernel_index;
    std::size_t submission_order;
    bool launched = false;
    bool completed = false;
};

struct RunningKernel {
    std::size_t state_index;
    double finish_time;
};

bool dependencies_complete(
    const KernelState& state,
    const std::vector<std::vector<std::size_t>>& state_lookup,
    const std::vector<KernelState>& states) {
    for (const std::size_t dependency : state.spec->dependencies) {
        if (dependency >= state.kernel_index) {
            throw std::invalid_argument(
                "kernel dependencies must reference an earlier kernel");
        }
        if (!states[state_lookup[state.workload_index][dependency]].completed) {
            return false;
        }
    }
    return true;
}

}  // namespace

RuntimeSimulator::RuntimeSimulator(AcceleratorConfig config) : config_(config) {
    if (config_.compute_units == 0 || config_.memory_bytes == 0) {
        throw std::invalid_argument("accelerator capacity must be non-zero");
    }
}

SimulationResult RuntimeSimulator::run(
    const std::vector<Workload>& workloads,
    SchedulingStrategy strategy) const {
    if (workloads.empty()) {
        throw std::invalid_argument("at least one workload is required");
    }

    TensorAllocator allocator(config_.memory_bytes);
    for (const Workload& workload : workloads) {
        for (const TensorSpec& tensor : workload.tensors) {
            allocator.allocate(tensor);
        }
    }
    const double allocated_megabytes =
        static_cast<double>(allocator.allocated_bytes()) / (1024.0 * 1024.0);

    std::vector<KernelState> states;
    std::vector<std::vector<std::size_t>> state_lookup(workloads.size());
    std::size_t submission_order = 0;
    for (std::size_t w = 0; w < workloads.size(); ++w) {
        state_lookup[w].reserve(workloads[w].kernels.size());
        for (std::size_t k = 0; k < workloads[w].kernels.size(); ++k) {
            const KernelSpec& kernel = workloads[w].kernels[k];
            if (kernel.duration_ms <= 0.0 || kernel.compute_units == 0 ||
                kernel.compute_units > config_.compute_units) {
                throw std::invalid_argument("invalid kernel resource request");
            }
            state_lookup[w].push_back(states.size());
            states.push_back({&kernel, w, k, submission_order++});
        }
    }

    double now = 0.0;
    double occupied_cu_ms = 0.0;
    unsigned available_compute_units = config_.compute_units;
    std::size_t completed_count = 0;
    std::size_t synchronization_events = 0;
    std::vector<RunningKernel> running;

    while (completed_count < states.size()) {
        std::vector<std::size_t> ready;
        for (std::size_t i = 0; i < states.size(); ++i) {
            if (!states[i].launched &&
                dependencies_complete(states[i], state_lookup, states)) {
                ready.push_back(i);
            }
        }

        if (strategy == SchedulingStrategy::utilization_aware) {
            std::stable_sort(
                ready.begin(), ready.end(), [&](std::size_t left, std::size_t right) {
                    const KernelState& lhs = states[left];
                    const KernelState& rhs = states[right];
                    if (lhs.spec->compute_units != rhs.spec->compute_units) {
                        return lhs.spec->compute_units > rhs.spec->compute_units;
                    }
                    return lhs.submission_order < rhs.submission_order;
                });
        }

        bool launched_any = false;
        for (const std::size_t state_index : ready) {
            KernelState& state = states[state_index];
            if (strategy == SchedulingStrategy::fifo && !running.empty()) {
                break;
            }
            if (state.spec->compute_units <= available_compute_units) {
                state.launched = true;
                available_compute_units -= state.spec->compute_units;
                running.push_back({state_index, now + state.spec->duration_ms});
                launched_any = true;
                if (strategy == SchedulingStrategy::fifo) {
                    break;
                }
            }
        }

        if (running.empty()) {
            if (!launched_any) {
                throw std::runtime_error("kernel dependency graph cannot progress");
            }
            continue;
        }

        const double next_completion = std::min_element(
            running.begin(), running.end(),
            [](const RunningKernel& left, const RunningKernel& right) {
                return left.finish_time < right.finish_time;
            })->finish_time;

        unsigned active_compute_units = 0;
        for (const RunningKernel& kernel : running) {
            active_compute_units += states[kernel.state_index].spec->compute_units;
        }
        occupied_cu_ms += active_compute_units * (next_completion - now);
        now = next_completion;

        auto current = running.begin();
        while (current != running.end()) {
            if (std::abs(current->finish_time - now) <
                std::numeric_limits<double>::epsilon() * 16) {
                KernelState& state = states[current->state_index];
                state.completed = true;
                available_compute_units += state.spec->compute_units;
                ++completed_count;
                synchronization_events += state.spec->dependencies.size();
                current = running.erase(current);
            } else {
                ++current;
            }
        }
    }

    return {
        strategy,
        now,
        100.0 * occupied_cu_ms / (config_.compute_units * now),
        allocated_megabytes,
        completed_count,
        synchronization_events,
    };
}

const char* strategy_name(SchedulingStrategy strategy) {
    switch (strategy) {
        case SchedulingStrategy::fifo:
            return "FIFO";
        case SchedulingStrategy::utilization_aware:
            return "Utilization-aware";
    }
    return "Unknown";
}

}  // namespace aars
