#include "aars/simulator.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

}  // namespace

int main() {
    try {
        const std::vector<aars::Workload> workloads = aars::create_ai_workloads();
        require(workloads.size() == 10, "expected 10 workloads");

        const aars::RuntimeSimulator simulator;
        const aars::SimulationResult fifo =
            simulator.run(workloads, aars::SchedulingStrategy::fifo);
        const aars::SimulationResult optimized =
            simulator.run(workloads, aars::SchedulingStrategy::utilization_aware);

        require(fifo.kernels_executed == 30, "expected 30 kernels");
        require(
            optimized.kernels_executed == fifo.kernels_executed,
            "strategies executed different kernel counts");
        require(fifo.synchronization_events == 20, "expected 20 sync events");
        require(
            optimized.makespan_ms < fifo.makespan_ms,
            "optimized makespan did not improve");
        require(
            optimized.utilization_percent > fifo.utilization_percent,
            "optimized utilization did not improve");

        const double improvement =
            100.0 * (optimized.utilization_percent - fifo.utilization_percent) /
            fifo.utilization_percent;
        require(improvement >= 25.0, "25% utilization target was not met");

        bool capacity_error = false;
        try {
            aars::RuntimeSimulator tiny({64, 1024});
            tiny.run(workloads, aars::SchedulingStrategy::fifo);
        } catch (const std::runtime_error&) {
            capacity_error = true;
        }
        require(capacity_error, "memory capacity error was not reported");

        std::cout << "All simulator tests passed; utilization improved by "
                  << std::round(improvement) << "%.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failure: " << error.what() << "\n";
        return 1;
    }
}