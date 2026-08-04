#include "aars/simulator.hpp"

#include <iomanip>
#include <iostream>

int main() {
    try {
        const std::vector<aars::Workload> workloads = aars::create_ai_workloads();
        const aars::RuntimeSimulator simulator;
        const aars::SimulationResult fifo =
            simulator.run(workloads, aars::SchedulingStrategy::fifo);
        const aars::SimulationResult optimized =
            simulator.run(workloads, aars::SchedulingStrategy::utilization_aware);

        const double improvement =
            100.0 * (optimized.utilization_percent - fifo.utilization_percent) /
            fifo.utilization_percent;

        std::cout << "AI Accelerator Runtime Simulator\n"
                  << "================================\n"
                  << "Workloads: " << workloads.size() << "\n"
                  << "Kernels: " << fifo.kernels_executed << "\n"
                  << "Tensor memory: " << std::fixed << std::setprecision(1)
                  << fifo.allocated_megabytes << " MiB\n"
                  << "Synchronization events: " << fifo.synchronization_events
                  << "\n\n"
                  << std::left << std::setw(22) << "Strategy" << std::right
                  << std::setw(16) << "Makespan (ms)"
                  << std::setw(18) << "Utilization (%)" << "\n"
                  << std::string(56, '-') << "\n";

        for (const aars::SimulationResult* result : {&fifo, &optimized}) {
            std::cout << std::left << std::setw(22)
                      << aars::strategy_name(result->strategy) << std::right
                      << std::setw(16) << std::setprecision(2)
                      << result->makespan_ms << std::setw(18)
                      << result->utilization_percent << "\n";
        }

        std::cout << "\nRelative utilization improvement: "
                  << std::setprecision(1) << improvement << "%\n"
                  << "25% improvement target: "
                  << (improvement >= 25.0 ? "ACHIEVED" : "NOT ACHIEVED") << "\n";
        return improvement >= 25.0 ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "Simulation failed: " << error.what() << "\n";
        return 1;
    }
}
