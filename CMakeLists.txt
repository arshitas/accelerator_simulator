cmake_minimum_required(VERSION 3.20)
project(ai_accelerator_runtime_simulator LANGUAGES CXX)

option(AARS_USE_HIP "Back simulated tensor allocations with hipMalloc/hipFree" OFF)

add_library(aars
    src/simulator.cpp
    src/workloads.cpp
)
target_include_directories(aars PUBLIC include)
target_compile_features(aars PUBLIC cxx_std_17)

if(AARS_USE_HIP)
    find_package(hip REQUIRED)
    target_compile_definitions(aars PUBLIC AARS_USE_HIP=1)
    target_link_libraries(aars PUBLIC hip::host)
endif()

add_executable(accelerator-sim src/main.cpp)
target_link_libraries(accelerator-sim PRIVATE aars)

enable_testing()
add_executable(simulator-tests tests/simulator_tests.cpp)
target_link_libraries(simulator-tests PRIVATE aars)
add_test(NAME simulator-tests COMMAND simulator-tests)