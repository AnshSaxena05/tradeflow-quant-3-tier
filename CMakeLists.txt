cmake_minimum_required(VERSION 3.20)
project(micro_exec_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(micro_exec_headers INTERFACE)
target_include_directories(micro_exec_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/layer2_engine_cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/layer3_ml_overlay"
)

function(apply_hft_compile_flags target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /O2 /W4)
    elseif(MINGW)
        # MSVC-built CPython on Windows x64 guarantees 16-byte stack alignment;
        # realign stack and avoid AVX-512/AVX2 alignment assumptions across the .pyd boundary.
        target_compile_options(${target_name} PRIVATE -O3 -mstackrealign -Wall -Wextra -Wpedantic)
    else()
        target_compile_options(${target_name} PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# C++20 Unit Tests
add_executable(cpp_unit_tests tests/cpp_unit_tests.cpp)
target_link_libraries(cpp_unit_tests PRIVATE micro_exec_headers)
apply_hft_compile_flags(cpp_unit_tests)

# C++20 Latency Benchmark
add_executable(cpp_latency_bench benchmarks/cpp_latency_bench.cpp)
target_link_libraries(cpp_latency_bench PRIVATE micro_exec_headers)
apply_hft_compile_flags(cpp_latency_bench)

# Optional pybind11 Python extension module
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bindings/pybind_module.cpp")
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    if(NOT DEFINED pybind11_DIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE pybind11_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
    endif()
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(micro_exec_cpp_ext bindings/pybind_module.cpp)
    target_link_libraries(micro_exec_cpp_ext PRIVATE micro_exec_headers)
    apply_hft_compile_flags(micro_exec_cpp_ext)
    if(MINGW)
        target_link_options(micro_exec_cpp_ext PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
    set_target_properties(micro_exec_cpp_ext PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()

enable_testing()
add_test(NAME cpp_layer2_unit_tests COMMAND cpp_unit_tests)
