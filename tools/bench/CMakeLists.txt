# ucr_bench, the benchmark's renderer: one stage through Hydra, timings as JSON. tools/bench/bench.py
# drives it (docs/PERFORMANCE_PLAN.md, phase 0). Not installed.
add_executable(ucr_bench main.cpp)
target_link_libraries(ucr_bench PRIVATE usdImagingGL usdGeom usd)
add_dependencies(ucr_bench hdUcr)
set_target_properties(ucr_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${UCR_PXR_ROOT}/lib")
