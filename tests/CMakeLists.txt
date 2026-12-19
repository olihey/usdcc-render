# Material compiler tests: MaterialX stdlib coverage and folded values against hand-computed
# ones. They read the MaterialX libraries of the OpenUSD install.
add_executable(material_tests material_tests.cpp)
target_link_libraries(material_tests PRIVATE ucr_material)
add_test(NAME material_tests
         COMMAND material_tests "${UCR_PXR_ROOT}/libraries")
set_tests_properties(material_tests PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib")
set_target_properties(material_tests PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Render stats (progress) and adaptive sampling, through UsdImagingGL with the built plugin.
add_executable(render_stats_test render_stats_test.cpp)
target_link_libraries(render_stats_test PRIVATE usdImagingGL usd)
add_dependencies(render_stats_test hdUcr)
add_test(NAME render_stats_test
         COMMAND render_stats_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes/m2_patterns.usda")
set_tests_properties(render_stats_test PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR}")
set_target_properties(render_stats_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# UsdLux lights against irradiance computed by hand, direct lighting only.
add_executable(light_test light_test.cpp)
target_link_libraries(light_test PRIVATE usdImagingGL usd)
add_dependencies(light_test hdUcr)
add_test(NAME light_test COMMAND light_test)
set_tests_properties(light_test PROPERTIES
    ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR}")
set_target_properties(light_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Interactive latencies against the budgets of docs/ARCHITECTURE.md §11.
add_executable(latency_test latency_test.cpp)
target_link_libraries(latency_test PRIVATE usdImagingGL usd usdGeom usdShade)
add_dependencies(latency_test hdUcr)
set_target_properties(latency_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Interactive frames against converged ones, and that a moved scene converges like a fresh one.
add_executable(interactive_test interactive_test.cpp)
target_link_libraries(interactive_test PRIVATE usdImagingGL usd usdGeom usdLux usdShade)
add_dependencies(interactive_test hdUcr)
set_target_properties(interactive_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Prims with the same geometry share one mesh, and the image is the same as if they did not.
add_executable(mesh_sharing_test mesh_sharing_test.cpp)
target_link_libraries(mesh_sharing_test PRIVATE usdImagingGL usd usdGeom usdShade)
add_dependencies(mesh_sharing_test hdUcr)
set_target_properties(mesh_sharing_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Subdivision surfaces at the levels of an application's complexity.
add_executable(subdivision_test subdivision_test.cpp)
target_link_libraries(subdivision_test PRIVATE usdImagingGL usd usdGeom)
add_dependencies(subdivision_test hdUcr)
set_target_properties(subdivision_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# Light path expressions, AOV names and Cryptomatte's hash by themselves.
add_executable(lpe_test lpe_test.cpp)
target_link_libraries(lpe_test PRIVATE ucr_output)
add_test(NAME lpe_test COMMAND lpe_test)

# AOVs of whole images: passes that add up, guides, Cryptomatte.
add_executable(aov_test aov_test.cpp)
target_link_libraries(aov_test PRIVATE ucr_device usdImagingGL usd kind)
add_dependencies(aov_test hdUcr)
set_target_properties(aov_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

# The files of the command line renderer.
add_executable(exr_test exr_test.cpp)
target_link_libraries(exr_test PRIVATE OpenEXR::OpenEXR)
add_dependencies(exr_test ucr)
set_target_properties(exr_test PROPERTIES BUILD_RPATH "${UCR_PXR_ROOT}/lib")

if(UCR_ENABLE_METAL)
    add_test(NAME exr_test COMMAND exr_test $<TARGET_FILE:ucr> "${CMAKE_CURRENT_SOURCE_DIR}/scenes/m5_products.usda")
    add_test(NAME aov_test COMMAND aov_test "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
    add_test(NAME mesh_sharing_test COMMAND mesh_sharing_test)
    add_test(NAME subdivision_test COMMAND subdivision_test)
    set(_scenes "${CMAKE_CURRENT_SOURCE_DIR}/scenes")
    add_test(NAME latency_test COMMAND latency_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic --check)
    add_test(NAME interactive_test COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/RedPlastic)
    add_test(NAME interactive_lights_test COMMAND interactive_test "${_scenes}/m3_lights.usda")
    add_test(NAME interactive_instancer_test
             COMMAND interactive_test "${_scenes}/m1_features.usda" --prim /World/Pebbles)
    set_tests_properties(exr_test aov_test mesh_sharing_test subdivision_test latency_test interactive_test interactive_lights_test interactive_instancer_test PROPERTIES
        ENVIRONMENT "DYLD_LIBRARY_PATH=${UCR_PXR_ROOT}/lib;PXR_PLUGINPATH_NAME=${UCR_PLUGIN_DIR}")
    # It measures time: nothing may run beside it.
    set_tests_properties(latency_test PROPERTIES RUN_SERIAL TRUE)
endif()
