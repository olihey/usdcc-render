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
