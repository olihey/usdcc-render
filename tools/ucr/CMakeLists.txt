# ucr, the command line renderer: final frames to OpenEXR files.
add_executable(ucr main.cpp)
target_link_libraries(ucr PRIVATE ucr_device ucr_exr usdImagingGL usdRender usdUtils usdGeom usd)
add_dependencies(ucr hdUcr)
set_target_properties(ucr PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${UCR_PXR_ROOT}/lib"
    INSTALL_RPATH "${UCR_PXR_ROOT}/lib")
install(TARGETS ucr RUNTIME DESTINATION bin)
