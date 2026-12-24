# ucr, the command line renderer: final frames to OpenEXR files.
add_executable(ucr main.cpp)
target_link_libraries(ucr PRIVATE ucr_device ucr_exr usdImagingGL usdRender usdHydra usdUtils usdGeom usd)
add_dependencies(ucr hdUcr)
# On Linux relative to bin, so that the install can move.
set(_ucr_install_rpath "${UCR_PXR_ROOT}/lib")
if(UNIX AND NOT APPLE)
    set(_ucr_install_rpath "$ORIGIN/../lib")
endif()
set_target_properties(ucr PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${UCR_PXR_ROOT}/lib"
    INSTALL_RPATH "${_ucr_install_rpath}")
install(TARGETS ucr RUNTIME DESTINATION bin)
