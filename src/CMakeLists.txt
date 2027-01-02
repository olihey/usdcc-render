# Kernel headers: single-source device code, compiled as MSL by the Metal backend and as C++ by
# the CPU backend (docs/ARCHITECTURE.md §5).
add_library(ucr_kernel INTERFACE)
target_include_directories(ucr_kernel INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

# Backends, behind one interface. No Hydra headers here.
add_library(ucr_device STATIC
    core/scene.cpp
    core/mip_chain.cpp
    core/aov.cpp
    core/lpe.cpp
    core/light_tree.cpp
    core/dome_map.cpp
    core/ies.cpp
    core/blue_noise.cpp
    device/device.cpp
    device/scene_tables.cpp
    device/cpu/cpu_device.cpp
    device/cpu/embree_scene.cpp
)
target_include_directories(ucr_device PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ucr_device PUBLIC ucr_kernel TBB::tbb)
set_target_properties(ucr_device PROPERTIES POSITION_INDEPENDENT_CODE ON)
# The CPU backend traces with the Embree that OpenUSD was built with.
find_path(UCR_EMBREE_INCLUDE embree4/rtcore.h PATHS "${UCR_PXR_ROOT}/include" NO_DEFAULT_PATH)
find_library(UCR_EMBREE_LIBRARY embree4 PATHS "${UCR_PXR_ROOT}/lib" NO_DEFAULT_PATH)
if(UCR_EMBREE_INCLUDE AND UCR_EMBREE_LIBRARY)
    message(STATUS "usdcc-render: Embree from ${UCR_EMBREE_LIBRARY}")
    set_source_files_properties(device/cpu/cpu_device.cpp device/cpu/embree_scene.cpp PROPERTIES
        COMPILE_DEFINITIONS UCR_HAS_EMBREE=1)
    target_include_directories(ucr_device SYSTEM PRIVATE "${UCR_EMBREE_INCLUDE}")
    target_link_libraries(ucr_device PUBLIC "${UCR_EMBREE_LIBRARY}")
else()
    message(STATUS "usdcc-render: no Embree beside OpenUSD: the CPU backend shows domes only")
endif()

# The kernels as C++, where a CPU render spends most of its time: MSVC inlines too little of them by
# itself (its warning D9025 is that /Ob3 replaces the build type's /Ob2 or /Ob1). AVX2 leaves the images
# the same to the bit, as no multiply and add are fused. A CPU without it cannot use the plugin at all,
# not only this backend: the linker may give other files this one's copy of an inline function.
set(_target_cpu "${CMAKE_SYSTEM_PROCESSOR}")
if(MSVC)
    set(_target_cpu "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")  # the other is the machine it is built on
endif()
set(_x64 OFF)
if(NOT APPLE AND _target_cpu MATCHES "^(x64|AMD64|amd64|x86_64)$")
    set(_x64 ON)
endif()
option(UCR_CPU_AVX2 "Compile the CPU backend for AVX2: the plugin then needs a CPU that has it" ${_x64})
if(UCR_CPU_AVX2 AND NOT _x64)
    message(FATAL_ERROR "UCR_CPU_AVX2 is for Windows and Linux on x64 alone")
endif()
set(_cpu_options "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    list(APPEND _cpu_options $<$<NOT:$<CONFIG:Debug>>:/Ob3>)
endif()
if(UCR_CPU_AVX2)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        list(APPEND _cpu_options /arch:AVX2)
    else()
        list(APPEND _cpu_options -mavx2 -mf16c)  # every CPU with the one has the other
    endif()
endif()
set(UCR_CPU_OPTIONS "${_cpu_options}" PARENT_SCOPE)  # for the tests of what only this file has
set_source_files_properties(device/cpu/cpu_device.cpp PROPERTIES COMPILE_OPTIONS "${_cpu_options}")

# clang makes 1.1 to 1.4 times as fast a CPU backend of that one file as MSVC does, with the same images to
# the bit. So where there is a clang-cl beside MSVC, it compiles the file: the one Visual Studio installs
# ("C++ Clang tools for Windows"), LLVM's own, or UCR_CLANG_CL. The rest is MSVC's as before.
include("${PROJECT_SOURCE_DIR}/cmake/UcrClangCl.cmake")
if(UCR_CPU_CLANG_CL)
    ucr_compile_with_clang_cl(ucr_device device/cpu/cpu_device.cpp)
endif()

if(UCR_ENABLE_METAL)
    option(UCR_BUILD_PIPELINE_ARCHIVE
           "Precompile generic Metal pipelines for this machine's GPU" ON)
    set(_kernel_entry "${CMAKE_CURRENT_SOURCE_DIR}/device/metal/kernels.metal")
    target_sources(ucr_device PRIVATE device/metal/metal_device.mm device/metal/pipelines.mm
        device/metal/interactive.mm)
    target_compile_definitions(ucr_device PUBLIC UCR_HAS_METAL=1)
    target_compile_options(ucr_device PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(ucr_device PUBLIC "-framework Metal" "-framework MetalFX" "-framework Foundation")

    # The kernels as one source string, with every quoted include inlined: what SOURCE compiles at run
    # time. Under OFFLINE only embedded_kernels_test builds it, so that it is known to compile there too.
    set(_kernel_header "${CMAKE_CURRENT_BINARY_DIR}/generated/ucr_metal_kernel_source.h")
    add_custom_command(
        OUTPUT "${_kernel_header}"
        COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/cmake/embed_kernel.py"
                "${_kernel_entry}" "${_kernel_header}" ucrMetalKernelSource
                "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS "${_kernel_entry}" "${PROJECT_SOURCE_DIR}/cmake/embed_kernel.py"
        DEPFILE "${_kernel_header}.d"
        COMMENT "Embedding Metal kernel source"
        VERBATIM
    )
    add_custom_target(ucr_metal_kernel_source DEPENDS "${_kernel_header}")
    set(UCR_METAL_KERNEL_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated" PARENT_SCOPE)

    if(UCR_METAL_KERNELS STREQUAL "OFFLINE")
        # Kernels compiled at build time into a metallib beside plugInfo.json, so shader errors
        # stop the build and nothing is compiled on the first render.
        set(_kernel_air "${CMAKE_CURRENT_BINARY_DIR}/kernels/ucr_kernels.air")
        set(UCR_METALLIB "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_kernels.metallib")
        set(UCR_METALLIB "${UCR_METALLIB}" PARENT_SCOPE)
        set(_metal_flags -std=metal4.0 -Wall -Werror -ffast-math)
        if(CMAKE_BUILD_TYPE MATCHES "Debug|RelWithDebInfo")
            # Shader source and line tables for Xcode's GPU debugger and profiler.
            list(APPEND _metal_flags -frecord-sources -gline-tables-only)
        endif()
        add_custom_command(
            OUTPUT "${_kernel_air}"
            COMMAND "${UCR_METAL}" ${_metal_flags} -I "${CMAKE_CURRENT_SOURCE_DIR}"
                    -MD -MF "${_kernel_air}.d" -c "${_kernel_entry}" -o "${_kernel_air}"
            DEPENDS "${_kernel_entry}"
            DEPFILE "${_kernel_air}.d"
            COMMENT "Compiling Metal kernels"
            VERBATIM
        )
        add_custom_command(
            OUTPUT "${UCR_METALLIB}"
            COMMAND "${UCR_METALLIB_TOOL}" "${_kernel_air}" -o "${UCR_METALLIB}"
            DEPENDS "${_kernel_air}"
            COMMENT "Linking ucr_kernels.metallib"
            VERBATIM
        )
        # The generic pipelines compiled for this machine's GPU, for a first image without compiles.
        set(_metallib_deps "${UCR_METALLIB}")
        if(UCR_BUILD_PIPELINE_ARCHIVE)
            add_executable(ucr_archive_tool device/metal/archive_tool.mm device/metal/pipelines.mm)
            target_compile_options(ucr_archive_tool PRIVATE -fobjc-arc)
            target_link_libraries(ucr_archive_tool PRIVATE ucr_kernel "-framework Metal" "-framework Foundation")
            set(UCR_PIPELINE_ARCHIVE "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_pipelines.mtl4archive")
            add_custom_command(
                OUTPUT "${UCR_PIPELINE_ARCHIVE}"
                COMMAND ucr_archive_tool "${UCR_METALLIB}" "${UCR_PIPELINE_ARCHIVE}"
                DEPENDS ucr_archive_tool "${UCR_METALLIB}"
                COMMENT "Compiling the generic pipelines"
                VERBATIM
            )
            list(APPEND _metallib_deps "${UCR_PIPELINE_ARCHIVE}")
        endif()
        add_custom_target(ucr_metallib ALL DEPENDS ${_metallib_deps})
        add_dependencies(ucr_device ucr_metallib)
        target_compile_definitions(ucr_device PRIVATE UCR_METAL_KERNELS_OFFLINE=1)
    else()
        # Without the Metal toolchain, kernels are compiled at run time from that source string.
        add_dependencies(ucr_device ucr_metal_kernel_source)
        target_sources(ucr_device PRIVATE "${_kernel_header}")
        target_include_directories(ucr_device PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
        target_compile_definitions(ucr_device PRIVATE UCR_METAL_KERNELS_SOURCE=1)
    endif()
endif()

if(UCR_ENABLE_OPTIX)
    # The kernels as PTX beside plugInfo.json, where the Metal backend has its metallib; the device
    # loads them from there. Twice: the film's programs, and those of interactive frames, which
    # compile in the background when they are first wanted (device/optix/kernels.cu).
    set(UCR_OPTIX_KERNELS "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_kernels.ptx"
        "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_interactive.ptx"
        "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_kernels.optixir")
    set(UCR_OPTIX_KERNELS "${UCR_OPTIX_KERNELS}" PARENT_SCOPE)
    # The film's read which features a pipeline is for, so that one can be made for a scene's alone.
    ucr_cuda_compile("${CMAKE_CURRENT_SOURCE_DIR}/device/optix/kernels.cu"
                     "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_kernels.ptx" DEFINES UCR_OPTIX_BOUND_FEATURES)
    ucr_cuda_compile("${CMAKE_CURRENT_SOURCE_DIR}/device/optix/kernels.cu"
                     "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_interactive.ptx" DEFINES UCR_OPTIX_INTERACTIVE_PROGRAMS)
    # The film's a third time, as OptiX-IR: what a scene's features are bound in where no kernels
    # are compiled for them, as from a package. Every function inline, without which no pipeline of
    # OptiX-IR links (cmake/UcrCuda.cmake).
    ucr_cuda_compile("${CMAKE_CURRENT_SOURCE_DIR}/device/optix/kernels.cu"
                     "${UCR_PLUGIN_DIR}/hdUcr/resources/ucr_kernels.optixir" OPTIX_IR
                     DEFINES UCR_OPTIX_BOUND_FEATURES UCR_CUDA_FORCE_INLINE)

    # The kernels' sources beside them, with NVRTC's options: where a machine has the headers of
    # OptiX, the device compiles the film's kernels for each scene's features
    # (device/optix/kernel_compiler.h). nvrtc_local.txt says where this machine has them and NVRTC;
    # it is not installed, and neither are the headers, which OptiX's licence keeps out of a package.
    set(UCR_OPTIX_SOURCES "${UCR_PLUGIN_DIR}/hdUcr/resources/kernels")
    set(UCR_OPTIX_SOURCES "${UCR_OPTIX_SOURCES}" PARENT_SCOPE)
    file(GLOB_RECURSE _kernel_sources CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/kernel/*" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openpbr/*"
         "${CMAKE_CURRENT_SOURCE_DIR}/third_party/oqmc/*")
    list(APPEND _kernel_sources "${CMAKE_CURRENT_SOURCE_DIR}/device/optix/kernels.cu"
         "${CMAKE_CURRENT_SOURCE_DIR}/device/optix/launch.h"
         "${CMAKE_CURRENT_SOURCE_DIR}/device/optix/texture_objects.h")
    set(_kernel_stamp "${CMAKE_CURRENT_BINARY_DIR}/ucr_kernel_sources.stamp")
    add_custom_command(
        OUTPUT "${_kernel_stamp}"
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${UCR_OPTIX_SOURCES}/kernel" "${UCR_OPTIX_SOURCES}/third_party"
                "${UCR_OPTIX_SOURCES}/device"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/kernel" "${UCR_OPTIX_SOURCES}/kernel"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openpbr"
                "${UCR_OPTIX_SOURCES}/third_party/openpbr"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/third_party/oqmc"
                "${UCR_OPTIX_SOURCES}/third_party/oqmc"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${UCR_OPTIX_SOURCES}/device/optix"
        COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_CURRENT_SOURCE_DIR}/device/optix/kernels.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/device/optix/launch.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/device/optix/texture_objects.h" "${UCR_OPTIX_SOURCES}/device/optix"
        COMMAND ${CMAKE_COMMAND} -E touch "${_kernel_stamp}"
        DEPENDS ${_kernel_sources}
        COMMENT "Copying the kernels' sources"
        VERBATIM)
    ucr_cuda_options(_nvrtc_options)
    string(REPLACE ";" "\n" _nvrtc_options "${_nvrtc_options}")
    file(WRITE "${UCR_OPTIX_SOURCES}/nvrtc_options.txt" "${_nvrtc_options}\n")
    file(WRITE "${UCR_OPTIX_SOURCES}/nvrtc_local.txt" "optix=${UCR_OPTIX_INCLUDE}\nnvrtc=${UCR_NVRTC_LIBRARY}\n")

    add_custom_target(ucr_optix_kernels ALL DEPENDS ${UCR_OPTIX_KERNELS} "${_kernel_stamp}")
    add_dependencies(ucr_device ucr_optix_kernels)

    target_sources(ucr_device PRIVATE device/optix/cuda_api.cpp device/optix/optix_device.cpp
        device/optix/optix_accel.cpp device/optix/kernel_compiler.cpp device/optix/material_programs.cpp
        device/optix/texture_array.cpp
        device/optix/optix_pipeline.cpp device/optix/optix_common.cpp device/optix/optix_interactive.cpp)
    target_compile_definitions(ucr_device PUBLIC UCR_HAS_OPTIX=1)
    target_include_directories(ucr_device SYSTEM PRIVATE "${UCR_OPTIX_INCLUDE}" ${CUDAToolkit_INCLUDE_DIRS})
    # The CUDA driver is not linked: device/optix/cuda_api.h loads it where there is one, so the
    # plugin still loads where there is none. OptiX itself is loaded by optixInit.
    target_link_libraries(ucr_device PUBLIC ${CMAKE_DL_LIBS})
    if(WIN32)
        target_link_libraries(ucr_device PUBLIC cfgmgr32)
    endif()
endif()

# The material compiler: shading networks on MaterialX nodedefs to OpenPBR inputs and bytecode
# (docs/ARCHITECTURE.md §8). No Hydra headers here.
add_library(ucr_material STATIC material/compiler.cpp material/expand.cpp material/deep_stack.cpp)
target_include_directories(ucr_material PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ucr_material PUBLIC ucr_kernel MaterialXCore MaterialXFormat)
set_target_properties(ucr_material PROPERTIES POSITION_INDEPENDENT_CODE ON)

# What images need after the film: denoising, Cryptomatte's manifests. No Hydra headers here.
add_library(ucr_output STATIC output/denoiser.cpp output/viewport_denoiser.cpp output/cryptomatte.cpp)
target_link_libraries(ucr_output PUBLIC ucr_device ${CMAKE_DL_LIBS})
set_target_properties(ucr_output PROPERTIES POSITION_INDEPENDENT_CODE ON)
set(UCR_OIDN_LIBRARY "" CACHE FILEPATH
    "Open Image Denoise 2.x library for final frames, loaded when one asks for it (optional)")
if(UCR_OIDN_LIBRARY)
    target_compile_definitions(ucr_output PRIVATE "UCR_OIDN_LIBRARY_PATH=\"${UCR_OIDN_LIBRARY}\"")
endif()

# And the file writer, for the command line renderer and the tests.
if(UCR_BUILD_CLI OR BUILD_TESTING)
    add_library(ucr_exr STATIC output/exr_writer.cpp)
    target_link_libraries(ucr_exr PUBLIC ucr_kernel OpenEXR::OpenEXR)
endif()

# The Hydra render delegate, a USD plugin.
add_library(hdUcr SHARED
    hydra/rendererPlugin.cpp
    hydra/renderDelegate.cpp
    hydra/backPlate.cpp
    hydra/renderPass.cpp
    hydra/renderBuffer.cpp
    hydra/renderSettings.cpp
    hydra/convertedGeometrySceneIndexPlugin.cpp
    hydra/curves.cpp
    hydra/displacement.cpp
    hydra/faceParts.cpp
    hydra/extComputationSceneIndexPlugin.cpp
    hydra/sceneObserver.cpp
    hydra/subdivision.cpp
    hydra/textureLoader.cpp
    hydra/velocityMotionSceneIndexPlugin.cpp
    hydra/volume.cpp
    hydra/implicitSurfaceSceneIndexPlugin.cpp
    hydra/lightLinkingSceneIndexPlugin.cpp
    hydra/renderPassSceneIndexPlugin.cpp
)
target_link_libraries(hdUcr PRIVATE ucr_device ucr_output ucr_material hd hdsi hdMtlx hio hf tf gf vt sdf
    plug pxOsd work cameraUtil usdLux usdImaging ar ${UCR_OSD_TARGET})
# Installed in an OpenUSD install's plugin/usd, OpenUSD's libraries are in the install's lib. (On
# macOS usdcc's pack writes the relative path itself.)
set(_ucr_install_rpath "${UCR_PXR_ROOT}/lib")
if(UNIX AND NOT APPLE)
    set(_ucr_install_rpath "$ORIGIN/../../lib")
endif()
# A DLL is a runtime artifact on Windows; its import library is of no use beside the plugin.
set_target_properties(hdUcr PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${UCR_PLUGIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${UCR_PLUGIN_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    INSTALL_RPATH "${_ucr_install_rpath}"
    BUILD_RPATH "${UCR_PXR_ROOT}/lib"
)
# OpenVDB files, where OpenUSD was built with it.
find_path(UCR_OPENVDB_INCLUDE openvdb/openvdb.h PATHS "${UCR_PXR_ROOT}/include" NO_DEFAULT_PATH)
find_library(UCR_OPENVDB_LIBRARY openvdb PATHS "${UCR_PXR_ROOT}/lib" NO_DEFAULT_PATH)
if(UCR_OPENVDB_INCLUDE AND UCR_OPENVDB_LIBRARY)
    message(STATUS "usdcc-render: OpenVDB from ${UCR_OPENVDB_LIBRARY}")
    set(_vdb_defines UCR_HAS_OPENVDB=1)
    if(WIN32)
        list(APPEND _vdb_defines OPENVDB_DLL)
    endif()
    set_source_files_properties(hydra/volume.cpp PROPERTIES COMPILE_DEFINITIONS "${_vdb_defines}")
    # Its headers include Imath's by their bare names, and before OpenVDB 12 Boost's, which an
    # install made on Windows keeps in a folder named after its version.
    set(_vdb_includes "${UCR_OPENVDB_INCLUDE}" "${UCR_OPENVDB_INCLUDE}/Imath")
    file(GLOB _vdb_boost "${UCR_OPENVDB_INCLUDE}/boost-*")
    if(_vdb_boost AND NOT EXISTS "${UCR_OPENVDB_INCLUDE}/boost")
        list(GET _vdb_boost 0 _vdb_boost)
        list(APPEND _vdb_includes "${_vdb_boost}")
    endif()
    set(UCR_OPENVDB_INCLUDES "${_vdb_includes}" CACHE INTERNAL "Include folders for OpenVDB" FORCE)
    target_include_directories(hdUcr SYSTEM PRIVATE ${UCR_OPENVDB_INCLUDES})
    target_link_libraries(hdUcr PRIVATE "${UCR_OPENVDB_LIBRARY}" TBB::tbb)
else()
    message(STATUS "usdcc-render: no OpenVDB beside OpenUSD: volumes are left out")
endif()
# USD's plugin registration (TF_REGISTRY_FUNCTION) needs the module name.
target_compile_definitions(hdUcr PRIVATE MFB_PACKAGE_NAME=hdUcr MFB_ALT_PACKAGE_NAME=hdUcr
    MFB_PACKAGE_MODULE=HdUcr $<$<BOOL:${UCR_CPU_AVX2}>:UCR_CPU_AVX2=1>)

# Relative to the plugin root, which is the resources folder's parent.
set(PLUG_INFO_LIBRARY_PATH "../hdUcr${CMAKE_SHARED_LIBRARY_SUFFIX}")
configure_file(hydra/plugInfo.json.in "${UCR_PLUGIN_DIR}/hdUcr/resources/plugInfo.json" @ONLY)
# The settings in groups, for usdcc: its pack of this plugin names every file of this name.
configure_file(hydra/rendererHints.json "${UCR_PLUGIN_DIR}/hdUcr/resources/rendererHints.json" COPYONLY)
# USD reads <dir>/plugInfo.json for every folder on PXR_PLUGINPATH_NAME; this one only points
# at the plugin's own. It is not installed: an OpenUSD install's plugin/usd has its own.
file(WRITE "${UCR_PLUGIN_DIR}/plugInfo.json" "{ \"Includes\": [ \"*/resources/\" ] }\n")

install(TARGETS hdUcr LIBRARY DESTINATION plugin/usd RUNTIME DESTINATION plugin/usd)
install(FILES "${UCR_PLUGIN_DIR}/hdUcr/resources/plugInfo.json"
              "${UCR_PLUGIN_DIR}/hdUcr/resources/rendererHints.json"
        DESTINATION plugin/usd/hdUcr/resources)
if(UCR_OPTIX_KERNELS)
    install(FILES ${UCR_OPTIX_KERNELS} DESTINATION plugin/usd/hdUcr/resources)
    install(DIRECTORY "${UCR_OPTIX_SOURCES}/" DESTINATION plugin/usd/hdUcr/resources/kernels
            PATTERN nvrtc_local.txt EXCLUDE)
    # NVRTC and its builtins beside them, so that a machine needs OptiX's headers alone to compile
    # the kernels for a scene. The CUDA toolkit's licence lets an application bring both (EULA.txt,
    # the libraries listed for distribution); the licence goes with them.
    if(UCR_INSTALL_NVRTC)
        get_filename_component(_nvrtc_folder "${UCR_NVRTC_LIBRARY}" DIRECTORY)
        file(GLOB _nvrtc_builtins "${_nvrtc_folder}/nvrtc-builtins64_*.dll" "${_nvrtc_folder}/libnvrtc-builtins.so.*")
        list(FILTER _nvrtc_builtins EXCLUDE REGEX "\\.alt\\.dll$")
        # The files, not the links a toolkit on Linux has to them.
        set(_nvrtc_files "")
        foreach(_file "${UCR_NVRTC_LIBRARY}" ${_nvrtc_builtins})
            get_filename_component(_file "${_file}" REALPATH)
            list(APPEND _nvrtc_files "${_file}")
        endforeach()
        list(REMOVE_DUPLICATES _nvrtc_files)
        find_file(UCR_CUDA_EULA EULA.txt HINTS "${_nvrtc_folder}/.." "${_nvrtc_folder}/../.." NO_DEFAULT_PATH)
        if(UCR_CUDA_EULA)
            list(APPEND _nvrtc_files "${UCR_CUDA_EULA}")
        else()
            message(WARNING "usdcc-render: the CUDA toolkit's EULA.txt was not found; NVRTC is installed without it")
        endif()
        install(FILES ${_nvrtc_files} DESTINATION plugin/usd/hdUcr/resources/nvrtc)
    endif()
endif()
if(UCR_METALLIB)
    install(FILES "${UCR_METALLIB}" DESTINATION plugin/usd/hdUcr/resources)
    if(UCR_PIPELINE_ARCHIVE)
        install(FILES "${UCR_PIPELINE_ARCHIVE}" DESTINATION plugin/usd/hdUcr/resources)
    endif()
endif()
