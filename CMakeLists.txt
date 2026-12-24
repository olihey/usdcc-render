cmake_minimum_required(VERSION 3.24)

project(usdcc_render VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 17)
endif()

if(MSVC)
    # Sources are UTF-8; sceneObserver.cpp and the material compiler need /bigobj. windows.h's
    # min, max, near and far would rename our own names.
    add_compile_options(/utf-8 /bigobj /permissive- /Zc:__cplusplus)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
endif()

# The CPU backend is the reference the others are held to, on every platform the same: a multiply
# and an add stay two roundings, as MSVC keeps them and the OptiX kernels are built (UCR_CUDA_FMAD).
# clang fuses them by default, gcc even across statements.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options($<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-ffp-contract=off>)
endif()

# Linux shares every library's symbols among a process's libraries unless they are hidden, and
# another plugin's of the same name would stand in for ours. Windows exports nothing unasked.
if(UNIX AND NOT APPLE)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
    # OpenUSD's headers include <ext/hash_set>, which warns without what OpenUSD's own build defines.
    add_compile_definitions(_GLIBCXX_PERMIT_BACKWARD_HASH)
endif()

# The OpenUSD install to build against: the folder that holds pxrConfig.cmake.
if(DEFINED ENV{HOME})
    set(_ucr_home "$ENV{HOME}")
else()
    file(TO_CMAKE_PATH "$ENV{USERPROFILE}" _ucr_home)
endif()
set(UCR_PXR_ROOT "${_ucr_home}/deps/usd-onetbb" CACHE PATH "OpenUSD install to build against")
file(TO_CMAKE_PATH "${UCR_PXR_ROOT}" UCR_PXR_ROOT)
# USD's own dependencies (oneTBB, MaterialX, OpenColorIO, ...) are installed beside it.
list(PREPEND CMAKE_PREFIX_PATH "${UCR_PXR_ROOT}")
# OpenUSD's imaging targets (garch, used by the UsdImagingGL test) link OpenGL::GL.
find_package(OpenGL)
find_package(pxr CONFIG REQUIRED PATHS "${UCR_PXR_ROOT}" NO_DEFAULT_PATH)
message(STATUS "usdcc-render: OpenUSD ${PXR_VERSION} from ${UCR_PXR_ROOT}")

# Subdivision surfaces. Windows installs have the static library only.
find_package(OpenSubdiv CONFIG REQUIRED)
if(TARGET OpenSubdiv::osdCPU)
    set(UCR_OSD_TARGET OpenSubdiv::osdCPU)
else()
    set(UCR_OSD_TARGET OpenSubdiv::osdCPU_static)
endif()

option(UCR_BUILD_CLI "Build the ucr command line renderer" ON)
option(UCR_BUILD_BENCH "Build ucr_bench, the renderer of tools/bench/bench.py" ON)
include(CTest)

# The final frames' files (used by the ucr CLI and tests).
if(UCR_BUILD_CLI OR BUILD_TESTING)
    find_package(OpenEXR CONFIG REQUIRED)
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

option(UCR_ENABLE_METAL "Build the Metal backend" ${APPLE})

if(UCR_ENABLE_METAL)
    # OFFLINE compiles kernels into a metallib at build time and needs the Metal toolchain
    # (xcodebuild -downloadComponent MetalToolchain); SOURCE compiles them at run time.
    # Not from xcrun's cache: macOS mounts the toolchain when it is needed, and an answer kept
    # from before that names a stand-in that only fails.
    execute_process(COMMAND xcrun --no-cache -sdk macosx -f metal OUTPUT_VARIABLE UCR_METAL
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(COMMAND xcrun --no-cache -sdk macosx -f metallib OUTPUT_VARIABLE UCR_METALLIB_TOOL
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(_metal_works FALSE)
    if(UCR_METAL)
        execute_process(COMMAND "${UCR_METAL}" --version RESULT_VARIABLE _metal_result
                        OUTPUT_QUIET ERROR_QUIET)
        if(_metal_result EQUAL 0)
            set(_metal_works TRUE)
        endif()
    endif()
    if(_metal_works)
        set(_kernels_default OFFLINE)
    else()
        set(_kernels_default SOURCE)
    endif()
    set(UCR_METAL_KERNELS ${_kernels_default}
        CACHE STRING "How Metal kernels are compiled: OFFLINE or SOURCE")
    set_property(CACHE UCR_METAL_KERNELS PROPERTY STRINGS OFFLINE SOURCE)
    if(UCR_METAL_KERNELS STREQUAL "OFFLINE" AND NOT _metal_works)
        message(FATAL_ERROR "UCR_METAL_KERNELS=OFFLINE needs the Metal toolchain: "
                            "xcodebuild -downloadComponent MetalToolchain")
    endif()
    message(STATUS "usdcc-render: Metal kernels compiled ${UCR_METAL_KERNELS}")
endif()

# The OptiX backend: its kernels are the same sources as CUDA.
include(cmake/UcrCuda.cmake)

# Plugins are laid out as USD expects, in the build tree and in the install tree alike:
#   <plugin dir>/hdUcr.dylib (.dll, .so)
#   <plugin dir>/hdUcr/resources/plugInfo.json
# so PXR_PLUGINPATH_NAME=<plugin dir> finds the delegate without installing.
set(UCR_PLUGIN_DIR "${CMAKE_BINARY_DIR}/plugin/usd")

add_subdirectory(src)
if(UCR_BUILD_CLI)
    add_subdirectory(tools/ucr)
endif()
if(UCR_BUILD_BENCH)
    add_subdirectory(tools/bench)
endif()
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
