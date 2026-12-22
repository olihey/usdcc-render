# The kernels as CUDA, for the OptiX backend.
#
# NVRTC compiles them, not nvcc: only NVRTC has --device-as-default-execution-space, without which
# every function of the kernels and of the vendored sources they include would need __device__
# (src/kernel/compat/cuda.h). cmake/nvrtc_compile.py loads the toolkit's NVRTC library.
#
# On by default on x64 only: elsewhere the CPU backend is what is supported. Windows on Arm can have
# the kernels all the same, by the x64 toolkit under emulation: PTX is for the GPU, whatever the
# processor. That takes an x64 Python to load its NVRTC, UCR_NVRTC_PYTHON.
#
# Sets UCR_ENABLE_OPTIX, and with it on:
#   ucr_cuda_compile(<source> <output> [INCLUDES <dir>...])
# compiles a CUDA source to PTX when the source or a header it includes changes. PTX, not OptiX-IR:
# OptiX 9.1 makes modules of NVRTC's OptiX-IR, but no pipeline of them links ("COMPILE ERROR: failed
# to create pipeline", even for a module of empty programs), while the same kernels as PTX do.

set(UCR_NVRTC_PYTHON "" CACHE FILEPATH "The Python that loads NVRTC, where Python3's is for another processor")
# CMake knows a toolkit by its runtime's import library, which it looks for in the folder of the
# processor built for; an x64 toolkit has it for x64 only. Nothing links it.
if(WIN32 AND UCR_NVRTC_PYTHON)
    find_library(CUDA_CUDART cudart HINTS "${CUDAToolkit_ROOT}" ENV CUDAToolkit_ROOT ENV CUDA_PATH
                 PATH_SUFFIXES lib/x64 NO_DEFAULT_PATH)
endif()
find_package(CUDAToolkit QUIET)
set(UCR_OPTIX_ROOT "$ENV{OPTIX_ROOT}" CACHE PATH "The OptiX SDK or headers: the folder that holds include/optix.h")
file(TO_CMAKE_PATH "${UCR_OPTIX_ROOT}" UCR_OPTIX_ROOT)
find_path(UCR_OPTIX_INCLUDE optix.h PATHS "${UCR_OPTIX_ROOT}/include" NO_DEFAULT_PATH)

if(CUDAToolkit_FOUND)
    if(WIN32)
        file(GLOB _nvrtc "${CUDAToolkit_BIN_DIR}/nvrtc64_*.dll" "${CUDAToolkit_BIN_DIR}/x64/nvrtc64_*.dll")
        list(FILTER _nvrtc EXCLUDE REGEX "\\.alt\\.dll$")
        list(SORT _nvrtc)
        if(_nvrtc)
            list(GET _nvrtc -1 _nvrtc)
        endif()
    else()
        find_library(_nvrtc nvrtc PATHS "${CUDAToolkit_LIBRARY_DIR}" NO_DEFAULT_PATH)
    endif()
    set(UCR_NVRTC_LIBRARY "${_nvrtc}" CACHE FILEPATH "The NVRTC library that compiles the CUDA kernels")
endif()

set(_optix_default OFF)
if(CUDAToolkit_FOUND AND UCR_OPTIX_INCLUDE AND UCR_NVRTC_LIBRARY AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(_optix_default ON)
endif()
option(UCR_ENABLE_OPTIX "Build the kernels for the OptiX backend" ${_optix_default})

if(NOT UCR_ENABLE_OPTIX)
    return()
endif()
if(NOT CUDAToolkit_FOUND)
    find_package(CUDAToolkit) # Says what it misses.
    message(FATAL_ERROR "UCR_ENABLE_OPTIX needs the CUDA toolkit: set CUDAToolkit_ROOT to its folder")
endif()
if(NOT UCR_NVRTC_LIBRARY)
    message(FATAL_ERROR "UCR_ENABLE_OPTIX needs NVRTC, which the CUDA toolkit in ${CUDAToolkit_BIN_DIR} has not")
endif()
if(NOT UCR_OPTIX_INCLUDE)
    message(FATAL_ERROR "UCR_ENABLE_OPTIX needs the OptiX headers: set UCR_OPTIX_ROOT to the folder that holds "
                        "include/optix.h")
endif()
message(STATUS "usdcc-render: OptiX headers from ${UCR_OPTIX_INCLUDE}, CUDA ${CUDAToolkit_VERSION}")

# Floating point as the CPU reference has it: no fused multiply-adds, no fast math. Both cost
# speed; what they change in the images is measured before either becomes the default.
option(UCR_CUDA_FMAD "Let CUDA kernels contract multiplies and adds" OFF)
option(UCR_CUDA_FAST_MATH "Compile CUDA kernels with --use_fast_math" OFF)
set(UCR_CUDA_ARCH "sm_75" CACHE STRING "The oldest GPU architecture the CUDA kernels run on")

function(ucr_cuda_compile source output)
    cmake_parse_arguments(_a "" "" "INCLUDES;DEFINES" ${ARGN})
    # NDEBUG, as the CPU backend's release builds have it: no asserts in OpenPBR.
    # PTX for the virtual architecture: the driver compiles it for the GPU it runs on. For a real
    # one NVRTC would assemble it too, and OptiX's functions are not there to link.
    string(REPLACE "sm_" "compute_" _arch "${UCR_CUDA_ARCH}")
    set(_options -std=c++17 "-arch=${_arch}" --device-as-default-execution-space -DNDEBUG)
    foreach(_define ${_a_DEFINES})
        list(APPEND _options "-D${_define}")
    endforeach()
    if(UCR_CUDA_FAST_MATH)
        list(APPEND _options --use_fast_math)
    elseif(UCR_CUDA_FMAD)
        list(APPEND _options --fmad=true)
    else()
        list(APPEND _options --fmad=false)
    endif()
    # The stand-ins for the standard headers first, then the sources, then OptiX and CUDA.
    foreach(_dir "${PROJECT_SOURCE_DIR}/src/kernel/compat/cuda_std" "${PROJECT_SOURCE_DIR}/src" ${_a_INCLUDES}
                 "${UCR_OPTIX_INCLUDE}" ${CUDAToolkit_INCLUDE_DIRS})
        list(APPEND _options "-I${_dir}")
    endforeach()
    get_filename_component(_name "${output}" NAME)
    set(_depfile "${CMAKE_CURRENT_BINARY_DIR}/${_name}.d")
    set(_python Python3::Interpreter)
    if(UCR_NVRTC_PYTHON)
        set(_python "${UCR_NVRTC_PYTHON}")
    endif()
    add_custom_command(
        OUTPUT "${output}"
        COMMAND ${_python} "${PROJECT_SOURCE_DIR}/cmake/nvrtc_compile.py" "${UCR_NVRTC_LIBRARY}"
                "${source}" "${output}" --depfile "${_depfile}" ${_options}
        DEPENDS "${source}" "${PROJECT_SOURCE_DIR}/cmake/nvrtc_compile.py"
        DEPFILE "${_depfile}"
        COMMENT "Compiling ${_name} with NVRTC"
        VERBATIM)
endfunction()
