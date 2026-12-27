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
#   ucr_cuda_compile(<source> <output> [OPTIX_IR] [EXACT_DIVISION] [INCLUDES <dir>...] [DEFINES <name>...])
# compiles a CUDA source to PTX, or with OPTIX_IR to OptiX-IR, when the source or a header it
# includes changes, with EXACT_DIVISION as UCR_CUDA_EXACT_DIVISION and UCR_CUDA_DENORMALS have it, and
#   ucr_cuda_options(<variable>)
# has NVRTC's options for it but the defines and where headers are: the OptiX device compiles the
# kernels again for a scene with the same (src/device/optix/kernel_compiler.h).
#
# OptiX-IR takes two things PTX does not (OptiX 9.1, driver 621.47; "COMPILE ERROR: failed to create
# pipeline" is all OptiX says of either):
#   - Every function inline (UCR_CUDA_FORCE_INLINE). A function NVRTC leaves as one, where a
#     struct of more than 128 bytes is copied or passed on by value, fails in the driver: small
#     modules do not compile or crash it, the kernels make a module and then link no pipeline.
#   - pipelineLaunchParamsSizeInBytes as the module has the variable: a size given for a variable
#     no program reads links no pipeline either.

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

# Floating point nearly as the CPU reference has it: no fused multiply-adds, no fast math. Division and
# square roots are the exception: NVRTC's approximate ones are off by a last bit or two, and the exact
# ones make a sample take up to 1.7 times as long (docs/PERFORMANCE_PLAN.md, phase 5).
option(UCR_CUDA_EXACT_DIVISION "Exactly rounded division and square roots in CUDA kernels" OFF)
# Numbers below 1.2e-38 are zero, as they are on Metal: keeping them takes 9 to 16% more time
# (docs/PERFORMANCE_PLAN.md, phase 5).
option(UCR_CUDA_DENORMALS "Keep denormal numbers in CUDA kernels" OFF)
option(UCR_CUDA_FMAD "Let CUDA kernels contract multiplies and adds" OFF)
option(UCR_CUDA_FAST_MATH "Compile CUDA kernels with --use_fast_math" OFF)
# About 93 MB. Without it an installed plugin looks for NVRTC in a CUDA toolkit (CUDA_PATH).
option(UCR_INSTALL_NVRTC "Install NVRTC with the kernels, to compile them for a scene with OptiX's headers alone" ON)
set(UCR_CUDA_ARCH "sm_75" CACHE STRING "The oldest GPU architecture the CUDA kernels run on")

function(ucr_cuda_options variable)
    # NDEBUG, as the CPU backend's release builds have it: no asserts in OpenPBR.
    # PTX for the virtual architecture: the driver compiles it for the GPU it runs on. For a real
    # one NVRTC would assemble it too, and OptiX's functions are not there to link.
    string(REPLACE "sm_" "compute_" _arch "${UCR_CUDA_ARCH}")
    set(_options -std=c++17 "-arch=${_arch}" --device-as-default-execution-space -DNDEBUG)
    if(UCR_CUDA_FAST_MATH)
        list(APPEND _options --use_fast_math)
    elseif(UCR_CUDA_FMAD)
        list(APPEND _options --fmad=true)
    else()
        list(APPEND _options --fmad=false)
    endif()
    if(NOT UCR_CUDA_EXACT_DIVISION)
        list(APPEND _options --prec-div=false --prec-sqrt=false)
    endif()
    if(NOT UCR_CUDA_DENORMALS)
        list(APPEND _options --ftz=true)
    endif()
    set(${variable} "${_options}" PARENT_SCOPE)
endfunction()

function(ucr_cuda_compile source output)
    cmake_parse_arguments(_a "OPTIX_IR;EXACT_DIVISION" "" "INCLUDES;DEFINES" ${ARGN})
    if(_a_EXACT_DIVISION)
        set(UCR_CUDA_EXACT_DIVISION ON)  # in this function only
        set(UCR_CUDA_DENORMALS ON)
    endif()
    ucr_cuda_options(_options)
    set(_kind "PTX")
    if(_a_OPTIX_IR)
        list(APPEND _options --optix-ir)
        set(_kind "OptiX-IR")
    endif()
    foreach(_define ${_a_DEFINES})
        list(APPEND _options "-D${_define}")
    endforeach()
    # The stand-ins for the standard headers and for the CUDA toolkit's first, then the sources,
    # then OptiX. Not the toolkit's headers: the kernels are compiled again where there are none.
    foreach(_dir "${PROJECT_SOURCE_DIR}/src/kernel/compat/cuda_std" "${PROJECT_SOURCE_DIR}/src" ${_a_INCLUDES}
                 "${UCR_OPTIX_INCLUDE}")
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
        COMMENT "Compiling ${_name} with NVRTC (${_kind})"
        VERBATIM)
endfunction()
