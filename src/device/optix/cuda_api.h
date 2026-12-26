// The CUDA driver API, loaded at run time: the driver comes with NVIDIA's display driver, not with
// this plugin, which has to load on machines without one and render on the CPU there.
//
// Each function the backend calls is a pointer in namespace ucr of the name cuda.h gives it, which
// a call inside ucr finds before the function cuda.h declares: calls read as they always do. cuda.h
// renames many to a version (cuMemAlloc is cuMemAlloc_v2), so the pointers are those too. A
// function missing from the list does not link.
#pragma once

#include <cuda.h>

#include <string>

#define UCR_CUDA_FUNCTIONS(X)     \
    X(cuInit)                     \
    X(cuDriverGetVersion)         \
    X(cuGetErrorName)             \
    X(cuGetErrorString)           \
    X(cuDeviceGet)                \
    X(cuDeviceGetAttribute)       \
    X(cuDeviceGetCount)           \
    X(cuDeviceGetName)            \
    X(cuDevicePrimaryCtxRelease)  \
    X(cuDevicePrimaryCtxRetain)   \
    X(cuCtxGetDevice)             \
    X(cuCtxSetCurrent)            \
    X(cuCtxSynchronize)           \
    X(cuMemAlloc)                 \
    X(cuMemFree)                  \
    X(cuMemAllocHost)             \
    X(cuMemFreeHost)              \
    X(cuMemcpy2D)                 \
    X(cuMemcpyDtoD)               \
    X(cuMemcpyDtoH)               \
    X(cuMemcpyHtoD)               \
    X(cuMemsetD8)                 \
    X(cuMemsetD32)                \
    X(cuMipmappedArrayCreate)     \
    X(cuMipmappedArrayDestroy)    \
    X(cuMipmappedArrayGetLevel)   \
    X(cuTexObjectCreate)          \
    X(cuTexObjectDestroy)         \
    X(cuModuleLoadData)           \
    X(cuModuleGetFunction)        \
    X(cuModuleUnload)             \
    X(cuLaunchKernel)

namespace ucr {

#define UCR_CUDA_DECLARE(name) extern decltype(&::name) name;
UCR_CUDA_FUNCTIONS(UCR_CUDA_DECLARE)
#undef UCR_CUDA_DECLARE

// Loads the driver and finds the functions; false, with the reason, where there is none. Nothing
// above may be called before it has returned true. It stays loaded.
bool loadCudaDriver(std::string* why);

}  // namespace ucr
