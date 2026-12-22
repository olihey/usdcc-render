#include "device/optix/cuda_api.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ucr {

#define UCR_CUDA_DEFINE(name) decltype(&::name) name = nullptr;
UCR_CUDA_FUNCTIONS(UCR_CUDA_DEFINE)
#undef UCR_CUDA_DEFINE

namespace {

#ifdef _WIN32
constexpr const char* kDriver = "nvcuda.dll";
#else
constexpr const char* kDriver = "libcuda.so.1";
#endif

std::string load()
{
#ifdef _WIN32
    const HMODULE driver = LoadLibraryA(kDriver);
    const auto find = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(driver, name)); };
#else
    void* const driver = dlopen(kDriver, RTLD_NOW | RTLD_LOCAL);
    const auto find = [&](const char* name) { return dlsym(driver, name); };
#endif
    if (!driver)
        return std::string("there is no NVIDIA driver (") + kDriver + ")";
    // The name as cuda.h has renamed it: a macro's argument is expanded before it is passed on.
#define UCR_CUDA_NAME(name) #name
#define UCR_CUDA_FIND(name)                                                                 \
    name = reinterpret_cast<decltype(name)>(find(UCR_CUDA_NAME(name)));                     \
    if (!name)                                                                              \
        return std::string("the NVIDIA driver is too old: it has no ") + UCR_CUDA_NAME(name);
    UCR_CUDA_FUNCTIONS(UCR_CUDA_FIND)
#undef UCR_CUDA_FIND
#undef UCR_CUDA_NAME
    return {};
}

}  // namespace

bool loadCudaDriver(std::string* why)
{
    static const std::string error = load();
    if (!error.empty() && why)
        *why = error;
    return error.empty();
}

}  // namespace ucr
