#include "device/optix/optix_common.h"

#include <new>

namespace ucr::optix {

bool cudaOk(CUresult result, const char* what, std::string* why)
{
    if (result == CUDA_SUCCESS)
        return true;
    const char* name = nullptr;
    const char* text = nullptr;
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &text);
    *why = std::string(what) + ": " + (name ? name : "CUDA error") + (text ? std::string(" (") + text + ")" : "");
    return false;
}

bool optixOk(OptixResult result, const char* what, std::string* why)
{
    if (result == OPTIX_SUCCESS)
        return true;
    *why = std::string(what) + ": " + optixGetErrorName(result) + " (" + optixGetErrorString(result) + ")";
    return false;
}

bool Buffer::reserve(size_t bytes, std::string* why)
{
    if (bytes <= _bytes && _ptr)
        return true;
    // What used the memory before may still be running.
    if (_ptr)
        cuCtxSynchronize();
    release();
    if (bytes == 0)
        return true;
    if (!cudaOk(cuMemAlloc(&_ptr, bytes), "cuMemAlloc", why))
    {
        _ptr = 0;
        return false;
    }
    _bytes = bytes;
    return true;
}

bool Buffer::upload(const void* data, size_t bytes, std::string* why)
{
    if (bytes == 0)
    {
        release();
        return true;
    }
    return reserve(bytes, why) && cudaOk(cuMemcpyHtoD(_ptr, data, bytes), "cuMemcpyHtoD", why);
}

void Buffer::release()
{
    if (_ptr)
        cuMemFree(_ptr);
    _ptr = 0;
    _bytes = 0;
}

void HostMemory::resize(size_t bytes)
{
    // Pinned memory is taken from everything else on the machine.
    constexpr size_t kMostPinned = size_t(256) << 20;
    if (bytes == _bytes)
        return;
    release();
    if (bytes == 0)
        return;
    _pinned = bytes <= kMostPinned && cuMemAllocHost(&_data, bytes) == CUDA_SUCCESS;
    if (!_pinned)
        _data = ::operator new(bytes);
    _bytes = bytes;
}

void HostMemory::release()
{
    if (_data && _pinned)
        cuMemFreeHost(_data);
    else if (_data)
        ::operator delete(_data);
    _data = nullptr;
    _bytes = 0;
    _pinned = false;
}

}  // namespace ucr::optix
