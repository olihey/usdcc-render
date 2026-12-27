// What the OptiX backend's files share: the CUDA driver API, OptiX's host API, device memory, and
// how a failed call says what went wrong. Everything runs on CUDA's default stream, so work is
// done in the order it is asked for.
#pragma once

#include "device/optix/cuda_api.h"

#include <optix.h>
#include <optix_stubs.h>

// windows.h, which optix_stubs.h brings, defines these as nothing; the kernels' headers have them
// as names.
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ucr::optix {

// Sets *why to "what: the error" and returns false when a call failed.
bool cudaOk(CUresult result, const char* what, std::string* why);
bool optixOk(OptixResult result, const char* what, std::string* why);

// Device memory, freed with it. The CUDA context it was made in must be current then.
class Buffer
{
public:
    Buffer() = default;
    ~Buffer() { release(); }
    Buffer(Buffer&& other) noexcept : _ptr(other._ptr), _bytes(other._bytes)
    {
        other._ptr = 0;
        other._bytes = 0;
    }
    Buffer& operator=(Buffer&& other) noexcept
    {
        if (this != &other)
        {
            release();
            _ptr = other._ptr;
            _bytes = other._bytes;
            other._ptr = 0;
            other._bytes = 0;
        }
        return *this;
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // At least bytes; the memory there is kept when it is enough. What was in it is not.
    bool reserve(size_t bytes, std::string* why);
    // The bytes given, copied in; an empty one frees the memory.
    bool upload(const void* data, size_t bytes, std::string* why);
    template <typename T>
    bool upload(const std::vector<T>& values, std::string* why)
    {
        return upload(values.data(), values.size() * sizeof(T), why);
    }
    void release();

    CUdeviceptr ptr() const { return _ptr; }
    size_t bytes() const { return _bytes; }
    // The address as the kernels' tables hold it, null when there is no memory.
    template <typename T>
    T* as() const
    {
        return reinterpret_cast<T*>(uintptr_t(_ptr));
    }

private:
    CUdeviceptr _ptr = 0;
    size_t _bytes = 0;
};

// Host memory that the GPU copies into by itself, without a detour through the driver's own: almost
// twice as fast. Large arrays, and those the driver has no such memory for, are ordinary memory.
class HostMemory
{
public:
    HostMemory() = default;
    ~HostMemory() { release(); }
    HostMemory(const HostMemory&) = delete;
    HostMemory& operator=(const HostMemory&) = delete;

    // Memory of this size; what was in it is not kept, unless it had the size already. Its context has to
    // be current, here and when it is freed.
    void resize(size_t bytes);
    void release();
    size_t bytes() const { return _bytes; }
    // Null when there is none.
    template <typename T>
    T* as() const
    {
        return static_cast<T*>(_data);
    }

private:
    void* _data = nullptr;
    size_t _bytes = 0;
    bool _pinned = false;
};

template <typename T>
T* devicePointer(CUdeviceptr ptr)
{
    return reinterpret_cast<T*>(uintptr_t(ptr));
}

}  // namespace ucr::optix
