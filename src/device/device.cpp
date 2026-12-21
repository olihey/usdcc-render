#include "device/device.h"

#include "device/cpu/cpu_device.h"
#if UCR_HAS_METAL
#include "device/metal/metal_device.h"
#endif
#if UCR_HAS_OPTIX
#include "device/optix/optix_device.h"
#endif

namespace ucr {

const char* backendName(Backend backend)
{
    switch (backend)
    {
    case Backend::Metal:
        return "metal";
    case Backend::Optix:
        return "optix";
    case Backend::Cpu:
        return "cpu";
    case Backend::Auto:
        break;
    }
    return "auto";
}

Backend parseBackend(const std::string& name)
{
    if (name == "metal")
        return Backend::Metal;
    if (name == "optix")
        return Backend::Optix;
    if (name == "cpu")
        return Backend::Cpu;
    return Backend::Auto;
}

std::unique_ptr<Device> createDevice(const DeviceOptions& options, std::string* log)
{
    const Backend preferred = options.backend;
    std::string why;
    const auto note = [&](const std::string& line) {
        if (log)
            *log += (log->empty() ? "" : "; ") + line;
    };
#if UCR_HAS_METAL
    if (preferred == Backend::Auto || preferred == Backend::Metal)
    {
        if (auto device = createMetalDevice(options, &why))
            return device;
        note("Metal backend unavailable, using the CPU: " + why);
    }
#else
    if (preferred == Backend::Metal)
        note("this build has no Metal backend, using the CPU");
#endif
#if UCR_HAS_OPTIX
    if (preferred == Backend::Auto || preferred == Backend::Optix)
    {
        if (auto device = createOptixDevice(options, &why))
            return device;
        note("OptiX backend unavailable, using the CPU: " + why);
    }
#else
    if (preferred == Backend::Optix)
        note("this build has no OptiX backend, using the CPU");
#endif
    return createCpuDevice();
}

}  // namespace ucr
