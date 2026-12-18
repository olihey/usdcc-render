#include "device/device.h"

#include "device/cpu/cpu_device.h"
#if UCR_HAS_METAL
#include "device/metal/metal_device.h"
#endif

namespace ucr {

const char* backendName(Backend backend)
{
    switch (backend)
    {
    case Backend::Metal:
        return "metal";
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
    if (name == "cpu")
        return Backend::Cpu;
    return Backend::Auto;
}

std::unique_ptr<Device> createDevice(const DeviceOptions& options, std::string* log)
{
    const Backend preferred = options.backend;
#if UCR_HAS_METAL
    if (preferred == Backend::Auto || preferred == Backend::Metal)
    {
        std::string reason;
        if (auto device = createMetalDevice(options, &reason))
            return device;
        if (log)
            *log = "Metal backend unavailable, using the CPU: " + reason;
    }
#else
    if (preferred == Backend::Metal && log)
        *log = "this build has no Metal backend, using the CPU";
#endif
    return std::make_unique<CpuDevice>();
}

}  // namespace ucr
