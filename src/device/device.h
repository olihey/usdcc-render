// The interface every backend implements (docs/ARCHITECTURE.md §5). It knows nothing of Hydra.
// M0 only fills the film; scene deltas, materials and progressive rendering come with M1.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ucr {

enum class Backend
{
    Auto,
    Metal,
    Cpu,
};

const char* backendName(Backend backend);

// Parses "auto", "metal" or "cpu"; anything else is Auto.
Backend parseBackend(const std::string& name);

struct FrameRequest
{
    int width = 0;
    int height = 0;
    float clearColor[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

// A view of the finished film, valid until the next render() or until the device is destroyed.
// Rows are bottom-up. On Metal the pointers are the GPU's own buffers (unified memory), so
// reading them copies nothing.
struct FilmView
{
    int width = 0;
    int height = 0;
    const float* color = nullptr;  // RGBA, scene-linear, premultiplied
    const float* depth = nullptr;  // clip-space, 1 is the far plane
    const int32_t* primId = nullptr;
};

class Device
{
public:
    virtual ~Device() = default;

    virtual Backend backend() const = 0;
    virtual std::string description() const = 0;

    // Renders one frame and waits for it.
    virtual bool render(const FrameRequest& request) = 0;
    virtual FilmView film() const = 0;
};

struct DeviceOptions
{
    Backend backend = Backend::Auto;
    // Where compiled kernels are (ucr_kernels.metallib): the plugin's resources folder.
    std::string kernelDirectory;
};

// Creates the preferred backend. Auto means Metal where it is available, else the CPU. If the
// preferred backend cannot start, the CPU backend is returned and log says why.
std::unique_ptr<Device> createDevice(const DeviceOptions& options, std::string* log = nullptr);

}  // namespace ucr
