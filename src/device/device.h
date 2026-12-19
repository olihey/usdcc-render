// The interface every backend implements (docs/ARCHITECTURE.md §5). It knows nothing of Hydra.
#pragma once

#include "core/scene.h"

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
    // Hydra's camera matrices for row vectors, row-major.
    double worldToClip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    double clipToWorld[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    // Film pixel (x, y) maps to NDC as (x, y) * ndcScale + ndcOffset.
    float ndcScale[2] = {1.0f, 1.0f};
    float ndcOffset[2] = {0.0f, 0.0f};
    // Samples already in the film; 0 starts the image again.
    uint32_t sampleIndex = 0;
    uint32_t samplesPerPixel = 1;
    uint32_t maxBounces = 8;
    // Bias against fireflies (kernel/integrator/path_trace.h): the largest channel of what
    // one sample adds by indirect light, and how much the roughness of earlier bounces carries
    // over to later glossy ones. 0 turns either off.
    float clampIndirect = 0.0f;
    float glossyFilter = 0.0f;
    // Another seed gives noise independent of seed 0's (for references, or animation frames).
    uint32_t seed = 0;
    // Path guiding (kernel/integrator/guiding.h): learns where light comes from while it
    // renders, and starts again with the image.
    bool pathGuiding = false;
    uint32_t debugView = 0;  // UCR_DEBUG_VIEW_*
    bool domeVisibleToCamera = true;
    // Adaptive sampling: pixels whose relative error is below noiseThreshold stop taking
    // samples, once they have minSamples. 0 is off.
    float noiseThreshold = 0.0f;
    uint32_t minSamples = 16;
    uint32_t maxSamples = 0;  // for the sample count debug view

    // A frame while something moves, instead of samples in the film: one sample a pixel at
    // interactiveScale times the resolution, denoised and upscaled with what the frames before
    // it showed. sampleIndex then counts interactive frames.
    bool interactive = false;
    float interactiveScale = 0.5f;
    double worldToView[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    double viewToClip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    // Samples over which the film fades in over the last interactive frame; 0 shows the film
    // alone.
    uint32_t blendSamples = 0;
};

// A view of the finished film, valid until the next render() or until the device is destroyed.
// Rows are bottom-up. On Metal the pointers are the GPU's own buffers (unified memory), so
// reading them copies nothing.
struct FilmView
{
    int width = 0;
    int height = 0;
    const float* color = nullptr;  // RGBA, scene-linear, premultiplied
    const float* depth = nullptr;  // clip-space mapped to [0, 1], 1 where nothing is hit
    const int32_t* primId = nullptr;
    const int32_t* instanceId = nullptr;
    const int32_t* elementId = nullptr;
};

class Device
{
public:
    virtual ~Device() = default;

    virtual Backend backend() const = 0;
    virtual std::string description() const = 0;

    // Takes the scene to render. The device keeps what it built for meshes it has seen.
    virtual void setScene(std::shared_ptr<const SceneDesc> scene) = 0;
    // Uploads the scene and builds its acceleration structures now; render() does it otherwise.
    virtual bool prepareScene() { return true; }

    // Adds samples to the film and waits for them. Returns false when nothing was rendered.
    virtual bool render(const FrameRequest& request) = 0;
    virtual FilmView film() const = 0;
    // Gets ready for interactive frames (FrameRequest::interactive) of this size, in the
    // background. True once they can be rendered; a backend without them never is.
    virtual bool prepareInteractive(int /*width*/, int /*height*/, float /*scale*/) { return false; }
    // The pixels still taking samples after the last render(); -1 when the backend does not
    // sample adaptively.
    virtual int64_t activePixels() const { return -1; }
    // Pipelines and upscalers still being made in the background.
    virtual int backgroundWork() const { return 0; }

    // Memory the scene's meshes take, with their acceleration structures.
    virtual size_t geometryBytes() const { return 0; }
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
