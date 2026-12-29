// The interface every backend implements (docs/ARCHITECTURE.md §5). It knows nothing of Hydra.
#pragma once

#include "core/lpe.h"
#include "core/scene.h"
#include "kernel/film/aov_types.h"
#include "kernel/integrator/interactive_types.h"
#include "kernel/util/bench.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ucr {

enum class Backend
{
    Auto,
    Metal,
    Optix,
    Cpu,
};

const char* backendName(Backend backend);

// Parses "auto", "metal", "optix" or "cpu"; anything else is Auto.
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
    uint32_t pixelOffset[2] = {0, 0};  // the film's place in the whole image
    // Samples already in the film; 0 starts the image again.
    uint32_t sampleIndex = 0;
    uint32_t samplesPerPixel = 1;
    uint32_t maxBounces = 8;
    // Bias against fireflies (kernel/integrator/path_trace.h): the largest channel of what
    // one sample adds by indirect light, and how much the roughness of earlier bounces carries
    // over to later glossy ones. 0 turns either off.
    float clampIndirect = 0.0f;
    float glossyFilter = 0.0f;
    // The camera's exposure: the image and its light path AOVs are scaled by it. The clamp and the
    // noise that stops a pixel are of the image as exposed.
    float exposure = 1.0f;
    // Another seed gives noise independent of seed 0's (for references, or animation frames).
    uint32_t seed = 0;
    // Path guiding (kernel/integrator/guiding.h): learns where light comes from while it
    // renders, and starts again with the image.
    bool pathGuiding = false;
    // The deep bounces in a dispatch of their own (kernel/integrator/survivors.h): faster, and the
    // same image. Metal only, and only once its pipelines are compiled; not with path guiding,
    // light path expressions or a debug view.
    bool deepPass = true;
    // It costs about 0.07 ms a sample and saves 11 to 23 ns a path (an M5 Pro): once a sample had
    // fewer paths than this for it, the image's other samples are one dispatch.
    uint32_t deepPassMin = 4096;
    // Unbiased cascade firefly re-weighting (kernel/film/film.h, Zirr et al. 2018).
    bool fireflyReweight = false;
    // Surfaces are shaded by the fast BSDF, which gives the reference's numbers for less
    // (kernel/closure/bsdf.h), and not by the reference one. A backend that has only the reference
    // renders with that.
    bool fastBsdf = true;
    // Motion blur: when the frame itself is, from 0 where the shutter opens to 1 where it closes, and
    // clipToWorld at even times of the shutter, 16 floats each (up to UCR_MAX_CAMERA_KEYS); empty
    // when the camera stands still. The scene's meshes and instances have their own keys.
    float frameTime = 0.0f;
    // Current scene frame number (USD timeCode / MaterialX frame and time nodes).
    float frame = 0.0f;
    std::vector<float> cameraMotion;
    // Depth of field: how far a ray through the edge of the lens is from the one through its centre on
    // the near and the far plane, in NDC, x and y each; 0 for a pinhole.
    // Interactive frames are a pinhole's.
    float lensNear[2] = {0.0f, 0.0f};
    float lensFar[2] = {0.0f, 0.0f};
    uint32_t debugView = 0;  // UCR_DEBUG_VIEW_*
    bool domeVisibleToCamera = true;
    // Adaptive sampling: pixels whose relative error is below noiseThreshold stop taking
    // samples, once they have minSamples. 0 is off.
    float noiseThreshold = 0.0f;
    uint32_t minSamples = 16;
    uint32_t maxSamples = 0;  // for the sample count debug view

    // AOVs besides colour, depth and ids. They are gathered with the samples, so the film has
    // to start again (sampleIndex 0) when they change. An expression's param is its place in lpes.
    std::vector<UcrAovChannel> aovs;
    std::shared_ptr<const LpeSet> lpes;
    uint32_t cryptoMask = 0;  // bit k: Cryptomatte layer k

    // A frame while something moves, instead of samples in the film: one sample a pixel at
    // interactiveScale times the resolution (one over ucr:interactivePixelSize), denoised and
    // upscaled with what the frames before it showed. sampleIndex then counts interactive frames.
    bool interactive = false;
    float interactiveScale = 0.5f;
    // Whether they choose light samples from those of the frame before too (kernel/integrator/reuse.h).
    bool interactiveReuse = true;
    // Whether their paths end at the neural radiance cache (kernel/integrator/cache.h).
    bool interactiveCache = false;
    double worldToView[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    double viewToClip[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    // Samples over which the film fades in over the last interactive frame; 0 shows the film
    // alone.
    uint32_t blendSamples = 0;
    // For tests: interactive frames through the pixels' centres, so that every backend traces the
    // same rays, kept as they were traced (Device::interactiveCapture). Backends without a denoiser
    // render them too, then.
    bool interactiveCapture = false;

    // Benchmarks (tools/bench, docs/BENCHMARKS.md). None of these is a render setting: the delegate
    // takes them from the environment (UCR_PROFILE, UCR_BENCH_ABLATE, UCR_BENCH_COUNT).
    // 1 times each render on the device (Device::timing); 2 also each of its passes on the GPU.
    int profile = 0;
    // Renders with the kernel compiled for exactly this scene, and waits for it, where render()
    // otherwise starts on a more general one that is ready (Metal).
    bool exactPipeline = false;
    // UCR_ABLATE_* and UCR_TWICE_*: work the path tracer leaves out, or does twice. Metal only; with
    // an ablation the image is not the scene's.
    uint32_t ablate = 0;
    // UCR_FEATURE_* of the materials (UCR_FEATURE_MATERIAL_ALL) the kernel is compiled with or
    // without, whatever the scene's materials use. Metal only. With one more the image is the
    // scene's, and the time added is what the code costs a scene that never runs it.
    uint32_t featuresOn = 0;
    uint32_t featuresOff = 0;
    // Counts what the paths do (Device::pathStats). The CPU backend only.
    bool countPaths = false;
    // Captures this render's GPU commands into a .gputrace for Xcode. Metal only, and only in a
    // process started with MTL_CAPTURE_ENABLED=1.
    std::string gpuTrace;
};

// How long the last render() took, for a request with profile set.
struct FrameTiming
{
    double wallMs = 0.0;    // render(), from its start until the samples were there
    double encodeMs = 0.0;  // of that, before the commands were handed to the GPU
    double gpuMs = 0.0;     // what the GPU itself reports, start to end; 0 where it does not
    // The path tracer's pipeline that ran: its UCR_FEATURE_* bits, and whether it is the one
    // compiled for just what the scene uses rather than a more general stand-in.
    uint64_t variant = 0;
    bool exactVariant = true;
    // Paths whose deep bounces had a dispatch of their own (FrameRequest::deepPass); -1 when the
    // sample was one dispatch.
    int64_t deepPaths = -1;
    // With profile 2: the GPU time of each pass of the frame, in the order they ran.
    struct Pass
    {
        const char* name = "";
        double ms = 0.0;
    };
    std::vector<Pass> passes;
};

// The last interactive frame of FrameRequest::interactiveCapture, at the size it was traced at,
// rows bottom-up; valid until the next render().
struct InteractiveCaptureView
{
    int width = 0;
    int height = 0;
    const UcrInteractiveCapture* samples = nullptr;
};

// The parts of the film Device::film() is asked for.
enum FilmParts : uint32_t
{
    kFilmColor = 1u << 0,
    kFilmIds = 1u << 1,     // depth and ids
    kFilmAovs = 1u << 2,    // with pixelCount, which their averages need
    kFilmCrypto = 1u << 3,  // with pixelCount too
    kFilmAll = kFilmColor | kFilmIds | kFilmAovs | kFilmCrypto,
};

// A view of the finished film, valid until the next render() or until the device is destroyed.
// Rows are bottom-up. On Metal the pointers are the GPU's own buffers (unified memory), so
// reading them copies nothing; OptiX copies the parts asked for to the host when they have changed,
// and leaves the others' pointers null.
struct FilmView
{
    int width = 0;
    int height = 0;
    const float* color = nullptr;  // RGBA, scene-linear, premultiplied
    const float* depth = nullptr;  // clip-space mapped to [0, 1], 1 where nothing is hit
    const int32_t* primId = nullptr;
    const int32_t* instanceId = nullptr;
    const int32_t* elementId = nullptr;
    // FrameRequest::aovs, four floats each, all of a pixel's side by side. Averages are sums
    // still, over each pixel's own samples (sampleCount masks out the stopped bit).
    const float* aovs = nullptr;
    uint32_t aovCount = 0;
    const uint32_t* pixelCount = nullptr;
    uint32_t sampleCount(size_t pixel) const
    {
        return pixelCount ? pixelCount[pixel] & 0x7fffffffu : 1u;
    }
    // UCR_CRYPTO_SLOTS for each wanted layer of a pixel, in no order.
    const UcrCryptoSlot* crypto = nullptr;
    uint32_t cryptoMask = 0;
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
    // The most FrameRequest::samplesPerPixel worth asking for: above 1 where that is faster than as many
    // calls, and the image the same.
    virtual uint32_t samplesAtOnce() const { return 1; }
    // The samples the last render() added: fewer than it was asked for when every pixel stopped before.
    virtual uint32_t samplesRendered() const { return 1; }
    // The parts asked for (FilmParts) of the film as it is now.
    virtual FilmView film(uint32_t parts) const = 0;
    // Gets ready for interactive frames (FrameRequest::interactive) of this size, in the
    // background. True once they can be rendered; a backend without them never is.
    virtual bool prepareInteractive(int /*width*/, int /*height*/, float /*scale*/) { return false; }
    // The pixels still taking samples after the last render(); -1 when the backend does not
    // sample adaptively.
    virtual int64_t activePixels() const { return -1; }
    virtual InteractiveCaptureView interactiveCapture() const { return {}; }
    // Pipelines and upscalers still being made in the background.
    virtual int backgroundWork() const { return 0; }

    // Memory the scene's meshes take, with their acceleration structures.
    virtual size_t geometryBytes() const { return 0; }

    // For benchmarks: the last render()'s times when its request had profile set, else null; and
    // what the paths did since the image started (sampleIndex 0), when requests had countPaths.
    virtual const FrameTiming* timing() const { return nullptr; }
    virtual bool pathStats(UcrPathStats* /*total*/) const { return false; }
};

struct DeviceOptions
{
    Backend backend = Backend::Auto;
    // Where compiled kernels are (ucr_kernels.metallib, ucr_kernels.ptx): the plugin's resources
    // folder.
    std::string kernelDirectory;
};

// Creates the preferred backend. Auto means Metal where it is available, else OptiX, else the CPU.
// If the preferred backend cannot start, the CPU backend is returned and log says why.
std::unique_ptr<Device> createDevice(const DeviceOptions& options, std::string* log = nullptr);

}  // namespace ucr
