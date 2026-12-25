#include "device/optix/optix_device.h"

#include "core/blue_noise.h"
#include "device/cpu/cpu_textures.h"
#include "device/optix/kernel_compiler.h"
#include "device/optix/launch.h"
#include "device/scene_tables.h"

// OptiX's headers after the kernels': they bring windows.h.
#include "device/optix/optix_accel.h"
#include "device/optix/optix_common.h"
#include "device/optix/optix_interactive.h"
#include "device/optix/optix_pipeline.h"

#include <optix_function_table_definition.h>

#include <algorithm>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <list>
#include <map>
#include <unordered_map>

namespace ucr {
namespace {

using namespace optix;

constexpr const char* kKernelFile = "ucr_kernels.ptx";
constexpr const char* kInteractiveFile = "ucr_interactive.ptx";
// The film's kernels again, as OptiX-IR with every function inline: what a scene's features are
// bound in. OptiX takes what a bound value rules out from OptiX-IR before it compiles the rest;
// of PTX, which NVRTC has compiled already, it only folds the branches.
constexpr const char* kBoundKernelFile = "ucr_kernels.optixir";
static_assert(sizeof(UcrOptixLaunch) <= 64 * 1024, "launch parameters live in constant memory");

bool verbose()
{
    static const bool on = [] {
        const char* value = std::getenv("UCR_VERBOSE");
        return value && *value && std::strcmp(value, "0") != 0;
    }();
    return on;
}

// The film is rendered by a pipeline for what the scene and the frame use alone, made in the
// background while the pipeline for every scene renders (OptixDevice::variant), as on Metal.
// UCR_OPTIX_SPECIALISE=0: by the pipeline for every scene and no other. =wait: by nothing before the
// scene's own is there, for images that are to be the same each time and for timings.
enum class Specialise
{
    Off,
    On,
    Wait,
};
Specialise specialise()
{
    static const Specialise mode = [] {
        const char* value = std::getenv("UCR_OPTIX_SPECIALISE");
        return !value || !*value                  ? Specialise::On
               : std::strcmp(value, "0") == 0     ? Specialise::Off
               : std::strcmp(value, "wait") == 0 ? Specialise::Wait
                                                  : Specialise::On;
    }();
    return mode;
}
// As many of those pipelines are kept, the ones last used: a scene has two where both are timed.
constexpr size_t kVariants = 12;

// Kernels compiled for a scene can reorder threads after each ray of a path but the first
// (kernels.cu), which makes one scene half again as fast and another half as fast, and nothing a
// scene is known by says which. So the device has both kinds and times them on the film's own
// samples, which are the same from either: each renders a launch that is not counted, then they
// take turns, one, the other, the other, the one, so that samples getting cheaper or dearer as the
// film goes on count for neither. When each has rendered for kTimedSeconds, or kTimedRounds such
// rounds are over, the faster renders the rest; reordering has to be faster by kTimedGain, since
// two timings of one pipeline differ by about as much.
// UCR_OPTIX_REORDER=0: no reordering, and no second kernels. =1: reordering, without timing.
enum class Reorder
{
    Timed,
    Never,
    Always,
};
Reorder reordering()
{
    static const Reorder mode = [] {
        const char* value = std::getenv("UCR_OPTIX_REORDER");
        return !value || !*value ? Reorder::Timed : std::strcmp(value, "0") == 0 ? Reorder::Never : Reorder::Always;
    }();
    return mode;
}
constexpr double kTimedSeconds = 0.1;
constexpr int kTimedRounds = 4;
constexpr double kTimedGain = 0.95;
// What the pipelines for every scene have bound: kernels that only read at each branch that every
// feature is there are half again as slow as kernels that are told when they are compiled.
const uint32_t kEveryFeature = 0xffffffffu;

// Where an array that lives in a block of host memory is, once the block is copied whole to on.
template <typename T>
const T* inBlock(const void* block, size_t blockSize, const Buffer& on, const T* host)
{
    const char* base = static_cast<const char*>(block);
    const char* at = reinterpret_cast<const char*>(host);
    if (!host || !base || at < base || at >= base + blockSize)
        return nullptr;
    return devicePointer<const T>(on.ptr() + CUdeviceptr(at - base));
}

// A texture's levels on the GPU, kept while the scenes use them. The texels it was copied from are
// kept too, so that their address is not another's while this is.
struct TexelImage
{
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    uint32_t format = 0;
    std::vector<Buffer> levels;
    std::vector<UcrTexelLevel> records;
};

// A volume's memory, copied whole like a mesh's.
struct VolumeMemory
{
    std::shared_ptr<const VolumeDesc> desc;
    Buffer block;
};

class OptixDevice final : public Device
{
public:
    ~OptixDevice() override;
    bool start(const DeviceOptions& options, std::string* why);

    Backend backend() const override { return Backend::Optix; }
    std::string description() const override { return _description; }
    void setScene(std::shared_ptr<const SceneDesc> scene) override
    {
        if (scene)
            _scene = std::move(scene);
    }
    bool prepareScene() override;
    bool render(const FrameRequest& request) override;
    FilmView film() const override;
    int64_t activePixels() const override { return _activePixels; }
    bool prepareInteractive(int width, int height, float scale) override;
    InteractiveCaptureView interactiveCapture() const override;
    size_t geometryBytes() const override { return _geometry.bytes(); }
    int backgroundWork() const override;

private:
    bool current() const { return _cuda.context && cuCtxSetCurrent(_cuda.context) == CUDA_SUCCESS; }
    bool buildScene(std::string* why);
    bool buildTextures(const SceneDesc& scene, std::string* why);
    bool buildVolumes(const SceneDesc& scene, std::string* why);
    bool resizeFilm(int width, int height, std::string* why);
    bool download(std::string* why) const;
    // The scene, textures and traversables of a launch, as every frame has them.
    void fillLaunch(UcrOptixLaunch& launch) const;
    bool renderInteractive(const FrameRequest& request, std::string* why);
    // The pipeline of interactive frames, for scenes that move or for those that do not: made on a
    // thread of its own when first asked for, and waited for only with wait.
    const Pipeline* interactivePipeline(bool moving, bool wait, std::string* why);
    bool prepareCache(size_t samples, std::string* why);
    bool samplesLights() const { return _scene->infiniteLightCount > 0 || !_scene->emitters.empty(); }
    static void report(const std::string& why) { std::fprintf(stderr, "usdcc-render: OptiX: %s\n", why.c_str()); }

    // First, so that it goes last: what comes after frees its memory in this context.
    struct Context
    {
        CUdevice device = 0;
        CUcontext context = nullptr;
        OptixDeviceContext optix = nullptr;
        ~Context()
        {
            if (optix)
                optixDeviceContextDestroy(optix);
            if (context)
                cuDevicePrimaryCtxRelease(device);
        }
    } _cuda;

    std::string _description;
    std::vector<char> _kernels;
    std::vector<char> _boundKernels;  // kBoundKernelFile, or none
    std::unique_ptr<Pipeline> _still;   // for scenes that stand still while the shutter is open
    std::unique_ptr<Pipeline> _moving;  // and for those that do not, made when one comes
    // The same for interactive frames, still and moving, from their own kernels.
    struct Made
    {
        std::unique_ptr<Pipeline> pipeline;
        std::string why;
    };
    std::vector<char> _interactiveKernels;
    std::unique_ptr<Pipeline> _interactivePipelines[2];
    std::future<Made> _pendingPipelines[2];
    std::string _interactiveFailure;
    // The film's pipelines for what a scene and a frame use alone (UCR_FEATURE_*): of kernels
    // compiled for those features where there is a compiler (kernel_compiler.h), else of the kernels
    // for every scene with the features bound (optix_pipeline.h), the OptiX-IR ones where they are
    // there. Each is made on a thread of its own, one at a time, and the last few used are kept.
    // Kernels that reorder threads are compiled or not there at all.
    struct Variant
    {
        uint32_t features = 0;
        bool moving = false;
        bool reorder = false;
        std::unique_ptr<Pipeline> pipeline;  // none: it could not be made, and is not tried again
        uint64_t used = 0;
    };
    // The pipeline to render features with: the one for exactly them when it is there, else the
    // one there with the fewest beyond them, else none, which leaves the pipeline for every scene.
    // Has the one for exactly them made. What it returns stays where it is when it is asked again.
    const Variant* variant(uint32_t features, bool moving, bool reorder);
    void makeVariant(uint32_t features, bool moving, bool reorder);
    uint32_t _sceneFeatures = 0;  // of the scene built, as the Metal device has them
    bool _thinWalled = false;     // some material of it is thin-walled
    std::unique_ptr<KernelCompiler> _compiler;
    std::list<Variant> _variants;
    Variant _making;  // what _pendingVariant makes
    std::future<Made> _pendingVariant;
    std::atomic<bool> _closing{false};
    uint64_t _variantUses = 0;
    // The timing of a scene's two pipelines (Reorder). Of one scene, its features and the film's
    // size: what makes reordering pay is in those. The camera is not, and a scene seen from
    // elsewhere keeps what was chosen.
    struct Timing
    {
        uint64_t scene = ~0ull;  // _builtVersion
        uint32_t features = 0;
        bool moving = false;
        int width = 0, height = 0;
        int launches = 0;        // rendered so far, by either
        double seconds[2] = {};  // of the launches counted: without reordering, with it
        double samples[2] = {};  // and the samples of a pixel they rendered
        int chosen = -1;         // 0 or 1 once it is known
        int first = 0;           // the one that begins: what was chosen before
    } _timing;
    // Which of the two renders the launch to come, and whether the launch is counted.
    int timedPipeline(uint32_t features, bool* counted);
    void timed(int which, double seconds, uint32_t samples);

    std::shared_ptr<const SceneDesc> _scene = std::make_shared<SceneDesc>();
    std::shared_ptr<const SceneDesc> _built;
    uint64_t _builtVersion = ~0ull;
    bool _moves = false;
    SceneCounts _counts;
    Geometry _geometry;
    Buffer _meshTable, _instanceTable, _materialTable, _lights, _lightData, _lightTree, _emitters, _materialCode,
        _materialConstants, _motion, _cryptoIds, _volumeTable;
    std::unordered_map<const VolumeDesc*, std::shared_ptr<VolumeMemory>> _volumes;
    std::map<const std::vector<uint8_t>*, std::shared_ptr<TexelImage>> _texels;
    Buffer _textureTable, _texelImages, _texelLevels;
    uint32_t _textureCount = 0;
    Buffer _blueNoise, _srgb;
    std::shared_ptr<const LpeSet> _lpes;
    Buffer _lpeNext, _lpeAccept;

    int _width = 0;
    int _height = 0;
    Buffer _accum, _accumHalf, _color, _depth, _primId, _instanceId, _elementId, _pixelCount, _below, _counters,
        _cascades, _aovFilm, _crypto, _launch;
    Buffer _guideKeys, _guideTrain, _guideCounts, _guideModel;
    uint32_t _aovCount = 0;
    uint32_t _cryptoMask = 0;
    uint32_t _cryptoLayers = 0;
    int64_t _activePixels = -1;

    // What film() hands out: the GPU's film, copied when it has changed since.
    mutable bool _colorStale = false;
    mutable bool _idsStale = false;  // depth and ids, which only the first sample writes
    mutable std::vector<ucr_float4> _hostColor;
    mutable std::vector<float> _hostDepth;
    mutable std::vector<int32_t> _hostPrimId, _hostInstanceId, _hostElementId;
    mutable std::vector<uint32_t> _hostPixelCount;
    mutable std::vector<float> _hostAovs;
    mutable std::vector<UcrCryptoSlot> _hostCrypto;

    // Interactive frames (optix_interactive.h). What the frame before saw, for motion and reuse, as
    // on Metal.
    TemporalDenoiser _denoiser;
    bool _denoiserFailed = false;
    int _inputWidth = 0;
    int _inputHeight = 0;
    Buffer _interactiveDepth, _interactivePrimId, _interactiveInstanceId, _interactiveElementId, _shown;
    Buffer _previousInstances, _reservoirs[2];
    uint32_t _previousInstanceCount = 0;
    uint64_t _previousSceneVersion = 0;
    uint64_t _previousShadingVersion = 0;
    float _previousWorldToClip[16] = {};
    bool _interactiveHistory = false;
    bool _reuseHistory = false;
    Buffer _cacheParameters, _cacheGradients, _cacheMoments, _cacheSamples;
    uint32_t _cacheStep = 0;
    Buffer _capture;
    int _captureWidth = 0;
    int _captureHeight = 0;
    mutable bool _captureStale = false;
    mutable std::vector<UcrInteractiveCapture> _hostCapture;
};

OptixDevice::~OptixDevice()
{
    for (std::future<Made>& pending : _pendingPipelines)
        if (pending.valid())
            pending.wait();
    // A compile is not stopped half way: its kernels go to the cache for the next device. OptiX is
    // not asked to make a pipeline of them.
    _closing = true;
    if (_pendingVariant.valid())
        _pendingVariant.wait();
    // The members free their memory after this; it is the context's, which has to be current then.
    if (current())
        cuCtxSynchronize();
}

const Pipeline* OptixDevice::interactivePipeline(bool moving, bool wait, std::string* why)
{
    std::unique_ptr<Pipeline>& made = _interactivePipelines[moving ? 1 : 0];
    if (made)
        return made.get();
    if (!_interactiveFailure.empty())
    {
        *why = _interactiveFailure;
        return nullptr;
    }
    std::future<Made>& pending = _pendingPipelines[moving ? 1 : 0];
    if (!pending.valid())
        pending = std::async(std::launch::async, [this, moving] {
            Made result;
            const auto begin = std::chrono::steady_clock::now();
            result.pipeline = std::make_unique<Pipeline>();
            if (_interactiveKernels.empty())
                result.why = std::string("the kernels of interactive frames (") + kInteractiveFile + ") are missing";
            else if (cuCtxSetCurrent(_cuda.context) != CUDA_SUCCESS)
                result.why = "the CUDA context is not there";
            else if (result.pipeline->create(_cuda.optix, _interactiveKernels, moving, true, &result.why) &&
                     verbose())
                std::fprintf(stderr, "usdcc-render: OptiX pipeline of interactive frames made in %.2f s\n",
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
            return result;
        });
    if (!wait && pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return nullptr;
    Made result = pending.get();
    if (!result.pipeline || !result.pipeline->ready())
    {
        _interactiveFailure = "no pipeline for interactive frames: " + result.why;
        report(_interactiveFailure);
        *why = _interactiveFailure;
        return nullptr;
    }
    made = std::move(result.pipeline);
    return made.get();
}

const OptixDevice::Variant* OptixDevice::variant(uint32_t features, bool moving, bool reorder)
{
    const Specialise mode = specialise();
    if (mode == Specialise::Off)
        return nullptr;
    for (;;)
    {
        Variant* best = nullptr;
        bool known = false;
        for (Variant& made : _variants)
        {
            if (made.moving != moving || made.reorder != reorder)
                continue;
            known = known || made.features == features;
            if (made.pipeline && (made.features & features) == features &&
                (!best || std::bitset<32>(made.features).count() < std::bitset<32>(best->features).count()))
                best = &made;
        }
        const bool wait = mode == Specialise::Wait && !known;
        if (_pendingVariant.valid() &&
            (wait || _pendingVariant.wait_for(std::chrono::seconds(0)) == std::future_status::ready))
        {
            Made made = _pendingVariant.get();
            if (!made.pipeline)
                report((_making.reorder ? "no pipeline that reorders threads for the scene's features: "
                                        : "no pipeline for the scene's features: ") +
                       made.why);
            _making.pipeline = std::move(made.pipeline);
            _making.used = ++_variantUses;
            _variants.push_back(std::move(_making));
            // Nothing is launched now: the one longest unused can go. Not one just returned, which
            // is the one last used.
            if (_variants.size() > kVariants)
                _variants.erase(std::min_element(_variants.begin(), _variants.end(),
                                                 [](const Variant& a, const Variant& b) { return a.used < b.used; }));
            continue;
        }
        if (!known && !_pendingVariant.valid())
        {
            makeVariant(features, moving, reorder);
            if (wait)
                continue;
        }
        if (best)
            best->used = ++_variantUses;
        return best;
    }
}

void OptixDevice::makeVariant(uint32_t features, bool moving, bool reorder)
{
    _making = Variant{};
    _making.features = features;
    _making.moving = moving;
    _making.reorder = reorder;
    _pendingVariant = std::async(std::launch::async, [this, features, moving, reorder] {
        Made result;
        const auto begin = std::chrono::steady_clock::now();
        const auto since = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        };
        std::vector<char> kernels;
        bool cached = false;
        std::string why;
        const bool compiled = _compiler && _compiler->compile(features, reorder, &kernels, &cached, &why);
        if (reorder && !compiled)
        {
            // The kernels for every scene do not reorder: there is nothing to bind.
            result.why = _compiler ? why : "there is no compiler";
            return result;
        }
        if (_compiler && !compiled)
            report("no kernels for the scene's features, which are bound instead: " + why);
        const double compileSeconds = since();
        if (_closing)
            return result;
        if (cuCtxSetCurrent(_cuda.context) != CUDA_SUCCESS)
        {
            result.why = "the CUDA context is not there";
            return result;
        }
        auto pipeline = std::make_unique<Pipeline>();
        bool own = compiled && pipeline->create(_cuda.optix, kernels, moving, false, &why);
        if (reorder && !own)
        {
            result.why = why;
            return result;
        }
        if (compiled && !own)
            report("no pipeline of the kernels for the scene's features, which are bound instead: " + why);
        bool ir = false;
        if (!own && !_boundKernels.empty())
        {
            pipeline = std::make_unique<Pipeline>();
            ir = pipeline->create(_cuda.optix, _boundKernels, moving, false, &why, &features);
            if (!ir)
                report("no pipeline of the OptiX-IR kernels, the PTX ones are bound instead: " + why);
        }
        if (!own && !ir)
        {
            pipeline = std::make_unique<Pipeline>();
            if (!pipeline->create(_cuda.optix, _kernels, moving, false, &result.why, &features))
                return result;
        }
        result.pipeline = std::move(pipeline);
        if (verbose())
            std::fprintf(stderr,
                         "usdcc-render: OptiX pipeline for features 0x%x%s made in %.2f s, its kernels %s in %.2f s of it\n",
                         features, reorder ? " that reorders threads" : "", since(), ir ? "bound, OptiX-IR" : !own ? "bound" : cached ? "from the cache" : "compiled",
                         compileSeconds);
        return result;
    });
}

int OptixDevice::timedPipeline(uint32_t features, bool* counted)
{
    Timing& t = _timing;
    if (t.scene != _builtVersion || t.features != features || t.moving != _moves || t.width != _width ||
        t.height != _height)
    {
        const int first = t.chosen >= 0 ? t.chosen : t.first;
        t = Timing{};
        t.scene = _builtVersion;
        t.features = features;
        t.moving = _moves;
        t.width = _width;
        t.height = _height;
        t.first = first;
    }
    *counted = false;
    if (t.chosen >= 0)
        return t.chosen;
    // One launch of each that is not counted: a pipeline's first takes longer, and so does a
    // film's. Then rounds of four.
    const int turn = t.launches < 2 ? t.launches : (t.launches - 2) % 4 == 0 || (t.launches - 2) % 4 == 3 ? 0 : 1;
    *counted = t.launches >= 2;
    return turn == 0 ? t.first : 1 - t.first;
}

void OptixDevice::timed(int which, double seconds, uint32_t samples)
{
    Timing& t = _timing;
    if (t.launches >= 2)
    {
        t.seconds[which] += seconds;
        t.samples[which] += double(samples);
    }
    ++t.launches;
    const int rounds = (t.launches - 2) / 4;
    if (t.launches < 6 || (t.launches - 2) % 4 != 0 ||
        (rounds < kTimedRounds && std::min(t.seconds[0], t.seconds[1]) < kTimedSeconds))
        return;
    const double without = t.seconds[0] / t.samples[0], with = t.seconds[1] / t.samples[1];
    t.chosen = with < kTimedGain * without ? 1 : 0;
    if (verbose())
        std::fprintf(stderr,
                     "usdcc-render: OptiX threads are %s: a sample takes %.3f ms with reordering and %.3f ms without\n",
                     t.chosen ? "reordered" : "not reordered", with * 1000.0, without * 1000.0);
}

int OptixDevice::backgroundWork() const
{
    int work = _pendingVariant.valid() &&
                       _pendingVariant.wait_for(std::chrono::seconds(0)) != std::future_status::ready
                   ? 1
                   : 0;
    for (const std::future<Made>& pending : _pendingPipelines)
        work += pending.valid() && pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready ? 1 : 0;
    return work;
}

bool OptixDevice::start(const DeviceOptions& options, std::string* why)
{
    const auto started = std::chrono::steady_clock::now();
    const auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    if (!loadCudaDriver(why))
        return false;
    if (!cudaOk(cuInit(0), "cuInit", why))
        return false;
    int count = 0;
    if (!cudaOk(cuDeviceGetCount(&count), "cuDeviceGetCount", why))
        return false;
    // The first GPU with RT cores: the kernels are compiled for them (UCR_CUDA_ARCH).
    bool found = false;
    for (int i = 0; i < count && !found; ++i)
    {
        CUdevice device = 0;
        int major = 0, minor = 0;
        if (cuDeviceGet(&device, i) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS)
            continue;
        if (major * 10 + minor >= 75)
        {
            _cuda.device = device;
            found = true;
        }
    }
    if (!found)
    {
        *why = count == 0 ? "there is no CUDA GPU" : "no GPU has RT cores (compute capability 7.5)";
        return false;
    }
    if (!cudaOk(cuDevicePrimaryCtxRetain(&_cuda.context, _cuda.device), "cuDevicePrimaryCtxRetain", why))
    {
        _cuda.context = nullptr;
        return false;
    }
    if (!current())
    {
        *why = "the GPU's CUDA context cannot be made current";
        return false;
    }
    const double cudaSeconds = since(started);
    if (!optixOk(optixInit(), "optixInit (OptiX needs NVIDIA driver 590 or newer)", why))
        return false;
    OptixDeviceContextOptions contextOptions{};
    contextOptions.logCallbackFunction = [](unsigned int level, const char* tag, const char* message, void*) {
        std::fprintf(stderr, "usdcc-render: OptiX %u %s: %s\n", level, tag, message);
    };
    // UCR_OPTIX_LOG=1 to 4 says how much OptiX tells (4: everything); errors only, or warnings with
    // UCR_VERBOSE, without it.
    const char* level = std::getenv("UCR_OPTIX_LOG");
    contextOptions.logCallbackLevel = level && *level ? std::atoi(level) : verbose() ? 3 : 2;
    const char* validation = std::getenv("UCR_OPTIX_VALIDATION");
    contextOptions.validationMode = validation && std::strcmp(validation, "1") == 0
                                        ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL
                                        : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;
    if (!optixOk(optixDeviceContextCreate(_cuda.context, &contextOptions, &_cuda.optix), "optixDeviceContextCreate",
                 why))
        return false;

    if (options.kernelDirectory.empty())
    {
        *why = "the kernels' folder is not known";
        return false;
    }
    const std::string path = options.kernelDirectory + "/" + kKernelFile;
    std::ifstream file(path, std::ios::binary);
    _kernels.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    if (_kernels.empty())
    {
        *why = "the kernels are not in " + path;
        return false;
    }
    const auto begin = std::chrono::steady_clock::now();
    _still = std::make_unique<Pipeline>();
    if (!_still->create(_cuda.optix, _kernels, false, false, why, &kEveryFeature))
        return false;
    // Those of interactive frames are made when they are first wanted; without them there are none.
    std::ifstream interactive(options.kernelDirectory + "/" + kInteractiveFile, std::ios::binary);
    _interactiveKernels.assign(std::istreambuf_iterator<char>(interactive), std::istreambuf_iterator<char>());
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX pipeline made in %.2f s; started in %.2f s, CUDA %.2f s of it\n",
                     since(begin), since(started), cudaSeconds);
    if (specialise() != Specialise::Off)
    {
        // UCR_OPTIX_COMPILER=0: no kernels are compiled here, as on a machine without a compiler.
        const char* compiler = std::getenv("UCR_OPTIX_COMPILER");
        auto found = std::make_unique<KernelCompiler>();
        std::string missing = "UCR_OPTIX_COMPILER=0";
        if (!(compiler && std::strcmp(compiler, "0") == 0) && found->find(options.kernelDirectory, &missing))
            _compiler = std::move(found);
        // UCR_OPTIX_IR=0: the PTX kernels are the ones bound, as where the OptiX-IR ones are not there.
        const char* ir = std::getenv("UCR_OPTIX_IR");
        if (!(ir && std::strcmp(ir, "0") == 0))
        {
            std::ifstream bound(options.kernelDirectory + "/" + kBoundKernelFile, std::ios::binary);
            _boundKernels.assign(std::istreambuf_iterator<char>(bound), std::istreambuf_iterator<char>());
        }
        if (verbose())
            std::fprintf(stderr, "usdcc-render: OptiX kernels for a scene's features are %s%s\n",
                         _compiler ? "compiled here" : ("bound, not compiled: " + missing).c_str(),
                         _boundKernels.empty() ? "" : "; OptiX-IR is what they are bound in");
    }

    if (!_blueNoise.upload(sobolBlueNoiseTable(), kSobolBlueNoiseWords * sizeof(uint32_t), why) ||
        !_srgb.upload(CpuTexture::srgbTable(), 256 * sizeof(float), why) ||
        !_counters.reserve(2 * sizeof(uint32_t), why) || !_launch.reserve(sizeof(UcrOptixLaunch), why))
        return false;

    char name[256] = {};
    cuDeviceGetName(name, int(sizeof(name)), _cuda.device);
    int driver = 0;
    cuDriverGetVersion(&driver);
    _description = std::string("OptiX ") + std::to_string(OPTIX_VERSION / 10000) + "." +
                   std::to_string(OPTIX_VERSION / 100 % 100) + "." + std::to_string(OPTIX_VERSION % 100) + ", " + name +
                   ", CUDA driver " + std::to_string(driver / 1000) + "." + std::to_string(driver % 1000 / 10);
    return true;
}

bool OptixDevice::prepareScene()
{
    std::string why;
    if (!current())
        return false;
    if (buildScene(&why))
        return true;
    report(why);
    return false;
}

bool OptixDevice::buildScene(std::string* why)
{
    if (_scene->version == _builtVersion && _built)
        return true;
    const auto begin = std::chrono::steady_clock::now();
    const SceneDesc& scene = *_scene;
    const bool moves = sceneMoves(scene);
    if (moves && !_moving)
    {
        auto pipeline = std::make_unique<Pipeline>();
        if (!pipeline->create(_cuda.optix, _kernels, true, false, why, &kEveryFeature))
            return false;
        _moving = std::move(pipeline);
    }

    const std::vector<UcrMaterialGpu> materials = materialTable(scene);
    std::vector<UcrInstanceGpu> instances;
    std::vector<uint32_t> cryptoIds;
    for (const InstanceDesc& inst : scene.instances)
    {
        if (inst.mesh >= scene.meshes.size())
            continue;
        instances.push_back(instanceRecord(inst, materials.size()));
        cryptoIds.insert(cryptoIds.end(), inst.cryptoIds, inst.cryptoIds + UCR_CRYPTO_LAYERS);
    }
    if (!_geometry.build(_cuda.optix, scene, instances, why))
        return false;
    std::vector<UcrMeshGpu> meshes;
    for (const auto& mesh : _geometry.meshes())
        meshes.push_back(mesh->record());

    if (!_meshTable.upload(meshes, why) || !_instanceTable.upload(instances, why) ||
        !_materialTable.upload(materials, why) || !_lights.upload(scene.lights, why) ||
        !_lightData.upload(scene.lightData, why) || !_lightTree.upload(scene.lightTree, why) ||
        !_emitters.upload(scene.emitters, why) || !_materialCode.upload(scene.materialCode, why) ||
        !_materialConstants.upload(scene.materialConstants, why) || !_motion.upload(scene.motion, why) ||
        !_cryptoIds.upload(cryptoIds, why) || !buildVolumes(scene, why) || !buildTextures(scene, why))
        return false;

    _counts.instances = uint32_t(instances.size());
    _counts.textures = _textureCount;
    _counts.cutouts = sceneHasCutouts(materials);
    _counts.solids = solidExtent(scene, materials);
    _moves = moves;
    // What the scene uses, as the Metal device has it (metal_device.mm).
    _sceneFeatures = 0;
    _thinWalled = false;
    for (const UcrMaterialGpu& m : materials)
    {
        _thinWalled |= (m.flags & UCR_MATERIAL_THIN_WALLED) != 0u;
        _sceneFeatures |= (m.flags >> UCR_MATERIAL_FEATURE_SHIFT) & UCR_FEATURE_MATERIAL_ALL;
        if ((m.flags & UCR_MATERIAL_HAS_THIN_FILM) != 0u)
            _sceneFeatures |= UCR_FEATURE_WAVELENGTHS;
    }
    if ((_sceneFeatures & UCR_FEATURE_DISPERSION) != 0u)
        _sceneFeatures |= UCR_FEATURE_WAVELENGTHS;
    if (_counts.cutouts)
        _sceneFeatures |= UCR_FEATURE_CUTOUTS;
    if (moves)
        _sceneFeatures |= UCR_FEATURE_MOTION;
    if (!scene.volumeInstances.empty())
        _sceneFeatures |= UCR_FEATURE_VOLUMES;
    for (const auto& mesh : scene.meshes)
        if (mesh->isCurves())
            _sceneFeatures |= UCR_FEATURE_CURVES;
    for (const UcrLightGpu& l : scene.lights)
    {
        if (l.type == UCR_LIGHT_RECT || l.type == UCR_LIGHT_DISK || l.type == UCR_LIGHT_SPHERE ||
            l.type == UCR_LIGHT_CYLINDER)
            _sceneFeatures |= UCR_FEATURE_LOCAL_LIGHTS;
        if (l.type == UCR_LIGHT_DOME && l.texture != UCR_LIGHT_NO_TEXTURE)
            _sceneFeatures |= UCR_FEATURE_DOME_TEXTURE;
        _sceneFeatures |= UCR_FEATURE_LIGHT_TYPE(l.type);
        if ((l.flags & UCR_LIGHT_SHAPED) != 0u)
            _sceneFeatures |= UCR_FEATURE_LIGHT_SHAPING;
        if (l.lightLinkMask != UCR_LINK_ALL || l.shadowLinkMask != UCR_LINK_ALL)
            _sceneFeatures |= UCR_FEATURE_LIGHT_LINKS;
        if (l.diffuse != 1.0f || l.specular != 1.0f)
            _sceneFeatures |= UCR_FEATURE_LIGHT_RESPONSE;
    }
    if (_counts.solids.reach > 0.0f)
        _sceneFeatures |= UCR_FEATURE_SOLIDS;
    for (const UcrEmitterGpu& e : scene.emitters)
        if (e.light == UCR_NO_EMITTER)
        {
            _sceneFeatures |= UCR_FEATURE_EMITTERS;
            break;
        }
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX scene features 0x%x\n", _sceneFeatures);
    _built = _scene;
    _builtVersion = scene.version;
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX scene of %zu meshes, %zu instances built in %.3f s, %.1f MB\n",
                     scene.meshes.size(), instances.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(),
                     double(_geometry.bytes()) / 1e6);
    return true;
}

bool OptixDevice::buildVolumes(const SceneDesc& scene, std::string* why)
{
    std::unordered_map<const VolumeDesc*, std::shared_ptr<VolumeMemory>> kept;
    std::vector<UcrVolumeGpu> volumes;
    for (const VolumeInstanceDesc& inst : scene.volumeInstances)
    {
        const std::shared_ptr<const VolumeDesc>& volume = scene.volumes[inst.volume];
        UcrVolumeGpu gpu;
        if (!volumeRecord(*volume, inst, &gpu))
            continue;
        std::shared_ptr<VolumeMemory>& memory = kept[volume.get()];
        if (!memory)
        {
            const auto found = _volumes.find(volume.get());
            if (found != _volumes.end())
                memory = found->second;
            else
            {
                memory = std::make_shared<VolumeMemory>();
                memory->desc = volume;
                if (!memory->block.upload(volume->block, volume->blockSize, why))
                    return false;
            }
        }
        gpu.index = inBlock(volume->block, volume->blockSize, memory->block, volume->index);
        gpu.majorants = inBlock(volume->block, volume->blockSize, memory->block, volume->majorants);
        gpu.data = inBlock(volume->block, volume->blockSize, memory->block, volume->data);
        volumes.push_back(gpu);
    }
    _volumes = std::move(kept);
    _counts.volumes = uint32_t(volumes.size());
    return _volumeTable.upload(volumes, why);
}

bool OptixDevice::buildTextures(const SceneDesc& scene, std::string* why)
{
    // As the CPU backend makes them (CpuDevice::buildTextures): one image for each texture that is
    // there more than once, the levels of buildTextureMipChain.
    std::vector<const TextureImage*> images;
    std::vector<UcrTextureGpu> table = textureTable(scene, &images);
    std::vector<const TextureImage*> known;
    std::vector<std::shared_ptr<TexelImage>> loaded;
    std::map<const std::vector<uint8_t>*, std::shared_ptr<TexelImage>> kept;
    for (size_t i = 0; i < images.size(); ++i)
    {
        if (!images[i])
            continue;
        const size_t at = size_t(std::find(known.begin(), known.end(), images[i]) - known.begin());
        if (at == known.size())
        {
            known.push_back(images[i]);
            std::shared_ptr<TexelImage> texels;
            if (std::shared_ptr<const std::vector<uint8_t>> pixels = images[i]->pixels())
            {
                const auto found = _texels.find(pixels.get());
                if (found != _texels.end())
                    texels = found->second;
                else
                {
                    texels = std::make_shared<TexelImage>();
                    texels->pixels = pixels;
                    texels->format = uint32_t(images[i]->format);
                    std::vector<TextureImage::MipLevel> mips = buildTextureMipChain(*images[i]);
                    const auto add = [&](const std::vector<uint8_t>& bytes, int width, int height) {
                        Buffer level;
                        if (!level.upload(bytes, why))
                            return false;
                        texels->records.push_back({level.as<const uint8_t>(), int32_t(width), int32_t(height)});
                        texels->levels.push_back(std::move(level));
                        return true;
                    };
                    if (!add(*pixels, images[i]->width, images[i]->height))
                        return false;
                    for (const TextureImage::MipLevel& mip : mips)
                        if (!add(mip.pixels, mip.width, mip.height))
                            return false;
                }
                kept[pixels.get()] = texels;
            }
            loaded.push_back(texels);
        }
        if (!loaded[at])
            continue;
        table[i].handle = at;
        table[i].flags = UCR_TEXTURE_LOADED;
    }
    _texels = std::move(kept);

    std::vector<UcrTexelLevel> levels;
    std::vector<size_t> first;
    for (const auto& texels : loaded)
    {
        first.push_back(levels.size());
        if (texels)
            levels.insert(levels.end(), texels->records.begin(), texels->records.end());
    }
    if (!_texelLevels.upload(levels, why))
        return false;
    std::vector<UcrTexelImage> gpuImages(loaded.size(), UcrTexelImage{});
    for (size_t i = 0; i < loaded.size(); ++i)
        if (loaded[i])
        {
            gpuImages[i].levels = _texelLevels.as<const UcrTexelLevel>() + first[i];
            gpuImages[i].format = loaded[i]->format;
            gpuImages[i].count = int32_t(loaded[i]->records.size());
        }
    _textureCount = uint32_t(table.size());
    return _texelImages.upload(gpuImages, why) && _textureTable.upload(table, why);
}

bool OptixDevice::resizeFilm(int width, int height, std::string* why)
{
    // What interactive frames showed was of the other size.
    _interactiveHistory = _reuseHistory = false;
    const size_t pixels = size_t(width) * size_t(height);
    const float one = 1.0f;
    unsigned int oneBits = 0;
    std::memcpy(&oneBits, &one, sizeof(oneBits));
    for (Buffer* b : {&_accum, &_accumHalf, &_color})
        if (!b->reserve(pixels * sizeof(ucr_float4), why) ||
            !cudaOk(cuMemsetD32(b->ptr(), 0u, pixels * 4), "cuMemsetD32", why))
            return false;
    for (Buffer* b : {&_depth, &_primId, &_instanceId, &_elementId, &_pixelCount})
        if (!b->reserve(pixels * sizeof(uint32_t), why) ||
            !cudaOk(cuMemsetD32(b->ptr(), b == &_depth ? oneBits : b == &_pixelCount ? 0u : 0xffffffffu, pixels),
                    "cuMemsetD32", why))
            return false;
    if (!_below.reserve(pixels, why) || !cudaOk(cuMemsetD8(_below.ptr(), 0, pixels), "cuMemsetD8", why))
        return false;
    _width = width;
    _height = height;
    _hostColor.assign(pixels, ucr_float4(0.0f, 0.0f, 0.0f, 0.0f));
    _hostDepth.assign(pixels, 1.0f);
    _hostPrimId.assign(pixels, -1);
    _hostInstanceId.assign(pixels, -1);
    _hostElementId.assign(pixels, -1);
    _hostPixelCount.assign(pixels, 0u);
    _colorStale = _idsStale = false;
    return true;
}

void OptixDevice::fillLaunch(UcrOptixLaunch& launch) const
{
    UcrSceneView& scene = launch.scene;
    scene.meshes = _meshTable.as<const UcrMeshGpu>();
    scene.instances = _instanceTable.as<const UcrInstanceGpu>();
    scene.materials = _materialTable.as<const UcrMaterialGpu>();
    scene.lights = _lights.as<const UcrLightGpu>();
    scene.lightData = _lightData.as<const float>();
    scene.lightTree = _lightTree.as<const UcrLightTreeNodeGpu>();
    scene.emitters = _emitters.as<const UcrEmitterGpu>();
    scene.materialCode = _materialCode.as<const UcrInstr>();
    scene.materialConstants = _materialConstants.as<const float>();
    scene.motion = _motion.as<const float>();
    scene.volumes = _volumeTable.as<const UcrVolumeGpu>();
    scene.blueNoise = _blueNoise.as<const uint32_t>();
    scene.time = launch.frame.frameTime;
    launch.textures.table = _textureTable.as<const UcrTextureGpu>();
    launch.textures.count = _textureCount;
    launch.textures.images = _texelImages.as<const UcrTexelImage>();
    launch.textures.srgb = _srgb.as<const float>();
    launch.traversable = _geometry.handle();
    launch.solids = _geometry.solids();
    launch.linkAnyHit = _geometry.linkAnyHit;
    launch.features = kEveryFeature;  // the film's own are set where its pipeline is chosen
    std::memcpy(launch.linkVisibility, _geometry.linkVisibility, sizeof(launch.linkVisibility));
}

bool OptixDevice::prepareInteractive(int width, int height, float scale)
{
    if (_denoiserFailed || !current())
        return false;
    // Until the pipeline is there, changes go to the film.
    std::string failure;
    if (!interactivePipeline(sceneMoves(*_scene), false, &failure))
        return false;
    int inputWidth = 0, inputHeight = 0;
    interactiveSize(width, height, scale, &inputWidth, &inputHeight);
    // At half the size or less the denoiser doubles it; the present program scales the rest.
    const bool upscale = scale <= 0.5f;
    if (_denoiser.matches(inputWidth, inputHeight, upscale))
        return true;
    std::string why;
    const auto begin = std::chrono::steady_clock::now();
    if (!_denoiser.create(_cuda.optix, inputWidth, inputHeight, upscale, &why))
    {
        report("no denoiser for interactive frames: " + why);
        _denoiserFailed = true;
        return false;
    }
    // A new denoiser has no frames before.
    _interactiveHistory = _reuseHistory = false;
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX %s denoiser for %dx%d made in %.3f s\n",
                     upscale ? "upscaling" : "temporal", inputWidth, inputHeight,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    return true;
}

bool OptixDevice::prepareCache(size_t samples, std::string* why)
{
    if (!_cacheParameters.ptr())
    {
        const std::vector<float> parameters = initialCacheParameters();
        const size_t bytes = parameters.size() * sizeof(float);
        if (!_cacheParameters.upload(parameters, why) || !_cacheGradients.reserve(bytes, why) ||
            !_cacheMoments.reserve(bytes * 2, why) ||
            !cudaOk(cuMemsetD32(_cacheGradients.ptr(), 0u, parameters.size()), "cuMemsetD32", why) ||
            !cudaOk(cuMemsetD32(_cacheMoments.ptr(), 0u, parameters.size() * 2), "cuMemsetD32", why))
            return false;
        _cacheStep = 0;
    }
    return _cacheSamples.reserve(samples * sizeof(UcrCacheSample), why);
}

// An interactive frame (kernel/integrator/interactive.h), denoised by OptiX's temporal denoiser and
// presented at the film's size; as Metal's (MetalDevice::renderInteractive).
bool OptixDevice::renderInteractive(const FrameRequest& request, std::string* why)
{
    const bool capture = request.interactiveCapture;
    // A capture shows the frame as it was traced, which needs no denoiser.
    if (!capture && !prepareInteractive(request.width, request.height, request.interactiveScale))
        return false;
    int inputWidth = 0, inputHeight = 0;
    interactiveSize(request.width, request.height, request.interactiveScale, &inputWidth, &inputHeight);
    const size_t traced = size_t(inputWidth) * size_t(inputHeight);
    const size_t pixels = size_t(_width) * size_t(_height);
    if (inputWidth != _inputWidth || inputHeight != _inputHeight)
    {
        _inputWidth = inputWidth;
        _inputHeight = inputHeight;
        _interactiveHistory = _reuseHistory = false;
    }
    const int layerWidth = TemporalDenoiser::layerSize(inputWidth), layerHeight = TemporalDenoiser::layerSize(inputHeight);
    if (capture)
    {
        // The layers the program writes, which a capture may have without a denoiser.
        const size_t layers = size_t(layerWidth) * size_t(layerHeight);
        if (!_denoiser.color.reserve(layers * 4 * sizeof(float), why) ||
            !_denoiser.albedo.reserve(layers * 4 * sizeof(float), why) ||
            !_denoiser.normal.reserve(layers * 3 * sizeof(float), why) ||
            !_denoiser.flow.reserve(layers * 2 * sizeof(float), why) ||
            !_denoiser.trust.reserve(layers * sizeof(float), why))
            return false;
    }
    if (!_interactiveDepth.reserve(traced * sizeof(float), why) ||
        !_interactivePrimId.reserve(traced * sizeof(int32_t), why) ||
        !_interactiveInstanceId.reserve(traced * sizeof(int32_t), why) ||
        !_interactiveElementId.reserve(traced * sizeof(int32_t), why) ||
        !_shown.reserve(pixels * sizeof(ucr_float4), why) ||
        (capture && !_capture.reserve(traced * sizeof(UcrInteractiveCapture), why)))
        return false;

    UcrOptixLaunch launch{};
    launch.frame = frameParams(request, _scene.get(), _counts);
    UcrFrameParams& params = launch.frame;
    interactiveParams(params, inputWidth, inputHeight);
    params.flags |= capture ? UCR_FRAME_CAPTURE : UCR_FRAME_PIXEL_JITTER;
    fillLaunch(launch);
    launch.scene.blueNoise = nullptr;

    // The frame before: the camera then, and the instances as they were.
    const size_t instanceBytes = size_t(_counts.instances) * sizeof(UcrInstanceGpu);
    const bool moved = _builtVersion != _previousSceneVersion;
    if (!_interactiveHistory)
    {
        std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
        _previousShadingVersion = _scene->shadingVersion;
    }
    if (!_interactiveHistory || !_previousInstances.ptr())
    {
        if (!_previousInstances.reserve(std::max<size_t>(instanceBytes, 16), why) ||
            (instanceBytes > 0 &&
             !cudaOk(cuMemcpyDtoD(_previousInstances.ptr(), _instanceTable.ptr(), instanceBytes), "cuMemcpyDtoD", why)))
            return false;
        _previousInstanceCount = _counts.instances;
        _previousSceneVersion = _builtVersion;
    }
    std::memcpy(params.previousWorldToClip, _previousWorldToClip, sizeof(_previousWorldToClip));
    params.previousInstanceCount = _previousInstanceCount;
    // After an edit the frames before it say less: little less where prims moved (their shadows and
    // reflections did too), much less where materials or lights changed.
    if (_scene->shadingVersion != _previousShadingVersion)
        params.reactive = 0.9f;
    else if (_interactiveHistory && moved)
        params.reactive = 0.3f;

    const bool reuse = request.interactiveReuse && samplesLights();
    if (reuse)
    {
        for (Buffer& r : _reservoirs)
            if (r.bytes() < traced * sizeof(UcrReservoir) || !_reuseHistory)
            {
                if (!r.reserve(traced * sizeof(UcrReservoir), why) ||
                    !cudaOk(cuMemsetD8(r.ptr(), 0, traced * sizeof(UcrReservoir)), "cuMemsetD8", why))
                    return false;
            }
        UcrReuseView& view = launch.scene.reuse;
        view.now = _reservoirs[0].as<UcrReservoir>();
        view.before = _reservoirs[1].as<const UcrReservoir>();
        view.previousInstances = _previousInstances.as<const UcrInstanceGpu>();
        // Samples name lights by their place in the scene, and their weights are for the lights as
        // they were.
        view.history = _reuseHistory && _interactiveHistory && _scene->shadingVersion == _previousShadingVersion;
        // Measured on Metal (docs/ARCHITECTURE.md §11.3): more of either costs time and brings little.
        view.candidates = 4;
        view.neighbours = 1;
        view.radius = 16.0f;
        view.countLimit = 20.0f;
    }

    const size_t cacheSamples = size_t(inputWidth / UCR_CACHE_BLOCK) * size_t(inputHeight / UCR_CACHE_BLOCK);
    const bool cache = request.interactiveCache && cacheSamples > 0 && prepareCache(cacheSamples, why);
    UcrOptixInteractive& frame = launch.interactive;
    if (cache)
    {
        UcrCacheFrame& c = frame.cache;
        c.parameters = _cacheParameters.as<float>();
        c.gradients = _cacheGradients.as<float>();
        c.moments = _cacheMoments.as<float>();
        c.samples = _cacheSamples.as<UcrCacheSample>();
        // The eye: where the rays of the near plane's middle start.
        const float* m = params.clipToWorld;
        const float w = -m[11] + m[15];
        for (int k = 0; k < 3; ++k)
            c.eye[k] = (-m[8 + k] + m[12 + k]) / w;
        c.step = _cacheStep;
        c.sampleCount = uint32_t(cacheSamples);
        c.use = _cacheStep >= 16;
        c.gridRate = 0.02f;
        c.networkRate = 0.003f;
        launch.scene.cache.parameters = c.parameters;
        launch.scene.cache.samples = c.samples;
        launch.scene.cache.eye = ucr_make_float3(c.eye[0], c.eye[1], c.eye[2]);
        launch.scene.cache.use = c.use;
        ++_cacheStep;
    }

    frame.layerWidth = uint32_t(layerWidth);
    frame.layerHeight = uint32_t(layerHeight);
    frame.color = _denoiser.color.as<ucr_float4>();
    frame.albedo = _denoiser.albedo.as<ucr_float4>();
    frame.normal = _denoiser.normal.as<float>();
    frame.flow = _denoiser.flow.as<float>();
    frame.trust = _denoiser.trust.as<float>();
    frame.depth = _interactiveDepth.as<float>();
    frame.primId = _interactivePrimId.as<int32_t>();
    frame.instanceId = _interactiveInstanceId.as<int32_t>();
    frame.elementId = _interactiveElementId.as<int32_t>();
    frame.capture = capture ? _capture.as<UcrInteractiveCapture>() : nullptr;
    frame.previousInstances = _previousInstances.as<const UcrInstanceGpu>();
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            frame.worldToView[r * 3 + c] = float(request.worldToView[r * 4 + c]);
    frame.shown = _shown.as<ucr_float4>();
    UcrFilm& film = launch.film;
    film.color = _color.as<ucr_float4>();
    film.depth = _depth.as<float>();
    film.primId = _primId.as<int32_t>();
    film.instanceId = _instanceId.as<int32_t>();
    film.elementId = _elementId.as<int32_t>();

    // Ready already unless this is a capture, which waits for it.
    const Pipeline* interactive = interactivePipeline(_moves, true, why);
    if (!interactive)
        return false;
    const Pipeline& pipeline = *interactive;
    const auto run = [&](Program program, unsigned w, unsigned h) {
        return cudaOk(cuMemcpyHtoD(_launch.ptr(), &launch, sizeof(launch)), "cuMemcpyHtoD", why) &&
               pipeline.launch(program, _launch.ptr(), sizeof(launch), w, h, why);
    };
    if (!run(kInteractive, unsigned(inputWidth), unsigned(inputHeight)))
        return false;
    if (cache && (!run(kCacheGradient, unsigned(cacheSamples), 1) || !run(kCacheUpdate, UCR_CACHE_PARAMETERS, 1)))
        return false;
    // A capture is shown as traced.
    if (capture)
    {
        frame.denoised = frame.color;
        frame.denoisedPitch = uint32_t(layerWidth);
        frame.denoisedWidth = uint32_t(inputWidth);
        frame.denoisedHeight = uint32_t(inputHeight);
    }
    else
    {
        if ((inputWidth < layerWidth || inputHeight < layerHeight) &&
            !run(kPad, unsigned(layerWidth), unsigned(layerHeight)))
            return false;
        if (!_denoiser.denoise(_interactiveHistory, why))
            return false;
        frame.denoised = _denoiser.output().as<const ucr_float4>();
        frame.denoisedPitch = uint32_t(layerWidth * _denoiser.scale());
        frame.denoisedWidth = uint32_t(inputWidth * _denoiser.scale());
        frame.denoisedHeight = uint32_t(inputHeight * _denoiser.scale());
    }
    if (!run(kPresent, unsigned(_width), unsigned(_height)) || !cudaOk(cuCtxSynchronize(), "the kernels", why))
        return false;

    if (reuse)
        std::swap(_reservoirs[0], _reservoirs[1]);
    _reuseHistory = reuse;
    _interactiveHistory = true;
    _previousShadingVersion = _scene->shadingVersion;
    std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
    if (moved)
    {
        if (!_previousInstances.reserve(std::max<size_t>(instanceBytes, 16), why) ||
            (instanceBytes > 0 &&
             !cudaOk(cuMemcpyDtoD(_previousInstances.ptr(), _instanceTable.ptr(), instanceBytes), "cuMemcpyDtoD", why)))
            return false;
        _previousInstanceCount = _counts.instances;
        _previousSceneVersion = _builtVersion;
    }
    _captureWidth = capture ? inputWidth : 0;
    _captureHeight = capture ? inputHeight : 0;
    _captureStale = capture;
    _colorStale = _idsStale = true;
    _activePixels = -1;
    return true;
}

InteractiveCaptureView OptixDevice::interactiveCapture() const
{
    if (_captureWidth == 0)
        return {};
    if (_captureStale)
    {
        _hostCapture.resize(size_t(_captureWidth) * size_t(_captureHeight));
        if (!current() || cuMemcpyDtoH(_hostCapture.data(), _capture.ptr(),
                                       _hostCapture.size() * sizeof(UcrInteractiveCapture)) != CUDA_SUCCESS)
            return {};
        _captureStale = false;
    }
    return {_captureWidth, _captureHeight, _hostCapture.data()};
}

bool OptixDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0 || !current())
        return false;
    std::string why;
    const auto fail = [&] {
        report(why);
        return false;
    };
    if (!buildScene(&why))
        return fail();
    if ((request.width != _width || request.height != _height) && !resizeFilm(request.width, request.height, &why))
        return fail();
    if (request.interactive)
    {
        if (renderInteractive(request, &why))
            return true;
        if (!why.empty())
            report(why);
        return false;
    }
    const size_t pixels = size_t(_width) * size_t(_height);

    UcrOptixLaunch launch{};
    launch.frame = frameParams(request, _scene.get(), _counts);
    const UcrFrameParams& params = launch.frame;

    UcrAovFrame& aovs = launch.aovs;
    aovs = aovFrame(request);
    const bool gathering = aovs.channelCount > 0u || aovs.cryptoLayers > 0u;
    if (!_aovFilm.reserve(pixels * aovs.channelCount * 4 * sizeof(float), &why) ||
        !_crypto.reserve(pixels * aovs.cryptoLayers * UCR_CRYPTO_SLOTS * sizeof(UcrCryptoSlot), &why))
        return fail();
    _aovCount = aovs.channelCount;
    _cryptoMask = aovs.cryptoMask;
    _cryptoLayers = aovs.cryptoLayers;
    aovs.film = aovs.channelCount ? _aovFilm.as<float>() : nullptr;
    aovs.crypto = aovs.cryptoLayers ? _crypto.as<UcrCryptoSlot>() : nullptr;
    aovs.cryptoIds = _cryptoIds.as<const uint32_t>();
    if (request.lpes)
    {
        if (request.lpes != _lpes)
        {
            if (!_lpeNext.upload(request.lpes->next, &why) || !_lpeAccept.upload(request.lpes->accept, &why))
                return fail();
            _lpes = request.lpes;
        }
        aovs.lpeNext = _lpeNext.as<const uint16_t>();
        aovs.lpeAccept = _lpeAccept.as<const uint32_t>();
    }
    launch.gathering = gathering ? 1u : 0u;

    fillLaunch(launch);
    UcrSceneView& scene = launch.scene;

    GuideStep step = GuideStep::None;
    if (request.pathGuiding)
    {
        const size_t cells = UCR_GUIDE_CELLS;
        if (!_guideKeys.reserve(cells * sizeof(uint32_t), &why) ||
            !_guideTrain.reserve(cells * UCR_GUIDE_STATS * sizeof(float), &why) ||
            !_guideCounts.reserve(cells * 2 * sizeof(float), &why) ||
            !_guideModel.reserve(cells * UCR_GUIDE_MODEL * sizeof(float), &why))
            return fail();
        scene.guide.keys = _guideKeys.as<uint32_t>();
        scene.guide.train = _guideTrain.as<float>();
        scene.guide.counts = _guideCounts.as<float>();
        scene.guide.model = _guideModel.as<const float>();
        step = guideStep(params);
    }

    if (request.fireflyReweight && !_cascades.reserve(pixels * UCR_FIREFLY_CASCADES * sizeof(ucr_float4), &why))
        return fail();
    UcrFilm& film = launch.film;
    film.accum = _accum.as<ucr_float4>();
    film.accumHalf = _accumHalf.as<ucr_float4>();
    film.color = _color.as<ucr_float4>();
    film.depth = _depth.as<float>();
    film.primId = _primId.as<int32_t>();
    film.instanceId = _instanceId.as<int32_t>();
    film.elementId = _elementId.as<int32_t>();
    film.pixelCount = _pixelCount.as<uint32_t>();
    film.cascades = request.fireflyReweight ? _cascades.as<ucr_float4>() : nullptr;

    launch.below = _below.as<uint8_t>();
    launch.active = _counters.as<uint32_t>();
    // The film's first samples fade in over the last interactive frame (Hydra's renderPass says how
    // many); pixels that stopped sampling are not written again by the path tracer, so the fade is
    // one pass more than it needs, at the film's full share.
    const bool blending = _interactiveHistory && _shown.bytes() >= pixels * sizeof(ucr_float4) &&
                          request.blendSamples > 0u && launch.frame.sampleIndex < request.blendSamples;
    if (blending)
    {
        launch.frame.blend = std::min(1.0f, float(launch.frame.sampleIndex + launch.frame.samplesPerPixel) /
                                                float(request.blendSamples));
        launch.interactive.shown = _shown.as<ucr_float4>();
    }
    // The pipeline for what this scene and frame use, once it is there; before, and where there is
    // none, the one for every scene, whose kernels read that they are to do everything.
    // The fast BSDF is in kernels that are compiled here, and in no others. It is told whether
    // the scene has thin walls, and has no lobes for them where it has none.
    const uint32_t fastBsdf = request.fastBsdf && _compiler
                                  ? UCR_FEATURE_FAST_BSDF | (_thinWalled ? UCR_FEATURE_THIN_WALLED : 0u)
                                  : 0u;
    const uint32_t features = _sceneFeatures | (request.pathGuiding ? UCR_FEATURE_GUIDING : 0u) |
                              (gathering ? UCR_FEATURE_AOVS : 0u) | fastBsdf;
    const Variant* own = variant(features, _moves, false);
    // And the one that reorders threads, where there can be one: it renders when it is asked for,
    // or once it has been timed against the other and is the faster (Reorder). A debug view is
    // not what the film costs, and is not timed.
    int timing = -1;
    if (own && own->features == features && _compiler && reordering() != Reorder::Never)
    {
        const Variant* reorders = variant(features, _moves, true);
        if (reorders && reorders->features == features)
        {
            bool counted = false;
            if (reordering() == Reorder::Always)
                own = reorders;
            else if (params.debugView != UCR_DEBUG_VIEW_NONE)
                own = _timing.chosen == 1 && _timing.scene == _builtVersion ? reorders : own;
            else if (timedPipeline(features, &counted) == 1)
                own = reorders;
            if (reordering() == Reorder::Timed && params.debugView == UCR_DEBUG_VIEW_NONE && _timing.chosen < 0)
                timing = own == reorders ? 1 : 0;
        }
    }
    launch.features = own ? own->features : kEveryFeature;
    if (!cudaOk(cuMemcpyHtoD(_launch.ptr(), &launch, sizeof(launch)), "cuMemcpyHtoD", &why))
        return fail();

    const Pipeline& pipeline = own ? *own->pipeline : _moves ? *_moving : *_still;
    const unsigned width = unsigned(_width), height = unsigned(_height);
    const auto run = [&](Program program, unsigned w, unsigned h) {
        return pipeline.launch(program, _launch.ptr(), sizeof(launch), w, h, &why);
    };
    if (step != GuideStep::None && !run(step == GuideStep::Clear ? kGuideClear : kGuideBuild, UCR_GUIDE_CELLS, 1))
        return fail();
    // A launch that is timed is waited for, and so is what came before it.
    if (timing >= 0 && !cudaOk(cuCtxSynchronize(), "the kernels", &why))
        return fail();
    const auto launched = std::chrono::steady_clock::now();
    if (!run(kFilmPixel, width, height))
        return fail();
    if (timing >= 0)
    {
        if (!cudaOk(cuCtxSynchronize(), "the kernels", &why))
            return fail();
        timed(timing, std::chrono::duration<double>(std::chrono::steady_clock::now() - launched).count(),
              params.samplesPerPixel);
    }
    if (blending ? !run(kBlend, width, height)
                 : request.fireflyReweight && params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT &&
                       !run(kReweight, width, height))
        return fail();
    if (checksNoise(params))
    {
        uint32_t active = 0;
        if (!cudaOk(cuMemsetD32(_counters.ptr(), 0u, 2), "cuMemsetD32", &why) || !run(kAdaptiveError, width, height) ||
            !run(kAdaptiveStop, width, height) ||
            !cudaOk(cuMemcpyDtoH(&active, _counters.ptr(), sizeof(active)), "cuMemcpyDtoH", &why))
            return fail();
        _activePixels = int64_t(active);
    }
    else if (params.sampleIndex == 0)
        _activePixels = params.noiseThreshold > 0.0f ? int64_t(pixels) : -1;
    if (!cudaOk(cuCtxSynchronize(), "the kernels", &why))
        return fail();
    _colorStale = true;
    if (params.sampleIndex == 0)
        _idsStale = true;
    return true;
}

bool OptixDevice::download(std::string* why) const
{
    const size_t pixels = size_t(_width) * size_t(_height);
    if (pixels == 0 || (!_colorStale && !_idsStale))
        return true;
    if (!current())
    {
        *why = "the GPU's CUDA context cannot be made current";
        return false;
    }
    const auto copy = [&](void* to, const Buffer& from, size_t bytes) {
        return bytes == 0 || cudaOk(cuMemcpyDtoH(to, from.ptr(), bytes), "cuMemcpyDtoH", why);
    };
    if (_colorStale)
    {
        _hostAovs.resize(pixels * _aovCount * 4);
        _hostCrypto.resize(pixels * _cryptoLayers * UCR_CRYPTO_SLOTS);
        if (!copy(_hostColor.data(), _color, pixels * sizeof(ucr_float4)) ||
            !copy(_hostPixelCount.data(), _pixelCount, pixels * sizeof(uint32_t)) ||
            !copy(_hostAovs.data(), _aovFilm, _hostAovs.size() * sizeof(float)) ||
            !copy(_hostCrypto.data(), _crypto, _hostCrypto.size() * sizeof(UcrCryptoSlot)))
            return false;
        _colorStale = false;
    }
    if (_idsStale)
    {
        if (!copy(_hostDepth.data(), _depth, pixels * sizeof(float)) ||
            !copy(_hostPrimId.data(), _primId, pixels * sizeof(int32_t)) ||
            !copy(_hostInstanceId.data(), _instanceId, pixels * sizeof(int32_t)) ||
            !copy(_hostElementId.data(), _elementId, pixels * sizeof(int32_t)))
            return false;
        _idsStale = false;
    }
    return true;
}

FilmView OptixDevice::film() const
{
    static_assert(sizeof(ucr_float4) == 4 * sizeof(float), "colours are four floats");
    std::string why;
    if (!download(&why))
        report(why);
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.color = _hostColor.empty() ? nullptr : &_hostColor[0].x;
    view.depth = _hostDepth.data();
    view.primId = _hostPrimId.data();
    view.instanceId = _hostInstanceId.data();
    view.elementId = _hostElementId.data();
    view.pixelCount = _hostPixelCount.data();
    view.aovs = _aovCount > 0 ? _hostAovs.data() : nullptr;
    view.aovCount = _aovCount;
    view.crypto = _cryptoMask ? _hostCrypto.data() : nullptr;
    view.cryptoMask = _cryptoMask;
    return view;
}

}  // namespace

std::unique_ptr<Device> createOptixDevice(const DeviceOptions& options, std::string* why)
{
    auto device = std::make_unique<OptixDevice>();
    std::string reason;
    if (!device->start(options, &reason))
    {
        if (why)
            *why = reason;
        return nullptr;
    }
    return device;
}

}  // namespace ucr
