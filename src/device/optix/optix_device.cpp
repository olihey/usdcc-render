#include "device/optix/optix_device.h"

#include "core/blue_noise.h"
#include "device/optix/kernel_compiler.h"
#include "device/optix/launch.h"
#include "device/optix/material_programs.h"
#include "device/scene_tables.h"

// OptiX's headers after the kernels': they bring windows.h.
#include "device/optix/optix_accel.h"
#include "device/optix/optix_common.h"
#include "device/optix/optix_interactive.h"
#include "device/optix/optix_pipeline.h"
#include "device/optix/texture_array.h"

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
#include <list>
#include <map>
#include <mutex>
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
// UCR_OPTIX_MATERIALS=0: the scene's own kernels interpret its materials' programs, as those for every
// scene do, and have no code for each.
bool compiledMaterials()
{
    static const bool on = [] {
        const char* value = std::getenv("UCR_OPTIX_MATERIALS");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return on;
}
// UCR_OPTIX_CLOSURES=called or inlined: how the scene's own kernels have the closures of its large kinds of
// material, instead of as bsdfKindsCalled would.
bool closuresCalled(uint64_t kinds)
{
    static const int forced = [] {
        const char* value = std::getenv("UCR_OPTIX_CLOSURES");
        return !value ? -1 : std::strcmp(value, "called") == 0 ? 1 : std::strcmp(value, "inlined") == 0 ? 0 : -1;
    }();
    return forced < 0 ? bsdfKindsCalled(kinds) : forced == 1;
}
// The most samples one render() is asked for.
constexpr uint32_t kMostSamples = 256;
// And the most of them in one launch, which a thread each traces (UcrOptixLaunch::together). A launch ends
// when its longest path does, with most of the GPU idle by then, so fewer of them take less time: a sample
// takes a tenth to a fifth less, most of it with four; with 32 less than 1% better than with 16. A loop over
// the samples in each thread is another thing, and was slower (docs/PERFORMANCE_PLAN.md, phase 6). They are
// kept until they are added up, which may take kTogetherBytes, and a launch is to last no longer than
// kLaunchSeconds: the desktop waits for it.
// UCR_OPTIX_LAUNCH_SAMPLES: this many wherever a launch can have several; 1 is one launch a sample.
constexpr uint32_t kLaunchSamples = 16;
constexpr size_t kTogetherBytes = size_t(512) << 20;
constexpr double kLaunchSeconds = 0.1;
uint32_t forcedLaunchSamples()
{
    static const uint32_t forced = [] {
        const char* value = std::getenv("UCR_OPTIX_LAUNCH_SAMPLES");
        return value ? uint32_t(std::clamp(std::atoi(value), 0, 64)) : 0u;
    }();
    return forced;
}
// FilmView::pixelCount among the parts of the film that have changed (FilmParts).
constexpr uint32_t kStaleCounts = 1u << 31;
// As many of those pipelines are kept, the ones last used: a scene has two where both are timed.
constexpr size_t kVariants = 12;

// Kernels compiled for a scene can reorder threads after each ray of a path, by its material
// (kernels.cu), which makes one scene half again as fast and another half as fast, and nothing a
// scene is known by says which. So the device has both kinds and times them on the film's own
// samples, which are the same from either: each renders a launch that is not counted, then they
// take turns, one, the other, the other, the one, so that samples getting cheaper or dearer as the
// film goes on count for neither. When each has rendered for kTimedSeconds, or kTimedRounds such
// rounds are over, the faster renders the rest; reordering has to be faster by kTimedGain, since
// two timings of one pipeline differ by about as much.
// A GPU that had nothing to do, as while the kernels were compiled, starts at a tenth of its speed and with
// other bottlenecks: the wrong one of the two was the faster then. So nothing counts before it has rendered
// for kWarmSeconds, nor what came before a round that took less than kSettled of the ones until then.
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
constexpr double kWarmSeconds = 0.25;
constexpr double kSettled = 0.8;
// What the pipelines for every scene have bound: kernels that only read at each branch that every
// feature is there are half again as slow as kernels that are told when they are compiled.
const uint64_t kEveryFeature = ~uint64_t(0);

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

// A texture on the GPU, kept while the scenes use it. The texels it was copied from are kept too, so
// that their address is not another's while this is.
struct TexelImage
{
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    TextureArray array;
};

// A volume's memory, copied whole like a mesh's.
struct VolumeMemory
{
    std::shared_ptr<const VolumeDesc> desc;
    Buffer block;
};

// A launch's parameters among those of others, and its counter of the pixels still sampling.
struct alignas(256) LaunchRecord
{
    static constexpr uint32_t kNoCheck = ~0u;
    UcrOptixLaunch launch;
    uint32_t check = kNoCheck;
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
    uint32_t samplesAtOnce() const override { return kMostSamples; }
    uint32_t samplesRendered() const override { return _samplesRendered; }
    FilmView film(uint32_t parts) const override;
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
    bool download(uint32_t parts, std::string* why) const;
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
    struct Uses
    {
        uint64_t features = 0;
        uint64_t kinds = 0;         // of materials, for the fast BSDF (bsdfKinds); 0 without it
        bool called = false;        // the large ones' closures are (closuresCalled)
        MaterialPrograms programs;  // of materials, compiled; none without a compiler
        bool operator==(const Uses& other) const
        {
            return features == other.features && kinds == other.kinds && called == other.called &&
                   programs == other.programs;
        }
    };
    struct Variant
    {
        Uses uses;
        bool moving = false;
        bool reorder = false;
        std::unique_ptr<Pipeline> pipeline;  // none: it could not be made, and is not tried again
        uint64_t used = 0;
    };
    // The pipeline for what is used: the one for exactly that when it is there, else the
    // one there with the fewest features beyond it, else none, which leaves the pipeline for every scene.
    // Has the one for exactly that made. What it returns stays where it is when it is asked again.
    const Variant* variant(const Uses& uses, bool moving, bool reorder);
    void makeVariant(const Uses& uses, bool moving, bool reorder);
    uint64_t _sceneFeatures = 0;  // of the scene built, as the Metal device has them and more
    uint64_t _materialKinds = 0;  // and the kinds of its materials (bsdfKinds)
    bool _closuresCalled = false;
    MaterialPrograms _materialPrograms;  // and their programs
    // The materials as the table has them, and the programs their numbers are of: those of the
    // pipeline that rendered last.
    std::vector<UcrMaterialGpu> _materials;
    MaterialPrograms _numbered;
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
        Uses uses;
        bool moving = false;
        int width = 0, height = 0;
        int launches = 0;        // before the GPU was warm: at most the first of each
        double warm = 0.0;       // seconds rendered until it was
        int turns = 0;           // of the round of four that is under way
        double turn[2] = {};     // and its seconds: without reordering, with it
        int rounds = 0;          // counted
        double seconds[2] = {};  // and their seconds
        int chosen = -1;         // 0 or 1 once it is known
        int first = 0;           // the one that begins: what was chosen before
    } _timing;
    // Which of the two renders the launch to come, and whether the launch is counted.
    int timedPipeline(const Uses& uses, bool* counted);
    void timed(int which, bool counted, double seconds);
    // How many samples a launch of the film may have at the most, with the memory for them.
    uint32_t launchSamples(size_t pixels);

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
    Buffer _textureTable;
    uint32_t _textureCount = 0;
    Buffer _blueNoise;
    std::shared_ptr<const LpeSet> _lpes;
    Buffer _lpeNext, _lpeAccept;

    int _width = 0;
    int _height = 0;
    Buffer _accum, _accumHalf, _color, _depth, _primId, _instanceId, _elementId, _pixelCount, _below, _counters,
        _cascades, _aovFilm, _crypto, _launch, _together;
    double _sampleSeconds = 0.0;  // what a sample of the last render() took; 0 before there was one
    Buffer _guideKeys, _guideTrain, _guideCounts, _guideModel;
    uint32_t _aovCount = 0;
    uint32_t _cryptoMask = 0;
    uint32_t _cryptoLayers = 0;
    int64_t _activePixels = -1;

    uint32_t _samplesRendered = 0;

    // What film() hands out: the parts of the GPU's film (FilmParts), copied when they have changed
    // since. Hydra's buffers may be read from any thread.
    mutable std::mutex _filmMutex;
    mutable uint32_t _stale = 0;
    mutable HostMemory _hostColor, _hostDepth, _hostPrimId, _hostInstanceId, _hostElementId, _hostPixelCount, _hostAovs,
        _hostCrypto;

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
            else if (result.pipeline->create(_cuda.optix, _interactiveKernels, moving, true, true, &result.why) &&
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

const OptixDevice::Variant* OptixDevice::variant(const Uses& uses, bool moving, bool reorder)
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
            known = known || made.uses == uses;
            const uint64_t features = made.uses.features;
            // With AOVs or without is no feature beyond: the kernels do not ask whether the frame has them.
            if (made.pipeline && (features & uses.features) == uses.features &&
                ((features ^ uses.features) & UCR_FEATURE_AOVS) == 0u && bsdfKindsCover(made.uses.kinds, uses.kinds) &&
                programsCover(made.uses.programs, uses.programs) &&
                (made.uses == uses || !best ||
                 (!(best->uses == uses) &&
                  std::bitset<64>(features).count() < std::bitset<64>(best->uses.features).count())))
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
            makeVariant(uses, moving, reorder);
            if (wait)
                continue;
        }
        if (best)
            best->used = ++_variantUses;
        return best;
    }
}

void OptixDevice::makeVariant(const Uses& uses, bool moving, bool reorder)
{
    _making = Variant{};
    _making.uses = uses;
    _making.moving = moving;
    _making.reorder = reorder;
    _pendingVariant = std::async(std::launch::async, [this, uses, moving, reorder] {
        const uint64_t features = uses.features;
        const bool curves = (features & UCR_FEATURE_CURVES) != 0u;
        Made result;
        const auto begin = std::chrono::steady_clock::now();
        const auto since = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        };
        std::vector<char> kernels;
        bool cached = false;
        std::string why;
        const bool compiled = _compiler && _compiler->compile(features, uses.kinds, uses.called, uses.programs.source(),
                                                              reorder, &kernels, &cached, &why);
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
        bool own = compiled && pipeline->create(_cuda.optix, kernels, moving, curves, false, &why);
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
            ir = pipeline->create(_cuda.optix, _boundKernels, moving, curves, false, &why, &features);
            if (!ir)
                report("no pipeline of the OptiX-IR kernels, the PTX ones are bound instead: " + why);
        }
        if (!own && !ir)
        {
            pipeline = std::make_unique<Pipeline>();
            if (!pipeline->create(_cuda.optix, _kernels, moving, curves, false, &result.why, &features))
                return result;
        }
        result.pipeline = std::move(pipeline);
        if (verbose())
            std::fprintf(stderr,
                         "usdcc-render: OptiX pipeline for features 0x%llx, materials 0x%llx%s, "
                         "%zu material programs%s made in %.2f s, its kernels %s in %.2f s of it\n",
                         static_cast<unsigned long long>(features), static_cast<unsigned long long>(uses.kinds),
                         uses.called ? " called" : "", uses.programs.bodies.size(),
                         reorder ? " that reorders threads" : "", since(),
                         ir ? "bound, OptiX-IR" : !own ? "bound" : cached ? "from the cache" : "compiled",
                         compileSeconds);
        return result;
    });
}

int OptixDevice::timedPipeline(const Uses& uses, bool* counted)
{
    Timing& t = _timing;
    if (t.scene != _builtVersion || !(t.uses == uses) || t.moving != _moves || t.width != _width ||
        t.height != _height)
    {
        const int first = t.chosen >= 0 ? t.chosen : t.first;
        t = Timing{};
        t.scene = _builtVersion;
        t.uses = uses;
        t.moving = _moves;
        t.width = _width;
        t.height = _height;
        t.first = first;
    }
    *counted = false;
    if (t.chosen >= 0)
        return t.chosen;
    // One launch of each that is not counted: a pipeline's first takes longer, and so does a
    // film's. Then those that warm the GPU, then rounds of four.
    if (t.launches < 2)
        return t.launches == 0 ? t.first : 1 - t.first;
    if (t.warm < kWarmSeconds)
        return t.first;
    *counted = true;
    return t.turns == 0 || t.turns == 3 ? t.first : 1 - t.first;
}

void OptixDevice::timed(int which, bool counted, double seconds)
{
    Timing& t = _timing;
    if (!counted)
    {
        t.launches = std::min(t.launches + 1, 2);
        t.warm += seconds;
        return;
    }
    t.turn[which] += seconds;
    if (++t.turns < 4)
        return;
    const double before = t.seconds[0] + t.seconds[1];
    if (t.rounds > 0 && t.turn[0] + t.turn[1] < kSettled * before / t.rounds)
    {
        t.rounds = 0;
        t.seconds[0] = t.seconds[1] = 0.0;
    }
    for (int i = 0; i < 2; ++i)
    {
        t.seconds[i] += t.turn[i];
        t.turn[i] = 0.0;
    }
    t.turns = 0;
    ++t.rounds;
    if (t.rounds < kTimedRounds && std::min(t.seconds[0], t.seconds[1]) < kTimedSeconds)
        return;
    // Two launches of each a round, of a sample each.
    const double without = t.seconds[0] / (2 * t.rounds), with = t.seconds[1] / (2 * t.rounds);
    t.chosen = with < kTimedGain * without ? 1 : 0;
    if (verbose())
        std::fprintf(stderr,
                     "usdcc-render: OptiX threads are %s: a sample takes %.3f ms with reordering and %.3f ms without\n",
                     t.chosen ? "reordered" : "not reordered", with * 1000.0, without * 1000.0);
}

uint32_t OptixDevice::launchSamples(size_t pixels)
{
    const size_t image = pixels * sizeof(ucr_float4);
    size_t samples = forcedLaunchSamples();
    if (samples == 0)
        // Nothing is known of a first sample.
        samples = _sampleSeconds > 0.0
                      ? std::min<size_t>(kLaunchSamples, size_t(std::min(kLaunchSeconds / _sampleSeconds, 64.0)))
                      : 1;
    samples = std::max<size_t>(std::min(samples, kTogetherBytes / image), 1);
    std::string why;
    // Without the memory it is a launch a sample.
    return samples > 1 && _together.reserve(image * samples, &why) ? uint32_t(samples) : 1u;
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
    // The kernels and the compiler are read and looked for while CUDA and OptiX start. By a thread that
    // touches nothing of the device, which may be given up meanwhile.
    struct Files
    {
        std::vector<char> kernels, interactive, bound;
        std::unique_ptr<KernelCompiler> compiler;
        std::string missing = "UCR_OPTIX_COMPILER=0";
    };
    std::future<Files> reading;
    if (!options.kernelDirectory.empty())
        reading = std::async(std::launch::async, [folder = options.kernelDirectory] {
            const auto read = [&](const char* name) {
                std::ifstream file(folder + "/" + name, std::ios::binary | std::ios::ate);
                std::vector<char> bytes(file ? size_t(file.tellg()) : 0);
                file.seekg(0);
                if (!file.read(bytes.data(), std::streamsize(bytes.size())))
                    bytes.clear();
                return bytes;
            };
            Files files;
            files.kernels = read(kKernelFile);
            files.interactive = read(kInteractiveFile);
            if (specialise() == Specialise::Off)
                return files;
            // UCR_OPTIX_COMPILER=0: no kernels are compiled here, as on a machine without a compiler.
            const char* compiler = std::getenv("UCR_OPTIX_COMPILER");
            auto found = std::make_unique<KernelCompiler>();
            if (!(compiler && std::strcmp(compiler, "0") == 0) && found->find(folder, &files.missing))
                files.compiler = std::move(found);
            // UCR_OPTIX_IR=0: the PTX kernels are the ones bound, as where the OptiX-IR ones are not there.
            const char* ir = std::getenv("UCR_OPTIX_IR");
            if (!(ir && std::strcmp(ir, "0") == 0))
                files.bound = read(kBoundKernelFile);
            return files;
        });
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
    Files files = reading.get();
    _kernels = std::move(files.kernels);
    // Those of interactive frames are made when they are first wanted; without them there are none.
    _interactiveKernels = std::move(files.interactive);
    _boundKernels = std::move(files.bound);
    _compiler = std::move(files.compiler);
    if (_kernels.empty())
    {
        *why = "the kernels are not in " + options.kernelDirectory + "/" + kKernelFile;
        return false;
    }
    const auto begin = std::chrono::steady_clock::now();
    _still = std::make_unique<Pipeline>();
    if (!_still->create(_cuda.optix, _kernels, false, true, false, why, &kEveryFeature))
        return false;
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX pipeline made in %.2f s; started in %.2f s, CUDA %.2f s of it\n",
                     since(begin), since(started), cudaSeconds);
    if (specialise() != Specialise::Off && verbose())
        std::fprintf(stderr, "usdcc-render: OptiX kernels for a scene's features are %s%s\n",
                     _compiler ? "compiled here" : ("bound, not compiled: " + files.missing).c_str(),
                     _boundKernels.empty() ? "" : "; OptiX-IR is what they are bound in");

    if (!_blueNoise.upload(sobolBlueNoiseTable(), kSobolBlueNoiseWords * sizeof(uint32_t), why) ||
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
        if (!pipeline->create(_cuda.optix, _kernels, true, true, false, why, &kEveryFeature))
            return false;
        _moving = std::move(pipeline);
    }

    std::vector<UcrMaterialGpu> materials = materialTable(scene);
    _materialKinds = bsdfKinds(materials);
    _closuresCalled = closuresCalled(_materialKinds);
    _materialPrograms = _compiler && compiledMaterials()
                            ? materialPrograms(materials, scene.materialCode, _closuresCalled)
                            : MaterialPrograms{};
    numberPrograms(_materialPrograms, scene.materialCode, &materials);
    _numbered = _materialPrograms;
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
    _counts.nested = sceneHasPriorities(scene);
    _counts.solids = solidExtent(scene, materials);
    _moves = moves;
    // What the scene uses, as the Metal device has it (metal_device.mm).
    _sceneFeatures = 0;
    for (const UcrMaterialGpu& m : materials)
    {
        _sceneFeatures |= (m.flags >> UCR_MATERIAL_FEATURE_SHIFT) & UCR_FEATURE_MATERIAL_ALL;
        if ((m.flags & UCR_MATERIAL_HAS_THIN_FILM) != 0u)
            _sceneFeatures |= UCR_FEATURE_WAVELENGTHS;
        if ((m.flags & UCR_MATERIAL_HAIR) != 0u)
            _sceneFeatures |= UCR_FEATURE_HAIR;
        if ((m.flags & UCR_MATERIAL_HAS_MEDIUM) != 0u)
            _sceneFeatures |= UCR_FEATURE_MEDIUM;
        if ((m.flags & UCR_MATERIAL_COMPOSITE) != 0u)
            _sceneFeatures |= UCR_FEATURE_COMPOSITES;
        if (m.codeCount > 0u)
            _sceneFeatures |= UCR_FEATURE_MATERIAL_CODE;
    }
    if ((_sceneFeatures & UCR_FEATURE_DISPERSION) != 0u)
        _sceneFeatures |= UCR_FEATURE_WAVELENGTHS;
    if (_counts.cutouts)
        _sceneFeatures |= UCR_FEATURE_CUTOUTS;
    if (_counts.nested)
        _sceneFeatures |= UCR_FEATURE_NESTED;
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
        // A texture on a light is in the kernels with the shaping.
        if ((l.flags & (UCR_LIGHT_SHAPED | UCR_LIGHT_TEXTURED)) != 0u)
            _sceneFeatures |= UCR_FEATURE_LIGHT_SHAPING;
        // Shadow controls are in the kernels with the links.
        if (l.lightLinkMask != UCR_LINK_ALL || l.shadowLinkMask != UCR_LINK_ALL ||
            (l.flags & UCR_LIGHT_SHADOW_CONTROLS) != 0u)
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
    if (hasLightChoice(scene))
        _sceneFeatures |= UCR_FEATURE_LIGHT_CHOICE;
    if (scene.emitters.size() >= UCR_LIGHTS_WEIGHED_FROM && scene.emitters.size() <= UCR_LIGHTS_WEIGHED_IN_TURN)
        _sceneFeatures |= UCR_FEATURE_FEW_EMITTERS;
    if (scene.sampledLightCount - scene.infiniteLightCount > UCR_LIGHTS_TESTED_IN_TURN)
        _sceneFeatures |= UCR_FEATURE_LIGHT_WALK;
    const auto isMatte = [](const auto& inst) { return inst.matte; };
    if (scene.hidesFromCamera || std::any_of(scene.instances.begin(), scene.instances.end(), isMatte) ||
        std::any_of(scene.volumeInstances.begin(), scene.volumeInstances.end(), isMatte))
        _sceneFeatures |= UCR_FEATURE_LIGHT_LINKS;
    _materials = std::move(materials);
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX scene features 0x%llx\n",
                     static_cast<unsigned long long>(_sceneFeatures));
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
    // One array for each texture that is there more than once.
    std::vector<const TextureImage*> images;
    const std::vector<UcrTextureGpu> table = textureTable(scene, &images);
    std::vector<UcrTextureOptix> entries(table.size(), UcrTextureOptix{});
    std::map<const std::vector<uint8_t>*, std::shared_ptr<TexelImage>> kept;
    for (size_t i = 0; i < table.size(); ++i)
    {
        entries[i].flags = table[i].flags;
        entries[i].udimFirst = table[i].udimFirst;
        entries[i].udimCount = table[i].udimCount;
        const std::shared_ptr<const std::vector<uint8_t>> pixels = images[i] ? images[i]->pixels() : nullptr;
        if (!pixels)
            continue;
        std::shared_ptr<TexelImage>& texels = kept[pixels.get()];
        if (!texels)
        {
            if (const auto found = _texels.find(pixels.get()); found != _texels.end())
                texels = found->second;
            else
            {
                texels = std::make_shared<TexelImage>();
                texels->pixels = pixels;
                if (!texels->array.create(*images[i], *pixels, why))
                    return false;
            }
        }
        texels->array.describe(&entries[i]);
        entries[i].flags = UCR_TEXTURE_LOADED;
    }
    _texels = std::move(kept);
    _textureCount = uint32_t(entries.size());
    return _textureTable.upload(entries, why);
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
    _stale = kFilmAll | kStaleCounts;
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
    launch.textures.table = _textureTable.as<const UcrTextureOptix>();
    launch.textures.count = _textureCount;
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
    _stale = kFilmAll | kStaleCounts;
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
    const std::lock_guard<std::mutex> lock(_filmMutex);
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
    // The film's first samples fade in over the last interactive frame (Hydra's renderPass says how
    // many); pixels that stopped sampling are not written again by the path tracer, so the fade is
    // one pass more than it needs, at the film's full share.
    const bool blending = _interactiveHistory && _shown.bytes() >= pixels * sizeof(ucr_float4) &&
                          request.blendSamples > 0u && params.sampleIndex < request.blendSamples;
    if (blending)
    {
        launch.frame.blend = std::min(1.0f, float(params.sampleIndex + params.samplesPerPixel) /
                                                float(request.blendSamples));
        launch.interactive.shown = _shown.as<ucr_float4>();
    }
    // The pipeline for what this scene and frame use, once it is there; before, and where there is
    // none, the one for every scene, whose kernels read that they are to do everything.
    // The fast BSDF is in kernels that are compiled here, and in no others: for the kinds of the
    // scene's materials.
    const bool fastBsdf = request.fastBsdf && _compiler;
    const bool lens = params.lensNear[0] != 0.0f || params.lensFar[0] != 0.0f;  // ucr_has_lens
    Uses uses;
    uses.kinds = fastBsdf ? _materialKinds : 0u;
    uses.called = _closuresCalled;
    uses.programs = _materialPrograms;
    uses.features = _sceneFeatures | (request.pathGuiding ? UCR_FEATURE_GUIDING : 0u) |
                    (gathering ? UCR_FEATURE_AOVS : 0u) | (lens ? UCR_FEATURE_LENS : 0u) |
                    (fastBsdf ? UCR_FEATURE_FAST_BSDF : 0u);
    // A debug view is rendered by the pipeline for every scene: the others have no code for it.
    const Variant* own = params.debugView == UCR_DEBUG_VIEW_NONE ? variant(uses, _moves, false) : nullptr;
    // And the one that reorders threads, where there can be one: it renders when it is asked for,
    // or once it has been timed against the other and is the faster (Reorder).
    const Variant* reorders = own && own->uses == uses && _compiler && reordering() != Reorder::Never
                                  ? variant(uses, _moves, true)
                                  : nullptr;
    if (reorders && !(reorders->uses == uses))
        reorders = nullptr;
    // Which one renders the next launch, and as which of the two it is timed; -1 when it is not.
    const auto choose = [&](int* timing, bool* counted) {
        *timing = -1;
        *counted = false;
        if (!reorders)
            return own;
        if (reordering() == Reorder::Always)
            return reorders;
        const int which = timedPipeline(uses, counted);
        *timing = _timing.chosen < 0 ? which : -1;
        return which == 1 ? reorders : own;
    };
    launch.features = own ? own->uses.features : kEveryFeature;
    if (own && !own->uses.programs.bodies.empty() && !(own->uses.programs == _numbered))
    {
        // The kernels of a scene like this one, whose functions have other numbers.
        numberPrograms(own->uses.programs, _scene->materialCode, &_materials);
        if (!_materialTable.upload(_materials, &why))
            return fail();
        _numbered = own->uses.programs;
    }

    // Several samples a launch where only the film's colour gathers them. While two pipelines are being
    // timed a launch is one sample, so that all the launches compared are alike.
    bool counts = false;
    const bool comparing = reorders && reordering() == Reorder::Timed &&
                           (timedPipeline(uses, &counts), _timing.chosen < 0);
    const bool severalFit = !gathering && !request.pathGuiding && !request.fireflyReweight &&
                            params.debugView == UCR_DEBUG_VIEW_NONE && !comparing;
    const uint32_t most = severalFit && params.samplesPerPixel > 1u ? launchSamples(pixels) : 1u;

    // The launches, each with its own parameters: all are handed to the GPU at once and waited for
    // together. Each look through the film for noise has a counter of its own, so that nothing has to
    // be read back in between, and ends a launch, as pixels stop there.
    std::vector<LaunchRecord> launches;
    uint32_t checks = 0;
    for (uint32_t done = 0; done < params.samplesPerPixel;)
    {
        UcrFrameParams frame = params;
        frame.samplesPerPixel = 1;
        uint32_t run = 0;  // to the next look, or to the end
        bool looks = false;
        while (!looks && done + run < params.samplesPerPixel)
        {
            frame.sampleIndex = params.sampleIndex + done + run++;
            looks = checksNoise(frame);
        }
        // In as few launches as they fit in, all of about the same size.
        for (uint32_t parts = (run + most - 1) / most; parts > 0; --parts)
        {
            const uint32_t samples = (run + parts - 1) / parts;
            LaunchRecord& record = launches.emplace_back();
            std::memcpy(&record.launch, &launch, sizeof(launch));
            record.launch.frame.sampleIndex = params.sampleIndex + done;
            record.launch.frame.samplesPerPixel = 1;
            record.launch.samples = samples;
            record.launch.together = samples > 1 ? _together.as<ucr_float4>() : nullptr;
            done += samples;
            run -= samples;
        }
        if (looks)
            launches.back().check = checks++;
    }
    // The centre of an open lens comes first, a launch of its own (kernel/film/film.h).
    const bool centre = params.sampleIndex == 0u && lens;
    if (centre)
    {
        LaunchRecord first = launches.front();
        first.launch.frame.flags |= UCR_FRAME_LENS_CENTRE;
        first.launch.samples = 1;
        first.launch.together = nullptr;
        first.check = LaunchRecord::kNoCheck;
        launches.insert(launches.begin(), first);
    }
    if (!_counters.reserve(checks * 2 * sizeof(uint32_t), &why) ||
        !_launch.reserve(launches.size() * sizeof(LaunchRecord), &why))
        return fail();
    for (LaunchRecord& record : launches)
        if (record.check != LaunchRecord::kNoCheck)
            record.launch.active = _counters.as<uint32_t>() + record.check * 2;
    if (!cudaOk(cuMemcpyHtoD(_launch.ptr(), launches.data(), launches.size() * sizeof(LaunchRecord)), "cuMemcpyHtoD",
                &why) ||
        (checks > 0 && !cudaOk(cuMemsetD32(_counters.ptr(), 0u, checks * 2), "cuMemsetD32", &why)))
        return fail();

    const unsigned width = unsigned(_width), height = unsigned(_height);
    const Pipeline* pipeline = nullptr;
    CUdeviceptr at = _launch.ptr();
    const auto run = [&](Program program, unsigned w, unsigned h, unsigned d = 1) {
        return pipeline->launch(program, at, sizeof(launch), w, h, &why, d);
    };
    const auto begin = std::chrono::steady_clock::now();
    for (const LaunchRecord& record : launches)
    {
        const UcrFrameParams& frame = record.launch.frame;
        int timing = -1;
        bool counted = false;
        const Variant* chosen = choose(&timing, &counted);
        const bool alone = (frame.flags & UCR_FRAME_LENS_CENTRE) != 0u;  // no sample, and not timed as one
        if (alone)
            timing = -1;
        pipeline = chosen ? chosen->pipeline.get() : _moves ? _moving.get() : _still.get();
        at = _launch.ptr() + CUdeviceptr(&record - launches.data()) * sizeof(LaunchRecord);
        const GuideStep step = request.pathGuiding && !alone ? guideStep(frame) : GuideStep::None;
        if (step != GuideStep::None &&
            !run(step == GuideStep::Clear ? kGuideClear : kGuideBuild, UCR_GUIDE_CELLS, 1))
            return fail();
        // A launch that is timed is waited for, and so is what came before it.
        if (timing >= 0 && !cudaOk(cuCtxSynchronize(), "the kernels", &why))
            return fail();
        const auto launched = std::chrono::steady_clock::now();
        const uint32_t samples = record.launch.samples;
        if (!run(kFilmPixel, width, height, samples) || (samples > 1 && !run(kFilmResolve, width, height)))
            return fail();
        if (timing >= 0)
        {
            if (!cudaOk(cuCtxSynchronize(), "the kernels", &why))
                return fail();
            timed(timing, counted, std::chrono::duration<double>(std::chrono::steady_clock::now() - launched).count());
        }
        if (record.check != LaunchRecord::kNoCheck &&
            (!run(kAdaptiveError, width, height) || !run(kAdaptiveStop, width, height)))
            return fail();
    }
    if (blending ? !run(kBlend, width, height)
                 : request.fireflyReweight && params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT &&
                       !run(kReweight, width, height))
        return fail();

    if (params.sampleIndex == 0)
        _activePixels = params.noiseThreshold > 0.0f ? int64_t(pixels) : -1;
    _samplesRendered = params.samplesPerPixel;
    if (checks > 0)
    {
        std::vector<uint32_t> active(checks * 2);
        if (!cudaOk(cuMemcpyDtoH(active.data(), _counters.ptr(), active.size() * sizeof(uint32_t)), "cuMemcpyDtoH",
                    &why))
            return fail();
        // The launches after every pixel stopped did nothing.
        for (const LaunchRecord& record : launches)
            if (record.check != LaunchRecord::kNoCheck)
            {
                _activePixels = int64_t(active[record.check * 2]);
                if (_activePixels == 0)
                {
                    const UcrFrameParams& frame = record.launch.frame;
                    _samplesRendered = frame.sampleIndex + record.launch.samples - params.sampleIndex;
                    break;
                }
            }
    }
    if (!cudaOk(cuCtxSynchronize(), "the kernels", &why))
        return fail();
    _sampleSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() /
                     double(std::max(_samplesRendered, 1u));
    _stale |= kFilmColor | kFilmAovs | kFilmCrypto | kStaleCounts;
    if (params.sampleIndex == 0)
        _stale |= kFilmIds;
    return true;
}

bool OptixDevice::download(uint32_t parts, std::string* why) const
{
    if (parts & (kFilmAovs | kFilmCrypto))
        parts |= kStaleCounts;
    parts &= _stale;
    const size_t pixels = size_t(_width) * size_t(_height);
    if (pixels == 0 || parts == 0)
        return true;
    if (!current())
    {
        *why = "the GPU's CUDA context cannot be made current";
        return false;
    }
    const auto copy = [&](uint32_t part, HostMemory& to, const Buffer& from, size_t bytesPerPixel) {
        const size_t bytes = pixels * bytesPerPixel;
        if ((parts & part) == 0u)
            return true;
        to.resize(bytes);
        return bytes == 0 || cudaOk(cuMemcpyDtoH(to.as<void>(), from.ptr(), bytes), "cuMemcpyDtoH", why);
    };
    if (!copy(kFilmColor, _hostColor, _color, sizeof(ucr_float4)) ||
        !copy(kStaleCounts, _hostPixelCount, _pixelCount, sizeof(uint32_t)) ||
        !copy(kFilmAovs, _hostAovs, _aovFilm, _aovCount * 4 * sizeof(float)) ||
        !copy(kFilmCrypto, _hostCrypto, _crypto, _cryptoLayers * UCR_CRYPTO_SLOTS * sizeof(UcrCryptoSlot)) ||
        !copy(kFilmIds, _hostDepth, _depth, sizeof(float)) || !copy(kFilmIds, _hostPrimId, _primId, sizeof(int32_t)) ||
        !copy(kFilmIds, _hostInstanceId, _instanceId, sizeof(int32_t)) ||
        !copy(kFilmIds, _hostElementId, _elementId, sizeof(int32_t)))
        return false;
    _stale &= ~parts;
    return true;
}

FilmView OptixDevice::film(uint32_t parts) const
{
    static_assert(sizeof(ucr_float4) == 4 * sizeof(float), "colours are four floats");
    const std::lock_guard<std::mutex> lock(_filmMutex);
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.aovCount = _aovCount;
    view.cryptoMask = _cryptoMask;
    std::string why;
    if (!download(parts, &why))
    {
        report(why);
        return view;
    }
    if (parts & kFilmColor)
        view.color = _hostColor.as<const float>();
    if (parts & kFilmIds)
    {
        view.depth = _hostDepth.as<const float>();
        view.primId = _hostPrimId.as<const int32_t>();
        view.instanceId = _hostInstanceId.as<const int32_t>();
        view.elementId = _hostElementId.as<const int32_t>();
    }
    if (parts & (kFilmAovs | kFilmCrypto))
        view.pixelCount = _hostPixelCount.as<const uint32_t>();
    if (parts & kFilmAovs)
        view.aovs = _hostAovs.as<const float>();
    if (parts & kFilmCrypto)
        view.crypto = _hostCrypto.as<const UcrCryptoSlot>();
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
