// The Metal backend on the Metal 4 API: one MTL4CommandQueue, one command allocator, one
// argument table, and a residency set on the queue that holds everything the kernels read.
//
// Each mesh gets its own buffers and primitive acceleration structure, kept for as long as the
// same mesh object is in the scene; the instance acceleration structure is rebuilt with every
// scene change (docs/ARCHITECTURE.md §6).
//
// Kernels come from ucr_kernels.metallib, compiled when the plugin is built. A build without
// the Metal toolchain embeds their source instead and compiles it here at start-up.
#include "device/metal/metal_device.h"

#include "core/blue_noise.h"
#include "device/metal/interactive.h"
#include "device/metal/link_masks.h"
#include "device/metal/pipelines.h"
#include "device/scene_tables.h"
#include "kernel/integrator/cache_types.h"
#include "kernel/integrator/reuse_types.h"
#include "kernel/integrator/survivors.h"

#include "kernel/scene/scene_types.h"

#if UCR_METAL_KERNELS_SOURCE
#include "ucr_metal_kernel_source.h"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <random>
#include <vector>

namespace ucr {
namespace {

// The linking categories in another order: those that shadows ask for first, from bit 1 on, as only
// they are looked for in the acceleration structure (link_masks.h). The kernels only compare the
// masks of lights with those of what they light, so the order is all the same to them.
class LinkOrder
{
public:
    explicit LinkOrder(const SceneDesc& scene)
    {
        uint32_t shadows = 0;
        for (const UcrLightGpu& light : scene.lights)
            if (light.shadowLinkMask != UCR_LINK_ALL)
                shadows |= light.shadowLinkMask & ~UCR_LINK_EVERYONE;
        // What the camera does not see lacks UCR_LINK_EVERYONE. All other rays find it by the bit it has
        // instead, the highest, which has to be in the first structure: that is the one they trace.
        uint32_t hidden = 0;
        for (const InstanceDesc& inst : scene.instances)
            if ((inst.linkMask & UCR_LINK_EVERYONE) == 0u && inst.linkMask != 0u)
                hidden |= 0x80000000u >> __builtin_clz(inst.linkMask);
        shadows &= ~hidden;
        _shadows = uint32_t(__builtin_popcount(hidden | shadows));
        uint32_t first = 1, next = first + uint32_t(__builtin_popcount(hidden)), rest = _shadows + 1;
        for (uint32_t bit = 1; bit < 32; ++bit)
            _to[bit] = (hidden >> bit) & 1u ? first++ : (shadows >> bit) & 1u ? next++ : rest++;
    }

    uint32_t operator()(uint32_t mask) const
    {
        uint32_t out = mask & UCR_LINK_EVERYONE;
        for (uint32_t rest = mask & ~UCR_LINK_EVERYONE; rest != 0u; rest &= rest - 1u)
            out |= 1u << _to[__builtin_ctz(rest)];
        return out;
    }

    // How many acceleration structures they take.
    uint32_t groups() const { return std::max((_shadows + UCR_SHADOW_GROUP_BITS - 1u) / UCR_SHADOW_GROUP_BITS, 1u); }

private:
    uint32_t _to[32] = {};
    uint32_t _shadows = 0;
};

// Slots of the argument table; they match [[buffer(n)]] of ucr_path_trace_kernel.
enum : NSUInteger
{
    kSlotParams = 0,
    kSlotMeshes = 1,
    kSlotInstances = 2,
    kSlotMaterials = 3,
    kSlotLights = 4,
    kSlotAccel = 5,
    kSlotAccum = 6,
    kSlotColor = 7,
    kSlotDepth = 8,
    kSlotPrimId = 9,
    kSlotInstanceId = 10,
    kSlotElementId = 11,
    kSlotMaterialCode = 12,
    kSlotMaterialConstants = 13,
    kSlotTextures = 14,
    kSlotAccumHalf = 15,
    kSlotPixelCount = 16,
    kSlotBelowThreshold = 17,
    kSlotCache = 17,  // in interactive frames
    kSlotActivePixels = 18,
    kSlotCapture = 18,  // in interactive frames
    kSlotLightData = 19,
    kSlotLightTree = 20,
    kSlotEmitters = 21,
    kSlotGuideKeys = 22,
    kSlotGuideTrain = 23,
    kSlotGuideCounts = 24,
    kSlotGuideModel = 25,
    kSlotPreviousInstances = 26,
    kSlotActiveTiles = 26,  // in progressive/final frames (shares slot with interactive-only kSlotPreviousInstances)
    kSlotAovs = 27,
    kSlotMotion = 28,
    kSlotVolumes = 29,
    kSlotReuse = 30,
    kSlotBlueNoise = 30,  // in progressive/final frames (shares slot with interactive-only kSlotReuse)
    kSlotCount = 31,
};

// Threads per threadgroup: 8 x 8 = 64, what Cycles uses on M3 and later, where Dynamic Caching
// decides occupancy.
constexpr NSUInteger kGroupWidth = 8;
constexpr NSUInteger kGroupHeight = 8;

constexpr uint64_t kWaitTimeoutMs = 60000;

constexpr const char* kKernelLibraryName = "ucr_kernels.metallib";

std::string toString(NSError* error)
{
    if (!error)
        return "unknown error";
    return std::string(error.localizedDescription.UTF8String ?: "unknown error");
}

struct MeshEntry
{
    std::shared_ptr<const MeshDesc> desc;
    id<MTLBuffer> data = nil;          // the mesh's block, in place
    id<MTLBuffer> frame = nil;         // and its frame's, which the shapes of a mesh that deforms share
    id<MTLBuffer> primvarTable = nil;  // UcrPrimvarGpu per primvar, pointing into data
    // Of a mesh that changes shape, where each key's vertices or control points are, then its radii.
    id<MTLBuffer> keyTable = nil;

    // Where the GPU finds an array of the mesh.
    template <class T>
    uint64_t address(const ArrayView<T>& array) const
    {
        const char* const at = reinterpret_cast<const char*>(array.data());
        const char* const own = static_cast<const char*>(desc->block);
        if (desc->frame && (at < own || at >= own + desc->blockSize))
            return frame.gpuAddress + uint64_t(at - static_cast<const char*>(desc->frame->block));
        return data.gpuAddress + uint64_t(at - own);
    }
    id<MTLAccelerationStructure> blas = nil;
    uint32_t refits = 0;     // of blas since it was built
    uint64_t compacted = 0;  // the size blas could have; 0 once it has it, or when that is not known

    // Whether blas can follow the mesh to another shape. Not one that changes shape within a frame.
    bool refittable() const { return desc->frame && desc->keys == 1; }
};

API_AVAILABLE(macos(26.0))
MTL4AccelerationStructureGeometryDescriptor* triangleGeometry(const MeshEntry& entry)
{
    const MeshDesc& mesh = *entry.desc;
    MTL4AccelerationStructureTriangleGeometryDescriptor* geometry =
        [MTL4AccelerationStructureTriangleGeometryDescriptor new];
    geometry.vertexBuffer =
        MTL4BufferRangeMake(entry.address(mesh.positions), mesh.positions.size() * sizeof(float));
    geometry.vertexFormat = MTLAttributeFormatFloat3;
    geometry.vertexStride = 3 * sizeof(float);
    geometry.indexBuffer =
        MTL4BufferRangeMake(entry.address(mesh.triangles), mesh.triangles.size() * sizeof(uint32_t));
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.triangleCount = mesh.triangleCount();
    geometry.opaque = YES;
    return geometry;
}

// The buffers of every key of count elements, stride bytes each, from address on: a run of entry.keyTable.
API_AVAILABLE(macos(26.0))
MTL4BufferRange keyRanges(const MeshEntry& entry, size_t run, uint64_t address, size_t count, size_t stride)
{
    const size_t keys = entry.desc->keys;
    MTL4BufferRange* ranges = static_cast<MTL4BufferRange*>(entry.keyTable.contents) + run * keys;
    for (size_t k = 0; k < keys; ++k)
        ranges[k] = MTL4BufferRangeMake(address + k * count * stride, count * stride);
    return MTL4BufferRangeMake(entry.keyTable.gpuAddress + run * keys * sizeof(MTL4BufferRange),
                               keys * sizeof(MTL4BufferRange));
}

API_AVAILABLE(macos(26.0))
MTL4AccelerationStructureGeometryDescriptor* movingTriangleGeometry(const MeshEntry& entry)
{
    const MeshDesc& mesh = *entry.desc;
    MTL4AccelerationStructureMotionTriangleGeometryDescriptor* geometry =
        [MTL4AccelerationStructureMotionTriangleGeometryDescriptor new];
    geometry.vertexBuffers = keyRanges(entry, 0, entry.address(mesh.positions), mesh.vertexCount(), 3 * sizeof(float));
    geometry.vertexFormat = MTLAttributeFormatFloat3;
    geometry.vertexStride = 3 * sizeof(float);
    geometry.indexBuffer =
        MTL4BufferRangeMake(entry.address(mesh.triangles), mesh.triangles.size() * sizeof(uint32_t));
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.triangleCount = mesh.triangleCount();
    geometry.opaque = YES;
    return geometry;
}

API_AVAILABLE(macos(26.0))
MTL4AccelerationStructureGeometryDescriptor* movingCurveGeometry(const MeshEntry& entry)
{
    const MeshDesc& mesh = *entry.desc;
    MTL4AccelerationStructureMotionCurveGeometryDescriptor* geometry =
        [MTL4AccelerationStructureMotionCurveGeometryDescriptor new];
    const size_t stride = 4 * sizeof(float), count = mesh.controls.size() / 4 / mesh.keys;
    const uint64_t controls = entry.address(mesh.controls);
    geometry.controlPointBuffers = keyRanges(entry, 0, controls, count, stride);
    geometry.controlPointCount = count;
    geometry.controlPointStride = stride;
    geometry.controlPointFormat = MTLAttributeFormatFloat3;
    geometry.radiusBuffers = keyRanges(entry, 1, controls + 3 * sizeof(float), count, stride);
    geometry.radiusFormat = MTLAttributeFormatFloat;
    geometry.radiusStride = stride;
    geometry.indexBuffer =
        MTL4BufferRangeMake(entry.address(mesh.segments), mesh.segments.size() * sizeof(uint32_t));
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.segmentCount = mesh.segments.size();
    geometry.segmentControlPointCount = mesh.segmentControls;
    geometry.curveType = MTLCurveTypeRound;
    geometry.curveBasis = mesh.segmentControls == 2 ? MTLCurveBasisLinear : MTLCurveBasisBezier;
    geometry.curveEndCaps = mesh.spheres ? MTLCurveEndCapsSphere : MTLCurveEndCapsDisk;
    geometry.opaque = YES;
    return geometry;
}

API_AVAILABLE(macos(26.0))
MTL4AccelerationStructureGeometryDescriptor* curveGeometry(const MeshEntry& entry)
{
    const MeshDesc& mesh = *entry.desc;
    MTL4AccelerationStructureCurveGeometryDescriptor* geometry =
        [MTL4AccelerationStructureCurveGeometryDescriptor new];
    const uint64_t controls = entry.address(mesh.controls);
    const size_t bytes = mesh.controls.size() * sizeof(float);
    geometry.controlPointBuffer = MTL4BufferRangeMake(controls, bytes);
    geometry.controlPointCount = mesh.controls.size() / 4;
    geometry.controlPointStride = 4 * sizeof(float);
    geometry.controlPointFormat = MTLAttributeFormatFloat3;
    geometry.radiusBuffer = MTL4BufferRangeMake(controls + 3 * sizeof(float), bytes - 3 * sizeof(float));
    geometry.radiusFormat = MTLAttributeFormatFloat;
    geometry.radiusStride = 4 * sizeof(float);
    geometry.indexBuffer =
        MTL4BufferRangeMake(entry.address(mesh.segments), mesh.segments.size() * sizeof(uint32_t));
    geometry.indexType = MTLIndexTypeUInt32;
    geometry.segmentCount = mesh.segments.size();
    geometry.segmentControlPointCount = mesh.segmentControls;
    geometry.curveType = MTLCurveTypeRound;
    geometry.curveBasis = mesh.segmentControls == 2 ? MTLCurveBasisLinear : MTLCurveBasisBezier;
    geometry.curveEndCaps = mesh.spheres ? MTLCurveEndCapsSphere : MTLCurveEndCapsDisk;
    geometry.opaque = YES;
    return geometry;
}

// A mesh whose acceleration structure is still to be built.
struct API_AVAILABLE(macos(26.0)) MeshBuild
{
    MeshEntry entry;
    MTL4PrimitiveAccelerationStructureDescriptor* descriptor = nil;
    id<MTLBuffer> scratch = nil;
    size_t scratchBytes = 0;
    bool refit = false;                         // of what another shape had, rather than a build
    id<MTLAccelerationStructure> loose = nil;  // that, when it is yet to be compacted into entry.blas
};

// Acceleration structures and scratch memory built at a time.
constexpr size_t kMeshBatchBytes = size_t(256) << 20;

// A structure that is refitted keeps its tree, which suits the mesh less the further that goes from the
// shape it was built for. In every scene those refitted most are built again, once they have been this
// often, up to so many triangles.
constexpr uint32_t kMostRefits = 48;
constexpr size_t kRebuiltTriangles = size_t(1) << 19;
constexpr size_t kSmallMeshBytes = size_t(4) << 20;

class API_AVAILABLE(macos(26.0)) MetalDevice final : public Device
{
public:
    // An upscaler still being made is waited for: a process that ends meanwhile would take the
    // system's compiler apart under it.
    ~MetalDevice() override { dispatch_group_wait(_background, DISPATCH_TIME_FOREVER); }
    bool init(const DeviceOptions& options, std::string* reason);

    Backend backend() const override { return Backend::Metal; }
    std::string description() const override;

    void setScene(std::shared_ptr<const SceneDesc> scene) override;
    bool prepareScene() override { return buildScene(); }
    bool render(const FrameRequest& request) override;
    FilmView film(uint32_t parts) const override;
    InteractiveCaptureView interactiveCapture() const override;
    int64_t activePixels() const override { return _activePixels; }
    int backgroundWork() const override { return _pipelines.pending() + (_pendingInteractive ? 1 : 0); }
    const FrameTiming* timing() const override { return _timed ? &_timing : nullptr; }
    size_t geometryBytes() const override
    {
        size_t bytes = 0;
        for (const auto& entry : _meshes)
            bytes += entry.second.data.length + entry.second.frame.length + entry.second.primvarTable.length + entry.second.blas.size;
        return bytes;
    }
    bool prepareInteractive(int width, int height, float scale) override;

private:
    id<MTLLibrary> loadKernels(id<MTL4Compiler> compiler,
                               const DeviceOptions& options,
                               std::string* reason);
    // A shared buffer holding bytes, at least minLength long; Metal has no empty buffers.
    id<MTLBuffer> makeBuffer(const void* bytes, size_t length, NSString* label,
                             size_t minLength = 16);
    bool buildScene();
    bool buildMeshes(const SceneDesc& scene);
    // before is what there is of another shape of the mesh, null for none. Its structure is kept to be
    // refitted, or not to be, as again says.
    bool prepareMesh(const std::shared_ptr<const MeshDesc>& mesh, MeshEntry* before, bool again, MeshBuild* build);
    bool buildDeformed(std::vector<MeshBuild>& builds);
    bool buildBatch(std::vector<MeshBuild>& batch);
    bool buildInstances(const SceneDesc& scene);
    bool buildTextures(const SceneDesc& scene);
    bool buildVolumes(const SceneDesc& scene, const LinkOrder& links);
    bool resizeFilm(int width, int height);
    // The buffers and tables of the frame's AOVs, made again when it asks for others.
    bool prepareAovs(const FrameRequest& request);
    // Puts every allocation the device owns in the residency set; the caller commits it.
    void updateResidency();
    // Encodes work with encode, commits it and waits for it.
    bool submit(void (^encode)(id<MTL4ComputeCommandEncoder> encoder));
    bool submitCommands(void (^encode)(id<MTL4CommandBuffer> commands));
    bool startCapture();
    void stopCapture();
    // The part of the frame's parameters and bindings every path tracer variant takes.
    UcrFrameParams frameParams(const FrameRequest& request) const
    {
        return ucr::frameParams(request, _scene.get(),
                                {_instanceCount, _volumeCount, _textureCount, _sceneHasCutouts, _solids, _sceneNested});
    }
    void bindScene();
    bool renderInteractive(const FrameRequest& request);
    bool prepareReuse();
    bool prepareCache();
    // Whether the scene has lights that next event estimation samples: domes of one colour are left to
    // BSDF rays, and with nothing else there are no light samples to reuse.
    bool samplesLights() const
    {
        return _scene && (_scene->infiniteLightCount > 0 || !_scene->emitters.empty());
    }

    id<MTLDevice> _device = nil;
    id<MTL4CommandQueue> _queue = nil;
    id<MTL4CommandAllocator> _allocator = nil;
    id<MTL4CommandBuffer> _commandBuffer = nil;
    id<MTL4ArgumentTable> _arguments = nil;
    id<MTL4ArgumentTable> _presentArguments = nil;  // of the present and blend kernels
    id<MTLResidencySet> _residency = nil;
    id<MTLSharedEvent> _done = nil;
    uint64_t _doneValue = 0;

    // Benchmarks (FrameRequest::profile): the last render's times; while _profiling, submitCommands
    // asks the queue when the GPU started and ended. With profile 2 the passes of a frame write
    // timestamps into _timestamps around themselves.
    FrameTiming _timing;
    bool _timed = false;
    bool _profiling = false;
    std::chrono::steady_clock::time_point _committed;
    double _submitGpuMs = 0.0;
    id<MTL4CounterHeap> _timestamps = nil;
    // A .gputrace to capture the next submission into (FrameRequest::gpuTrace); empty for none.
    std::string _captureTo;

    id<MTL4Compiler> _compiler = nil;
    id<MTLLibrary> _library = nil;
    PipelineCache _pipelines;
    // What the scene built uses (UCR_FEATURE_*, the OptiX device's among them), and the kinds of its
    // materials for the fast BSDF (bsdfKinds).
    uint64_t _sceneFeatures = UCR_FEATURE_METAL_GENERIC & ~UCR_FEATURE_DEBUG_VIEWS;
    uint32_t _materialKinds = 0;
    bool _gathers = false;  // the last image had AOVs beside its colour: so will the next
    bool _guided = false;   // the last image used path guiding: pre-request its specialised variant
    // And of the last frame: a debug view, the fast BSDF (ucr:bsdf). The next is taken to be like it
    // where a variant is asked for ahead of its frame.
    bool _debugView = false;
    bool _fastBsdf = true;

    void noteFrame(const UcrFrameParams& params, const FrameRequest& request)
    {
        _debugView = params.debugView != UCR_DEBUG_VIEW_NONE;
        _fastBsdf = request.fastBsdf;
    }
    // The path tracer variant for the scene and a frame like the last one, with more features of a frame.
    // The fast BSDF is the film's: interactive frames have the reference, as the OptiX device's have.
    //
    // The lens is in every variant, whatever the camera. Without it the first of the deep pass's two
    // dispatches (kernel/integrator/survivors.h) lost the alpha of a whole threadgroup in an image's
    // first sample, now and then: about one in ten thousand of them with AOVs, and in other places from
    // run to run. Deciding either of the lens's two branches in ucr_film_pixel when the kernel runs was
    // enough to end it, and so was reading the alpha once more, so it is taken to be the compiler's.
    // deep_pass_bands_test renders enough threadgroups to see it come back.
    PathTraceUses uses(uint64_t frame) const
    {
        const bool film = (frame & UCR_FEATURE_INTERACTIVE) == 0u;
        return {_sceneFeatures | frame | UCR_FEATURE_LENS | (_debugView ? UCR_FEATURE_DEBUG_VIEWS : 0ull),
                film && _fastBsdf ? _materialKinds : 0u};
    }
    bool _sceneHasCutouts = false;
    bool _sceneNested = false;  // sceneHasPriorities
    SolidExtent _solids;  // points and curves whose walls rays search for from inside (solids.h)

    // The scene: what setScene gave, and what was built from it.
    std::shared_ptr<const SceneDesc> _scene;
    uint64_t _builtVersion = ~0ull;
    std::unordered_map<const MeshDesc*, MeshEntry> _meshes;
    id<MTLBuffer> _meshTable = nil;
    id<MTLBuffer> _instanceTable = nil;
    id<MTLBuffer> _materialTable = nil;
    id<MTLBuffer> _materialCode = nil;
    id<MTLBuffer> _materialConstants = nil;
    // GPU textures by image, kept while the same image is in the scene.
    std::unordered_map<const TextureImage*, id<MTLTexture>> _textures;
    id<MTLBuffer> _textureTable = nil;
    uint32_t _textureCount = 0;
    id<MTLBuffer> _lightTable = nil;
    id<MTLBuffer> _lightData = nil;
    id<MTLBuffer> _lightTree = nil;
    id<MTLBuffer> _emitters = nil;
    // Path guiding's grid, made the first time a frame asks for guiding (about 64 MB).
    id<MTLBuffer> _guideKeys = nil;
    id<MTLBuffer> _guideTrain = nil;
    id<MTLBuffer> _guideCounts = nil;
    id<MTLBuffer> _guideModel = nil;
    id<MTLBuffer> _instanceDescriptors = nil;
    id<MTLBuffer> _instanceMotion = nil;  // SceneDesc::motion, and a key for each instance that stands still
    // The memory of the scene's volumes, shared with them as the meshes' is.
    std::unordered_map<const VolumeDesc*, id<MTLBuffer>> _volumes;
    id<MTLBuffer> _volumeTable = nil;
    uint32_t _volumeCount = 0;
    // One, or one for each group of shadow linking collections and a table of them (link_masks.h).
    std::vector<id<MTLAccelerationStructure>> _tlas;
    id<MTLBuffer> _tlasTable = nil;
    uint32_t _instanceCount = 0;

    // The film. Shared storage: the CPU reads the finished images in place.
    id<MTLBuffer> _params = nil;
    id<MTLBuffer> _blueNoise = nil;
    id<MTLBuffer> _accum = nil;
    id<MTLBuffer> _color = nil;
    id<MTLBuffer> _depth = nil;
    id<MTLBuffer> _primId = nil;
    id<MTLBuffer> _instanceId = nil;
    id<MTLBuffer> _elementId = nil;
    // Adaptive sampling (kernel/film/adaptive.h): the half sums, each pixel's sample count,
    // whether it is below the threshold, and how many pixels are still sampling.
    id<MTLBuffer> _accumHalf = nil;
    id<MTLBuffer> _pixelCount = nil;
    id<MTLBuffer> _belowThreshold = nil;
    // [0]: active pixels, [1]: active 8x8 tiles; from [2] the UCR_SURVIVOR_* numbers of
    // kernel/integrator/survivors.h
    id<MTLBuffer> _activeCounter = nil;
    id<MTLBuffer> _survivors = nil;      // paths left for the deep bounces' dispatch (kernel/integrator/survivors.h)
    int64_t _deepPaths = -1;             // in the deep bounces' dispatch of the image's last sample that had one
    id<MTLBuffer> _activeTiles = nil;    // packed (tileX | (tileY << 16)) of active 8x8 tiles
    id<MTLBuffer> _cascades = nil;       // optional firefly re-weighting cascades (film.h)
    int64_t _activePixels = -1;
    uint32_t _activeTileCount = 0;
    uint32_t _totalTileCount = 0;
    // AOVs (kernel/film/aov_types.h): the kernels' table of them, and what it points to.
    id<MTLBuffer> _aovFrame = nil;
    id<MTLBuffer> _aovFilm = nil;
    id<MTLBuffer> _aovCrypto = nil;
    id<MTLBuffer> _aovLpeNext = nil;
    id<MTLBuffer> _aovLpeAccept = nil;
    id<MTLBuffer> _cryptoIds = nil;  // an instance's, in the scene's order
    std::shared_ptr<const LpeSet> _aovLpes;
    uint32_t _aovCount = 0;
    uint32_t _aovCryptoMask = 0;

    // Interactive frames, and what the last one saw: its camera, and where the instances were.
    // The next ones are made in the background, one at a time.
    struct PendingInteractive
    {
        std::atomic<bool> done{false};
        std::shared_ptr<InteractiveFrame> frame = std::make_shared<InteractiveFrame>();
    };
    std::shared_ptr<InteractiveFrame> _interactive = std::make_shared<InteractiveFrame>();
    std::shared_ptr<PendingInteractive> _pendingInteractive;
    dispatch_group_t _background = dispatch_group_create();
    bool _interactiveHistory = false;
    float _previousWorldToClip[16] = {};
    id<MTLBuffer> _previousInstances = nil;
    // Interactive frames as traced, for the parity test (FrameRequest::interactiveCapture).
    id<MTLBuffer> _capture = nil;
    int _captureWidth = 0;
    int _captureHeight = 0;
    uint32_t _previousInstanceCount = 0;
    uint64_t _previousShadingVersion = 0;
    id<MTLBuffer> _reuseFrame = nil;  // UcrReuseFrame
    // The neural radiance cache: what the kernels share, its parameters, gradients, moments and samples.
    id<MTLBuffer> _cacheFrame = nil;
    id<MTLBuffer> _cacheParameters = nil;
    id<MTLBuffer> _cacheGradients = nil;
    id<MTLBuffer> _cacheMoments = nil;
    id<MTLBuffer> _cacheSamples = nil;
    uint32_t _cacheStep = 0;
    bool _reuseHistory = false;       // whether the last interactive frame left reservoirs
    int _width = 0;
    int _height = 0;
};

bool MetalDevice::init(const DeviceOptions& options, std::string* reason)
{
    _device = MTLCreateSystemDefaultDevice();
    if (!_device)
    {
        *reason = "no Metal device";
        return false;
    }
    if (![_device supportsFamily:MTLGPUFamilyMetal4])
    {
        *reason = std::string(_device.name.UTF8String) + " does not support Metal 4";
        return false;
    }
    if (!_device.supportsRaytracing)
    {
        *reason = std::string(_device.name.UTF8String) + " does not support ray tracing";
        return false;
    }

    _queue = [_device newMTL4CommandQueue];
    _allocator = [_device newCommandAllocator];
    _commandBuffer = [_device newCommandBuffer];
    _done = [_device newSharedEvent];

    MTL4ArgumentTableDescriptor* tableDesc = [MTL4ArgumentTableDescriptor new];
    tableDesc.maxBufferBindCount = kSlotCount;
    tableDesc.maxTextureBindCount = 10;
    NSError* error = nil;
    _arguments = [_device newArgumentTableWithDescriptor:tableDesc error:&error];
    _presentArguments = [_device newArgumentTableWithDescriptor:tableDesc error:&error];

    MTLResidencySetDescriptor* residencyDesc = [MTLResidencySetDescriptor new];
    residencyDesc.label = @"usdcc-render";
    _residency = [_device newResidencySetWithDescriptor:residencyDesc error:&error];

    if (!_queue || !_allocator || !_commandBuffer || !_done || !_arguments ||
        !_presentArguments || !_residency)
    {
        *reason = "could not create the Metal 4 queue objects: " + toString(error);
        return false;
    }
    [_queue addResidencySet:_residency];

    MTL4CompilerDescriptor* compilerDesc = [MTL4CompilerDescriptor new];
    compilerDesc.label = @"usdcc-render";
    id<MTL4Compiler> compiler = [_device newCompilerWithDescriptor:compilerDesc error:&error];
    if (!compiler)
    {
        *reason = "could not create the Metal compiler: " + toString(error);
        return false;
    }

    _compiler = compiler;
    _library = loadKernels(compiler, options, reason);
    if (!_library)
        return false;
    // Pipelines compile from here on, while the scene is being read.
    id<MTL4Archive> archive = nil;
    // Not while Metal's capture layer is on (UCR_GPU_TRACE): looking pipelines up in an archive
    // crashes in the driver then (macOS 26), so they are compiled.
    const char* capture = std::getenv("MTL_CAPTURE_ENABLED");
    if (!options.kernelDirectory.empty() && !(capture && capture[0] == '1'))
    {
        const std::string path = options.kernelDirectory + "/" + kPipelineArchiveName;
        NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
        NSNumber* size = nil;
        if ([url getResourceValue:&size forKey:NSURLFileSizeKey error:nil] && size.unsignedLongLongValue > 0)
            archive = [_device newArchiveWithURL:url error:&error];
    }
    if (!_pipelines.init(_device, _compiler, _library, archive))
    {
        *reason = "pipeline creation failed";
        return false;
    }

    _params = makeBuffer(nullptr, sizeof(UcrFrameParams), @"frame params");
    _aovFrame = makeBuffer(nullptr, sizeof(UcrAovFrame), @"frame AOVs");
    _blueNoise = makeBuffer(sobolBlueNoiseTable(), kSobolBlueNoiseWords * sizeof(uint32_t), @"Sobol blue noise");
    if (!_params || !_aovFrame || !_blueNoise)
    {
        *reason = "could not allocate the parameter buffer";
        return false;
    }
    setScene(std::make_shared<SceneDesc>());
    return true;
}

id<MTLLibrary> MetalDevice::loadKernels(id<MTL4Compiler> compiler,
                                        const DeviceOptions& options,
                                        std::string* reason)
{
    NSError* error = nil;
#if UCR_METAL_KERNELS_OFFLINE
    (void)compiler;
    if (options.kernelDirectory.empty())
    {
        *reason = "no kernel directory given";
        return nil;
    }
    const std::string path = options.kernelDirectory + "/" + kKernelLibraryName;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    id<MTLLibrary> library = [_device newLibraryWithURL:url error:&error];
    if (!library)
        *reason = "could not load " + path + ": " + toString(error);
    return library;
#else
    (void)options;
    MTLCompileOptions* compileOptions = [MTLCompileOptions new];
    compileOptions.mathMode = MTLMathModeFast;

    MTL4LibraryDescriptor* libraryDesc = [MTL4LibraryDescriptor new];
    libraryDesc.name = @"usdcc-render kernels";
    libraryDesc.source = [NSString stringWithUTF8String:ucrMetalKernelSource];
    libraryDesc.options = compileOptions;
    id<MTLLibrary> library = [compiler newLibraryWithDescriptor:libraryDesc error:&error];
    if (!library)
        *reason = "kernel compilation failed: " + toString(error);
    return library;
#endif
}

std::string MetalDevice::description() const
{
#if UCR_METAL_KERNELS_OFFLINE
    const char* kernels = "kernels from metallib";
#else
    const char* kernels = "kernels compiled from source";
#endif
    return std::string("Metal 4, ") + _device.name.UTF8String + ", " + kernels;
}

id<MTLBuffer> MetalDevice::makeBuffer(const void* bytes, size_t length, NSString* label,
                                      size_t minLength)
{
    const size_t size = std::max(length, minLength);
    id<MTLBuffer> buffer = [_device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!buffer)
        return nil;
    if (bytes && length > 0)
        std::memcpy(buffer.contents, bytes, length);
    buffer.label = label;
    return buffer;
}

void MetalDevice::setScene(std::shared_ptr<const SceneDesc> scene)
{
    if (scene)
        _scene = std::move(scene);
}

bool MetalDevice::submit(void (^encode)(id<MTL4ComputeCommandEncoder> encoder))
{
    return submitCommands(^(id<MTL4CommandBuffer> commands) {
        id<MTL4ComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        encode(encoder);
        [encoder endEncoding];
    });
}

bool MetalDevice::submitCommands(void (^encode)(id<MTL4CommandBuffer> commands))
{
    const bool capturing = !_captureTo.empty() && startCapture();
    // Every submission is waited for, so the allocator's memory is free to reuse.
    [_allocator reset];
    [_commandBuffer beginCommandBufferWithAllocator:_allocator];
    encode(_commandBuffer);
    [_commandBuffer endCommandBuffer];

    id<MTL4CommandBuffer> buffers[] = {_commandBuffer};
    if (!_profiling)
    {
        [_queue commit:buffers count:1];
        [_queue signalEvent:_done value:++_doneValue];
        const bool ok = [_done waitUntilSignaledValue:_doneValue timeoutMS:kWaitTimeoutMs];
        if (capturing)
            stopCapture();
        return ok;
    }

    // A benchmark's: the queue says when the GPU started on the commands and when it was done.
    __block double gpuMs = 0.0;
    dispatch_semaphore_t reported = dispatch_semaphore_create(0);
    MTL4CommitOptions* options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        gpuMs = (feedback.GPUEndTime - feedback.GPUStartTime) * 1000.0;
        dispatch_semaphore_signal(reported);
    }];
    _committed = std::chrono::steady_clock::now();
    [_queue commit:buffers count:1 options:options];
    [_queue signalEvent:_done value:++_doneValue];
    const bool ok = [_done waitUntilSignaledValue:_doneValue timeoutMS:kWaitTimeoutMs];
    const bool told =
        ok && dispatch_semaphore_wait(reported, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0;
    _submitGpuMs = told ? gpuMs : 0.0;
    if (capturing)
        stopCapture();
    return ok;
}

bool MetalDevice::startCapture()
{
    // Xcode's GPU debugger opens the file: every command of the submission, to step through and to
    // profile the kernels by line. The process has to start with MTL_CAPTURE_ENABLED=1.
    MTLCaptureManager* manager = [MTLCaptureManager sharedCaptureManager];
    NSString* path = [NSString stringWithUTF8String:_captureTo.c_str()];
    _captureTo.clear();
    if (![manager supportsDestination:MTLCaptureDestinationGPUTraceDocument])
    {
        NSLog(@"usdcc-render: no GPU trace: start the process with MTL_CAPTURE_ENABLED=1");
        return false;
    }
    [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
    // The device's commands until stopCapture. (A capture scope of the Metal 4 queue is not one
    // the capture layer takes, macOS 26.)
    MTLCaptureDescriptor* descriptor = [MTLCaptureDescriptor new];
    descriptor.captureObject = _device;
    descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
    descriptor.outputURL = [NSURL fileURLWithPath:path];
    NSError* error = nil;
    if (![manager startCaptureWithDescriptor:descriptor error:&error])
    {
        NSLog(@"usdcc-render: no GPU trace: %@", error.localizedDescription);
        return false;
    }
    return true;
}

void MetalDevice::stopCapture()
{
    [[MTLCaptureManager sharedCaptureManager] stopCapture];
}

bool MetalDevice::buildTextures(const SceneDesc& scene)
{
    std::unordered_set<const TextureImage*> wanted;
    for (const TextureDesc& t : scene.textures)
    {
        if (t.image)
            wanted.insert(t.image.get());
        for (const TextureDesc::Tile& tile : t.tiles)
            if (tile.image)
                wanted.insert(tile.image.get());
    }
    for (auto it = _textures.begin(); it != _textures.end();)
        it = wanted.count(it->first) ? std::next(it) : _textures.erase(it);

    // A table entry for an image: its GPU texture, made on first use.
    auto entryFor = [&](const TextureImage* image) {
        UcrTextureGpu entry{};
        if (!image || image->width <= 0 || image->height <= 0)
            return entry;
        auto found = _textures.find(image);
        if (found == _textures.end())
        {
            std::shared_ptr<const std::vector<uint8_t>> pixels = image->pixels();
            if (!pixels)
                return entry;
            MTLPixelFormat format = MTLPixelFormatRGBA8Unorm;
            int channels = 4;
            switch (image->format)
            {
            case TextureImage::Format::R8: format = MTLPixelFormatR8Unorm, channels = 1; break;
            case TextureImage::Format::R8Srgb: format = MTLPixelFormatR8Unorm_sRGB, channels = 1; break;
            case TextureImage::Format::Rg8: format = MTLPixelFormatRG8Unorm, channels = 2; break;
            case TextureImage::Format::Rgba8: format = MTLPixelFormatRGBA8Unorm; break;
            case TextureImage::Format::Rgba8Srgb: format = MTLPixelFormatRGBA8Unorm_sRGB; break;
            case TextureImage::Format::R16Float: format = MTLPixelFormatR16Float, channels = 1; break;
            case TextureImage::Format::Rg16Float: format = MTLPixelFormatRG16Float, channels = 2; break;
            case TextureImage::Format::Rgba16Float: format = MTLPixelFormatRGBA16Float; break;
            case TextureImage::Format::Rgba32Float: format = MTLPixelFormatRGBA32Float; break;
            }
            const std::vector<TextureImage::MipLevel> mips = buildTextureMipChain(*image);
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:NSUInteger(image->width)
                                                                  height:NSUInteger(image->height)
                                                               mipmapped:!mips.empty()];
            desc.mipmapLevelCount = NSUInteger(1 + mips.size());
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead;
            // Grey reads as (g, g, g, 1), grey and alpha as (g, g, g, a).
            if (channels == 1)
                desc.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleRed,
                                                             MTLTextureSwizzleRed, MTLTextureSwizzleOne);
            else if (channels == 2)
                desc.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleRed,
                                                             MTLTextureSwizzleRed, MTLTextureSwizzleGreen);
            id<MTLTexture> texture = [_device newTextureWithDescriptor:desc];
            if (!texture)
                return entry;
            texture.label = @"material texture";
            const size_t bpp = image->bytesPerPixel();
            [texture replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(image->width), NSUInteger(image->height))
                       mipmapLevel:0
                         withBytes:pixels->data()
                       bytesPerRow:NSUInteger(image->width) * bpp];
            for (size_t l = 0; l < mips.size(); ++l)
                [texture replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(mips[l].width), NSUInteger(mips[l].height))
                           mipmapLevel:NSUInteger(l + 1)
                             withBytes:mips[l].pixels.data()
                           bytesPerRow:NSUInteger(mips[l].width) * bpp];
            found = _textures.emplace(image, texture).first;
            // The GPU copy is the one in use: the texels are read from the file again if needed.
            pixels.reset();
            image->releasePixels();
        }
        const MTLResourceID id = found->second.gpuResourceID;
        static_assert(sizeof(id) == sizeof(entry.handle), "MTLResourceID is 64 bits");
        std::memcpy(&entry.handle, &id, sizeof(id));
        entry.flags = UCR_TEXTURE_LOADED;
        return entry;
    };

    std::vector<const TextureImage*> images;
    std::vector<UcrTextureGpu> table = textureTable(scene, &images);
    for (size_t i = 0; i < table.size(); ++i)
        if (images[i])
            table[i] = entryFor(images[i]);
    _textureTable = makeBuffer(table.data(), std::max<size_t>(table.size(), 1) * sizeof(UcrTextureGpu),
                               @"texture table");
    _textureCount = uint32_t(table.size());
    return _textureTable != nil;
}

bool MetalDevice::buildMeshes(const SceneDesc& scene)
{
    // Drop what the scene no longer has. Of meshes that deform, other shapes come in its place.
    std::unordered_set<const MeshDesc*> wanted;
    for (const auto& mesh : scene.meshes)
        wanted.insert(mesh.get());
    std::unordered_map<const MeshDesc*, MeshEntry> shapes;  // by their frame
    for (auto it = _meshes.begin(); it != _meshes.end();)
    {
        if (wanted.count(it->first))
        {
            ++it;
            continue;
        }
        if (it->second.desc->frame)
            shapes.emplace(it->second.desc->frame.get(), std::move(it->second));
        it = _meshes.erase(it);
    }
    std::vector<const MeshEntry*> worn;
    for (const auto& [frame, entry] : shapes)
        if (entry.refits >= kMostRefits)
            worn.push_back(&entry);
    std::sort(worn.begin(), worn.end(), [](const MeshEntry* x, const MeshEntry* y) { return x->refits > y->refits; });
    std::unordered_set<const MeshDesc*> again;  // frames
    size_t rebuilt = 0;
    for (const MeshEntry* entry : worn)
    {
        // At least one, however large.
        if (!again.empty() && rebuilt + entry->desc->triangleCount() > kRebuiltTriangles)
            break;
        rebuilt += entry->desc->triangleCount();
        again.insert(entry->desc->frame.get());
    }

    // Acceleration structures for the new ones, in batches: what a batch builds takes about twice
    // the memory that is left of it, and its scratch memory on top.
    std::vector<MeshBuild> batch, deformed;
    size_t batchBytes = 0, besideBytes = 0;
    for (const auto& mesh : scene.meshes)
    {
        if (_meshes.count(mesh.get()))
            continue;
        MeshBuild build;
        const auto before = shapes.find(mesh->frame.get());
        if (!prepareMesh(mesh, before == shapes.end() ? nullptr : &before->second, again.count(mesh->frame.get()) > 0, &build))
            return false;
        // Those that deform are built beside the refits, unless there is much of them, as at first. And while
        // some do, small ones, which are then not compacted.
        const size_t bytes = build.entry.blas.size + build.scratchBytes;
        const bool small = !shapes.empty() && mesh->keys == 1 && bytes < kSmallMeshBytes;
        if (build.refit || ((build.entry.refittable() || small) && besideBytes + bytes < kMeshBatchBytes))
        {
            besideBytes += build.refit ? 0 : bytes;
            deformed.push_back(std::move(build));
            continue;
        }
        build.scratch = [_device newBufferWithLength:build.scratchBytes options:MTLResourceStorageModePrivate];
        if (!build.scratch)
            return false;
        batchBytes += build.entry.blas.size + build.scratch.length;
        batch.push_back(std::move(build));
        if (batchBytes >= kMeshBatchBytes)
        {
            if (!buildBatch(batch))
                return false;
            batch.clear();
            batchBytes = 0;
        }
    }
    return (batch.empty() || buildBatch(batch)) && (deformed.empty() || buildDeformed(deformed));
}

bool MetalDevice::prepareMesh(const std::shared_ptr<const MeshDesc>& mesh, MeshEntry* before, bool again, MeshBuild* build)
{
    MeshEntry& entry = build->entry;
    entry.desc = mesh;
    // The buffer keeps the mesh alive: it is the mesh's memory.
    const auto inPlace = [this](std::shared_ptr<const MeshDesc> owner) {
        id<MTLBuffer> buffer = [_device newBufferWithBytesNoCopy:owner->block
                                                          length:owner->blockSize
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:^(void*, NSUInteger) { (void)owner; }];
        buffer.label = @"mesh";
        return buffer;
    };
    entry.data = inPlace(mesh);
    if (mesh->frame)
        entry.frame = before ? before->frame : inPlace(mesh->frame);
    if (!entry.data || (mesh->frame && !entry.frame))
        return false;

    std::vector<UcrPrimvarGpu> table;
    for (const MeshDesc::Primvar& pv : mesh->primvars)
    {
        UcrPrimvarGpu gpu{};
        gpu.data = reinterpret_cast<const float*>(entry.address(pv.data));
        gpu.name = pv.name;
        gpu.width = pv.width;
        gpu.interpolation = pv.interpolation;
        table.push_back(gpu);
    }
    entry.primvarTable = makeBuffer(table.data(), table.size() * sizeof(UcrPrimvarGpu),
                                    @"mesh primvar table");
    if (!entry.primvarTable)
        return false;

    build->descriptor = [MTL4PrimitiveAccelerationStructureDescriptor new];
    if (entry.refittable())
        build->descriptor.usage = MTLAccelerationStructureUsageRefit;
    if (mesh->keys > 1)
    {
        entry.keyTable = makeBuffer(nullptr, 2 * mesh->keys * sizeof(MTL4BufferRange), @"mesh keys");
        if (!entry.keyTable)
            return false;
        build->descriptor.motionKeyframeCount = mesh->keys;
        build->descriptor.geometryDescriptors =
            @[mesh->isCurves() ? movingCurveGeometry(entry) : movingTriangleGeometry(entry)];
    }
    else
        build->descriptor.geometryDescriptors =
            @[mesh->isCurves() ? curveGeometry(entry) : triangleGeometry(entry)];
    const MTLAccelerationStructureSizes sizes =
        [_device accelerationStructureSizesWithDescriptor:build->descriptor];
    if (before && !again && entry.refittable())
    {
        entry.blas = before->blas;
        entry.refits = before->refits + 1;
        build->refit = true;
        build->scratchBytes = std::max<NSUInteger>(sizes.refitScratchBufferSize, 16);
        if (before->compacted > 0 && before->compacted < entry.blas.size)
        {
            build->loose = entry.blas;
            entry.blas = [_device newAccelerationStructureWithSize:before->compacted];
        }
        return entry.blas != nil;
    }
    entry.blas = [_device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    build->scratchBytes = std::max<NSUInteger>(sizes.buildScratchBufferSize, 16);
    return entry.blas != nil;
}

// Builds the structures of a batch, then copies them to ones of the size they need, about half.
bool MetalDevice::buildBatch(std::vector<MeshBuild>& batch)
{
    @autoreleasepool
    {
        id<MTLBuffer> sizes = makeBuffer(nullptr, batch.size() * sizeof(uint64_t), @"compacted sizes");
        if (!sizes)
            return false;
        // What the builds read and write has to be resident first.
        [_residency addAllocation:sizes];
        for (const MeshBuild& build : batch)
        {
            [_residency addAllocation:build.entry.data];
            if (build.entry.frame)
                [_residency addAllocation:build.entry.frame];
            if (build.entry.keyTable)
                [_residency addAllocation:build.entry.keyTable];
            [_residency addAllocation:build.entry.blas];
            [_residency addAllocation:build.scratch];
        }
        [_residency commit];

        const std::vector<MeshBuild>* builds = &batch;
        bool ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
            for (const MeshBuild& build : *builds)
                [encoder buildAccelerationStructure:build.entry.blas
                                         descriptor:build.descriptor
                                      scratchBuffer:MTL4BufferRangeMake(build.scratch.gpuAddress,
                                                                        build.scratch.length)];
            [encoder barrierAfterEncoderStages:MTLStageAccelerationStructure
                           beforeEncoderStages:MTLStageAccelerationStructure
                             visibilityOptions:MTL4VisibilityOptionDevice];
            for (size_t i = 0; i < builds->size(); ++i)
                [encoder writeCompactedAccelerationStructureSize:(*builds)[i].entry.blas
                                                        toBuffer:MTL4BufferRangeMake(
                                                                     sizes.gpuAddress + i * sizeof(uint64_t),
                                                                     sizeof(uint64_t))];
        });

        std::vector<id<MTLAccelerationStructure>> compacted(batch.size(), nil);
        if (ok)
        {
            const uint64_t* bytes = static_cast<const uint64_t*>(sizes.contents);
            bool any = false;
            for (size_t i = 0; i < batch.size(); ++i)
                if (bytes[i] > 0 && bytes[i] < batch[i].entry.blas.size)
                    if ((compacted[i] = [_device newAccelerationStructureWithSize:bytes[i]]))
                    {
                        [_residency addAllocation:compacted[i]];
                        any = true;
                    }
            [_residency commit];
            const std::vector<id<MTLAccelerationStructure>>* targets = &compacted;
            if (any)
                ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
                    for (size_t i = 0; i < builds->size(); ++i)
                        if ((*targets)[i])
                            [encoder copyAndCompactAccelerationStructure:(*builds)[i].entry.blas
                                                 toAccelerationStructure:(*targets)[i]];
                });
        }

        [_residency removeAllocation:sizes];
        for (size_t i = 0; i < batch.size(); ++i)
        {
            [_residency removeAllocation:batch[i].scratch];
            if (batch[i].entry.keyTable)
                [_residency removeAllocation:batch[i].entry.keyTable];
            batch[i].entry.keyTable = nil;
            if (compacted[i] || !ok)
                [_residency removeAllocation:batch[i].entry.blas];
            if (compacted[i])
                batch[i].entry.blas = compacted[i];
        }
        [_residency commit];
        if (!ok)
            return false;
        for (MeshBuild& build : batch)
            _meshes.emplace(build.entry.desc.get(), build.entry);
        return true;
    }
}

// Gives the structures of meshes that deform the shapes these have now, all in one submission. What is built
// rather than refitted is compacted the next time, as its size is only known afterwards.
bool MetalDevice::buildDeformed(std::vector<MeshBuild>& builds)
{
    @autoreleasepool
    {
        constexpr size_t kAlignment = 256;
        const auto aligned = [](size_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; };
        size_t bytes = 0;
        for (const MeshBuild& build : builds)
            bytes += aligned(build.scratchBytes);
        id<MTLBuffer> scratch = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> sizes = makeBuffer(nullptr, builds.size() * sizeof(uint64_t), @"compacted sizes");
        if (!scratch || !sizes)
            return false;
        [_residency addAllocation:scratch];
        [_residency addAllocation:sizes];
        for (const MeshBuild& build : builds)
        {
            [_residency addAllocation:build.entry.data];
            if (build.entry.frame)
                [_residency addAllocation:build.entry.frame];
            [_residency addAllocation:build.entry.blas];
        }
        [_residency commit];
        const std::vector<MeshBuild>* all = &builds;
        const bool ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
            // At the same time all but the refits of what is compacted first.
            uint64_t at = scratch.gpuAddress;
            std::vector<uint64_t> scratchOf;
            for (const MeshBuild& build : *all)
            {
                scratchOf.push_back(at);
                at += aligned(build.scratchBytes);
            }
            const auto refit = [&](size_t i) {
                const MeshBuild& build = (*all)[i];
                [encoder refitAccelerationStructure:build.entry.blas
                                         descriptor:build.descriptor
                                        destination:nil
                                      scratchBuffer:MTL4BufferRangeMake(scratchOf[i], build.scratchBytes)];
            };
            bool again = false;
            for (size_t i = 0; i < all->size(); ++i)
            {
                const MeshBuild& build = (*all)[i];
                again = again || build.loose || !build.refit;
                if (build.loose)
                    [encoder copyAndCompactAccelerationStructure:build.loose toAccelerationStructure:build.entry.blas];
                else if (build.refit)
                    refit(i);
                else
                    [encoder buildAccelerationStructure:build.entry.blas
                                             descriptor:build.descriptor
                                          scratchBuffer:MTL4BufferRangeMake(scratchOf[i], build.scratchBytes)];
            }
            if (!again)
                return;
            [encoder barrierAfterEncoderStages:MTLStageAccelerationStructure
                           beforeEncoderStages:MTLStageAccelerationStructure
                             visibilityOptions:MTL4VisibilityOptionDevice];
            for (size_t i = 0; i < all->size(); ++i)
                if ((*all)[i].loose)
                    refit(i);
                else if (!(*all)[i].refit)
                    [encoder writeCompactedAccelerationStructureSize:(*all)[i].entry.blas
                                                            toBuffer:MTL4BufferRangeMake(
                                                                         sizes.gpuAddress + i * sizeof(uint64_t),
                                                                         sizeof(uint64_t))];
        });
        [_residency removeAllocation:scratch];
        [_residency removeAllocation:sizes];
        [_residency commit];
        if (!ok)
            return false;
        for (size_t i = 0; i < builds.size(); ++i)
        {
            if (!builds[i].refit)
                builds[i].entry.compacted = static_cast<const uint64_t*>(sizes.contents)[i];
            _meshes.emplace(builds[i].entry.desc.get(), builds[i].entry);
        }
        return true;
    }
}

bool MetalDevice::buildInstances(const SceneDesc& scene)
{
    // The tables the kernel reads.
    std::vector<UcrMeshGpu> meshTable(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); ++i)
    {
        const MeshEntry& entry = _meshes.at(scene.meshes[i].get());
        UcrMeshGpu& gpu = meshTable[i];
        gpu = meshRecord(*entry.desc);
        gpu.positions = reinterpret_cast<const float*>(entry.address(entry.desc->positions));
        gpu.normals = reinterpret_cast<const float*>(entry.address(entry.desc->normals));
        gpu.triangles = reinterpret_cast<const uint32_t*>(entry.address(entry.desc->triangles));
        gpu.faceIds = reinterpret_cast<const int32_t*>(entry.address(entry.desc->faceIds));
        gpu.primvars = reinterpret_cast<const UcrPrimvarGpu*>(entry.primvarTable.gpuAddress);
        gpu.segments = reinterpret_cast<const uint32_t*>(entry.address(entry.desc->segments));
        gpu.controls = reinterpret_cast<const float*>(entry.address(entry.desc->controls));
    }

    std::vector<UcrInstanceGpu> instanceTable;
    std::vector<MTLIndirectAccelerationStructureInstanceDescriptor> descriptors;
    // Where anything moves every instance has a motion descriptor and at least one key.
    std::vector<MTLIndirectAccelerationStructureMotionInstanceDescriptor> movingDescriptors;
    std::vector<float> motion;
    const bool moving = sceneMoves(scene);
    const LinkOrder links(scene);
    const std::vector<UcrMaterialGpu> materials = materialTable(scene);
    instanceTable.reserve(scene.instances.size());
    (moving ? movingDescriptors.reserve(scene.instances.size()) : descriptors.reserve(scene.instances.size()));
    if (moving)
    {
        motion.reserve(scene.motion.size() + scene.instances.size() * 12);
        motion = scene.motion;
    }
    for (const InstanceDesc& inst : scene.instances)
    {
        if (inst.mesh >= scene.meshes.size())
            continue;
        const double* m = inst.objectToWorld;
        instanceTable.push_back(instanceRecord(inst, materials.size()));
        instanceTable.back().linkMask = links(inst.linkMask);

        if (moving)
        {
            MTLIndirectAccelerationStructureMotionInstanceDescriptor desc{};
            desc.options = MTLAccelerationStructureInstanceOptionOpaque |
                           MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
            desc.userID = uint32_t(movingDescriptors.size());
            desc.accelerationStructureID = _meshes.at(scene.meshes[inst.mesh].get()).blas.gpuResourceID;
            desc.motionTransformsStartIndex = inst.motionOffset;
            desc.motionTransformsCount = inst.motionKeys;
            if (inst.motionKeys < 2)
            {
                desc.motionTransformsStartIndex = uint32_t(motion.size() / 12);
                for (int row = 0; row < 4; ++row)
                    for (int axis = 0; axis < 3; ++axis)
                        motion.push_back(float(m[row * 4 + axis]));
            }
            desc.motionStartTime = 0.0f;
            desc.motionEndTime = 1.0f;
            desc.motionStartBorderMode = desc.motionEndBorderMode = MTLMotionBorderModeClamp;
            movingDescriptors.push_back(desc);
            continue;
        }

        MTLIndirectAccelerationStructureInstanceDescriptor desc{};
        for (int col = 0; col < 4; ++col)
            desc.transformationMatrix.columns[col] = MTLPackedFloat3Make(
                float(m[col * 4 + 0]), float(m[col * 4 + 1]), float(m[col * 4 + 2]));
        desc.options = MTLAccelerationStructureInstanceOptionOpaque |
                       MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
        desc.intersectionFunctionTableOffset = 0;
        desc.userID = uint32_t(descriptors.size());
        desc.accelerationStructureID =
            _meshes.at(scene.meshes[inst.mesh].get()).blas.gpuResourceID;
        descriptors.push_back(desc);
    }

    _sceneFeatures = 0;
    _sceneHasCutouts = sceneHasCutouts(materials);
    _sceneNested = sceneHasPriorities(scene);
    _solids = solidExtent(scene, materials);
    _materialKinds = uint32_t(bsdfKinds(materials, UCR_METAL_BSDF_KINDS));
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
    if (_sceneHasCutouts)
        _sceneFeatures |= UCR_FEATURE_CUTOUTS;
    if (_sceneNested)
        _sceneFeatures |= UCR_FEATURE_NESTED;
    if (moving)
        _sceneFeatures |= UCR_FEATURE_MOTION;
    if (links.groups() > 1)
        _sceneFeatures |= UCR_FEATURE_SHADOW_GROUPS;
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
    if (_solids.reach > 0.0f)
        _sceneFeatures |= UCR_FEATURE_SOLIDS;
    if (hasLightChoice(scene))
        _sceneFeatures |= UCR_FEATURE_LIGHT_CHOICE;
    if (scene.emitters.size() >= UCR_LIGHTS_WEIGHED_FROM && scene.emitters.size() <= UCR_LIGHTS_WEIGHED_IN_TURN)
        _sceneFeatures |= UCR_FEATURE_FEW_EMITTERS;
    // Something hidden from the camera or matte goes by the bit of the links, as there are no more.
    const auto isMatte = [](const auto& inst) { return inst.matte; };
    if (scene.hidesFromCamera || std::any_of(scene.instances.begin(), scene.instances.end(), isMatte) ||
        std::any_of(scene.volumeInstances.begin(), scene.volumeInstances.end(), isMatte))
        _sceneFeatures |= UCR_FEATURE_LIGHT_LINKS;
    for (const UcrEmitterGpu& e : scene.emitters)
        if (e.light == UCR_NO_EMITTER)
        {
            _sceneFeatures |= UCR_FEATURE_EMITTERS;
            break;
        }
    if (scene.sampledLightCount - scene.infiniteLightCount > UCR_LIGHTS_TESTED_IN_TURN)
        _sceneFeatures |= UCR_FEATURE_LIGHT_WALK;

    _meshTable =
        makeBuffer(meshTable.data(), meshTable.size() * sizeof(UcrMeshGpu), @"mesh table");
    _instanceTable = makeBuffer(instanceTable.data(),
                                instanceTable.size() * sizeof(UcrInstanceGpu), @"instance table");
    _materialTable = makeBuffer(materials.data(), materials.size() * sizeof(UcrMaterialGpu),
                                @"material table");
    _materialCode = makeBuffer(scene.materialCode.data(),
                               scene.materialCode.size() * sizeof(UcrInstr), @"material code");
    _materialConstants =
        makeBuffer(scene.materialConstants.data(),
                   scene.materialConstants.size() * sizeof(float), @"material constants");
    std::vector<UcrLightGpu> lights = scene.lights;
    for (UcrLightGpu& light : lights)
    {
        light.lightLinkMask = links(light.lightLinkMask);
        light.shadowLinkMask = links(light.shadowLinkMask);
    }
    _lightTable = makeBuffer(lights.data(), lights.size() * sizeof(UcrLightGpu), @"lights");
    _lightData = makeBuffer(scene.lightData.data(), scene.lightData.size() * sizeof(float), @"light data");
    _lightTree = makeBuffer(scene.lightTree.data(), scene.lightTree.size() * sizeof(UcrLightTreeNodeGpu),
                            @"light tree");
    _emitters = makeBuffer(scene.emitters.data(), scene.emitters.size() * sizeof(UcrEmitterGpu), @"emitters");
    _instanceCount = uint32_t(instanceTable.size());
    _instanceMotion = makeBuffer(motion.data(), motion.size() * sizeof(float), @"instance motion");
    if (!buildVolumes(scene, links))
        return false;
    std::vector<uint32_t> cryptoIds;
    cryptoIds.reserve(scene.instances.size() * UCR_CRYPTO_LAYERS);
    for (const InstanceDesc& inst : scene.instances)
        cryptoIds.insert(cryptoIds.end(), inst.cryptoIds, inst.cryptoIds + UCR_CRYPTO_LAYERS);
    _cryptoIds = makeBuffer(cryptoIds.data(), cryptoIds.size() * sizeof(uint32_t), @"cryptomatte ids");
    _tlas.clear();
    _tlasTable = nil;
    _instanceDescriptors = nil;
    if (!_meshTable || !_instanceTable || !_materialTable || !_lightTable || !_lightData || !_lightTree || !_emitters ||
        !_cryptoIds || !_instanceMotion ||
        !_materialCode || !_materialConstants)
        return false;
    if (instanceTable.empty())
    {
        updateResidency();
        [_residency commit];
        return true;
    }

    const size_t stride = moving ? sizeof(MTLIndirectAccelerationStructureMotionInstanceDescriptor)
                                 : sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    // The groups' descriptors one after the other, the same but for their masks.
    const uint32_t groups = links.groups();
    const size_t groupBytes = instanceTable.size() * stride;
    _instanceDescriptors = makeBuffer(nullptr, groups * groupBytes, @"instance descriptors");
    if (!_instanceDescriptors)
        return false;
    for (uint32_t g = 0; g < groups; ++g)
    {
        for (size_t i = 0; i < instanceTable.size(); ++i)
            (moving ? movingDescriptors[i].mask : descriptors[i].mask) =
                ucr_shadow_group_mask(instanceTable[i].linkMask, g);
        std::memcpy(static_cast<char*>(_instanceDescriptors.contents) + g * groupBytes,
                    moving ? static_cast<const void*>(movingDescriptors.data()) : descriptors.data(), groupBytes);
    }
    MTL4InstanceAccelerationStructureDescriptor* descriptor =
        [MTL4InstanceAccelerationStructureDescriptor new];
    descriptor.instanceDescriptorBuffer = MTL4BufferRangeMake(_instanceDescriptors.gpuAddress, groupBytes);
    descriptor.instanceDescriptorStride = stride;
    descriptor.instanceCount = instanceTable.size();
    descriptor.instanceDescriptorType = moving ? MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion
                                               : MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    if (moving)
    {
        descriptor.motionTransformBuffer = MTL4BufferRangeMake(_instanceMotion.gpuAddress, _instanceMotion.length);
        descriptor.motionTransformCount = motion.size() / 12;
        descriptor.motionTransformType = MTLTransformTypePackedFloat4x3;
        descriptor.motionTransformStride = 12 * sizeof(float);
    }

    const MTLAccelerationStructureSizes sizes =
        [_device accelerationStructureSizesWithDescriptor:descriptor];
    id<MTLBuffer> scratch =
        [_device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16)
                             options:MTLResourceStorageModePrivate];
    if (!scratch)
        return false;
    std::vector<MTLResourceID> ids;
    for (uint32_t g = 0; g < groups; ++g)
    {
        id<MTLAccelerationStructure> tlas =
            [_device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        if (!tlas)
            return false;
        _tlas.push_back(tlas);
        ids.push_back(tlas.gpuResourceID);
    }
    if (groups > 1 &&
        !(_tlasTable = makeBuffer(ids.data(), ids.size() * sizeof(MTLResourceID), @"acceleration structures")))
        return false;

    updateResidency();
    [_residency addAllocation:scratch];
    [_residency commit];
    // One submission each, so that they can share the scratch memory.
    bool ok = true;
    for (uint32_t g = 0; ok && g < groups; ++g)
    {
        id<MTLAccelerationStructure> tlas = _tlas[g];
        descriptor.instanceDescriptorBuffer =
            MTL4BufferRangeMake(_instanceDescriptors.gpuAddress + g * groupBytes, groupBytes);
        ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
            [encoder buildAccelerationStructure:tlas
                                     descriptor:descriptor
                                  scratchBuffer:MTL4BufferRangeMake(scratch.gpuAddress,
                                                                    scratch.length)];
        });
    }
    [_residency removeAllocation:scratch];
    [_residency commit];
    return ok;
}

bool MetalDevice::buildScene()
{
    if (!_scene || _scene->version == _builtVersion)
        return true;
    @autoreleasepool
    {
        if (!buildTextures(*_scene) || !buildMeshes(*_scene) || !buildInstances(*_scene))
            return false;
    }
    _builtVersion = _scene->version;
    _pipelines.requestPathTrace(uses((_gathers ? UCR_FEATURE_AOVS : 0u) | (_guided ? UCR_FEATURE_GUIDING : 0u)));
    return true;
}

bool MetalDevice::resizeFilm(int width, int height)
{
    const size_t pixels = size_t(width) * size_t(height);
    id<MTLBuffer> accum = makeBuffer(nullptr, pixels * 4 * sizeof(float), @"film accumulation");
    id<MTLBuffer> color = makeBuffer(nullptr, pixels * 4 * sizeof(float), @"film color");
    id<MTLBuffer> depth = makeBuffer(nullptr, pixels * sizeof(float), @"film depth");
    id<MTLBuffer> primId = makeBuffer(nullptr, pixels * sizeof(int32_t), @"film primId");
    id<MTLBuffer> instanceId = makeBuffer(nullptr, pixels * sizeof(int32_t), @"film instanceId");
    id<MTLBuffer> elementId = makeBuffer(nullptr, pixels * sizeof(int32_t), @"film elementId");
    id<MTLBuffer> accumHalf = makeBuffer(nullptr, pixels * 4 * sizeof(float), @"film half accumulation");
    id<MTLBuffer> pixelCount = makeBuffer(nullptr, pixels * sizeof(uint32_t), @"film sample counts");
    id<MTLBuffer> below = makeBuffer(nullptr, pixels, @"film below threshold");
    const uint32_t tilesX = uint32_t((width + int(kGroupWidth) - 1) / int(kGroupWidth));
    const uint32_t tilesY = uint32_t((height + int(kGroupHeight) - 1) / int(kGroupHeight));
    const uint32_t totalTiles = std::max(1u, tilesX * tilesY);
    id<MTLBuffer> activeTiles = makeBuffer(nullptr, size_t(totalTiles) * sizeof(uint32_t), @"film active tiles");
    if (!_activeCounter)
        _activeCounter = makeBuffer(nullptr, 16 * sizeof(uint32_t), @"film active counters");
    if (!accum || !color || !depth || !primId || !instanceId || !elementId || !accumHalf ||
        !pixelCount || !below || !activeTiles || !_activeCounter)
        return false;
    _accumHalf = accumHalf;
    _pixelCount = pixelCount;
    _belowThreshold = below;
    _activeTiles = activeTiles;
    _cascades = nil;
    _survivors = nil;
    _totalTileCount = totalTiles;
    _activeTileCount = totalTiles;
    _accum = accum;
    _color = color;
    _depth = depth;
    _primId = primId;
    _instanceId = instanceId;
    _elementId = elementId;
    _width = width;
    _height = height;
    updateResidency();
    [_residency commit];
    return true;
}

bool MetalDevice::prepareAovs(const FrameRequest& request)
{
    const size_t pixels = size_t(_width) * size_t(_height);
    UcrAovFrame frame = aovFrame(request);
    const uint32_t layers = frame.cryptoLayers, count = frame.channelCount;
    const size_t filmBytes = pixels * count * 4 * sizeof(float);
    const size_t cryptoBytes = pixels * layers * UCR_CRYPTO_SLOTS * sizeof(UcrCryptoSlot);
    const size_t held = (_aovFilm ? _aovFilm.length : 0) + (_aovCrypto ? _aovCrypto.length : 0);
    bool changed = false;
    if (!_aovFilm || _aovFilm.length != std::max<size_t>(filmBytes, 16) || !_aovCrypto ||
        _aovCrypto.length != std::max<size_t>(cryptoBytes, 16) || held == 0)
    {
        _aovFilm = _aovCrypto = nil;
        _aovFilm = makeBuffer(nullptr, filmBytes, @"film AOVs");
        _aovCrypto = makeBuffer(nullptr, cryptoBytes, @"film cryptomatte");
        changed = true;
    }
    if (!_aovLpeNext || request.lpes != _aovLpes)
    {
        static const LpeSet none{std::vector<uint16_t>(UCR_LPE_EVENTS, 0), {0}, {}};
        const LpeSet& set = request.lpes ? *request.lpes : none;
        _aovLpeNext = makeBuffer(set.next.data(), set.next.size() * sizeof(uint16_t), @"light path states");
        _aovLpeAccept = makeBuffer(set.accept.data(), set.accept.size() * sizeof(uint32_t), @"light path ends");
        _aovLpes = request.lpes;
        changed = true;
    }
    if (!_aovFilm || !_aovCrypto || !_aovLpeNext || !_aovLpeAccept)
        return false;
    if (changed)
    {
        updateResidency();
        [_residency commit];
    }

    const uint64_t addresses[] = {_aovFilm.gpuAddress, _aovCrypto.gpuAddress, _cryptoIds.gpuAddress,
                                  _aovLpeNext.gpuAddress, _aovLpeAccept.gpuAddress};
    std::memcpy(&frame.film, &addresses[0], sizeof(uint64_t));
    std::memcpy(&frame.crypto, &addresses[1], sizeof(uint64_t));
    std::memcpy(&frame.cryptoIds, &addresses[2], sizeof(uint64_t));
    std::memcpy(&frame.lpeNext, &addresses[3], sizeof(uint64_t));
    std::memcpy(&frame.lpeAccept, &addresses[4], sizeof(uint64_t));
    std::memcpy(_aovFrame.contents, &frame, sizeof(frame));
    _aovCount = count;
    _aovCryptoMask = request.cryptoMask;
    return true;
}

bool MetalDevice::buildVolumes(const SceneDesc& scene, const LinkOrder& links)
{
    std::unordered_map<const VolumeDesc*, id<MTLBuffer>> volumes;
    for (const std::shared_ptr<const VolumeDesc>& volume : scene.volumes)
    {
        id<MTLBuffer> __strong& buffer = volumes[volume.get()];
        if (const auto known = _volumes.find(volume.get()); known != _volumes.end())
            buffer = known->second;
        if (buffer)
            continue;
        std::shared_ptr<const VolumeDesc> owner = volume;
        buffer = [_device newBufferWithBytesNoCopy:volume->block
                                            length:volume->blockSize
                                           options:MTLResourceStorageModeShared
                                       deallocator:^(void*, NSUInteger) { (void)owner; }];
        if (!buffer)
            return false;
        buffer.label = @"volume";
    }
    _volumes = std::move(volumes);

    std::vector<UcrVolumeGpu> table;
    for (const VolumeInstanceDesc& inst : scene.volumeInstances)
    {
        const VolumeDesc& volume = *scene.volumes[inst.volume];
        const uint64_t base = _volumes.at(&volume).gpuAddress;
        const auto at = [&](const void* p) { return base + uint64_t(static_cast<const char*>(p) - static_cast<const char*>(volume.block)); };
        UcrVolumeGpu gpu;
        if (!volumeRecord(volume, inst, &gpu))
            continue;
        gpu.linkMask = links(inst.linkMask);
        gpu.index = reinterpret_cast<const uint32_t*>(at(volume.index));
        gpu.majorants = reinterpret_cast<const float*>(at(volume.majorants));
        gpu.data = reinterpret_cast<const uint16_t*>(at(volume.data));
        table.push_back(gpu);
    }
    _volumeCount = uint32_t(table.size());
    _volumeTable = makeBuffer(table.data(), table.size() * sizeof(UcrVolumeGpu), @"volume table");
    return _volumeTable != nil;
}

void MetalDevice::updateResidency()
{
    [_residency removeAllAllocations];
    auto add = [this](id<MTLAllocation> allocation) {
        if (allocation)
            [_residency addAllocation:allocation];
    };
    for (const auto& entry : _meshes)
    {
        add(entry.second.data);
        add(entry.second.frame);
        add(entry.second.primvarTable);
        add(entry.second.blas);
    }
    add(_params);
    add(_blueNoise);
    add(_meshTable);
    add(_instanceTable);
    add(_materialTable);
    add(_materialCode);
    add(_materialConstants);
    add(_textureTable);
    for (const auto& entry : _textures)
        add(entry.second);
    add(_lightTable);
    add(_lightData);
    add(_lightTree);
    add(_emitters);
    add(_guideKeys);
    add(_guideTrain);
    add(_guideCounts);
    add(_guideModel);
    add(_instanceDescriptors);
    add(_instanceMotion);
    add(_volumeTable);
    for (const auto& entry : _volumes)
        add(entry.second);
    for (id<MTLAccelerationStructure> tlas : _tlas)
        add(tlas);
    add(_tlasTable);
    add(_accum);
    add(_color);
    add(_depth);
    add(_primId);
    add(_instanceId);
    add(_elementId);
    add(_accumHalf);
    add(_pixelCount);
    add(_belowThreshold);
    add(_activeCounter);
    add(_activeTiles);
    add(_cascades);
    add(_survivors);
    add(_aovFrame);
    add(_aovFilm);
    add(_aovCrypto);
    add(_aovLpeNext);
    add(_aovLpeAccept);
    add(_cryptoIds);
    add(_previousInstances);
    add(_capture);
    add(_reuseFrame);
    add(_cacheFrame);
    add(_cacheParameters);
    add(_cacheGradients);
    add(_cacheMoments);
    add(_cacheSamples);
    std::vector<id<MTLAllocation>> interactive;
    _interactive->allocations(&interactive);
    for (id<MTLAllocation> allocation : interactive)
        add(allocation);
}

void MetalDevice::bindScene()
{
    [_arguments setAddress:_params.gpuAddress atIndex:kSlotParams];
    [_arguments setAddress:_aovFrame.gpuAddress atIndex:kSlotAovs];
    [_arguments setAddress:_meshTable.gpuAddress atIndex:kSlotMeshes];
    [_arguments setAddress:_instanceTable.gpuAddress atIndex:kSlotInstances];
    [_arguments setAddress:_materialTable.gpuAddress atIndex:kSlotMaterials];
    [_arguments setAddress:_materialCode.gpuAddress atIndex:kSlotMaterialCode];
    [_arguments setAddress:_materialConstants.gpuAddress atIndex:kSlotMaterialConstants];
    [_arguments setAddress:_textureTable.gpuAddress atIndex:kSlotTextures];
    [_arguments setAddress:_lightTable.gpuAddress atIndex:kSlotLights];
    [_arguments setAddress:_lightData.gpuAddress atIndex:kSlotLightData];
    [_arguments setAddress:_lightTree.gpuAddress atIndex:kSlotLightTree];
    [_arguments setAddress:_emitters.gpuAddress atIndex:kSlotEmitters];
    [_arguments setAddress:_instanceMotion.gpuAddress atIndex:kSlotMotion];
    [_arguments setAddress:_volumeTable.gpuAddress atIndex:kSlotVolumes];
    if (_tlasTable)
        [_arguments setAddress:_tlasTable.gpuAddress atIndex:kSlotAccel];
    else if (!_tlas.empty())
        [_arguments setResource:_tlas.front().gpuResourceID atBufferIndex:kSlotAccel];
}
bool MetalDevice::prepareInteractive(int width, int height, float scale)
{
    _pipelines.requestPathTrace({UCR_FEATURE_METAL_GENERIC | UCR_FEATURE_INTERACTIVE, 0u});
    _pipelines.requestPathTrace(uses(UCR_FEATURE_INTERACTIVE));
    if (samplesLights())
    {
        _pipelines.requestPathTrace({UCR_FEATURE_METAL_GENERIC | UCR_FEATURE_INTERACTIVE | UCR_FEATURE_REUSE, 0u});
        _pipelines.requestPathTrace(uses(UCR_FEATURE_INTERACTIVE | UCR_FEATURE_REUSE));
    }
    if (_pendingInteractive && _pendingInteractive->done)
    {
        _interactive = _pendingInteractive->frame;
        _pendingInteractive = nullptr;
        _interactiveHistory = false;
        updateResidency();
        [_residency commit];
    }
    if (_interactive->matches(width, height, scale))
        return _interactive->ready();
    if (!_pendingInteractive)
    {
        auto pending = std::make_shared<PendingInteractive>();
        _pendingInteractive = pending;
        id<MTLDevice> device = _device;
        id<MTL4Compiler> compiler = _compiler;
        dispatch_group_async(_background, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool
            {
                pending->frame->make(device, compiler, width, height, scale);
                pending->done = true;
            }
        });
    }
    return false;
}


// Reservoirs for the interactive frame's size, and the kernel's table of them.
bool MetalDevice::prepareReuse()
{
    if (_reuseFrame && _interactive->reservoirs[0])
        return true;
    const size_t bytes = _interactive->inputWidth() * _interactive->inputHeight() * sizeof(UcrReservoir);
    if (!_reuseFrame)
        _reuseFrame = makeBuffer(nullptr, sizeof(UcrReuseFrame), @"light sample reuse");
    for (id<MTLBuffer> __strong& buffer : _interactive->reservoirs)
    {
        buffer = [_device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        buffer.label = @"reservoirs";
    }
    _reuseHistory = false;
    updateResidency();
    [_residency commit];
    return _reuseFrame && _interactive->reservoirs[0] && _interactive->reservoirs[1];
}

bool MetalDevice::prepareCache()
{
    const size_t samples = _interactive->inputWidth() / UCR_CACHE_BLOCK * (_interactive->inputHeight() / UCR_CACHE_BLOCK);
    if (samples == 0)
        return false;
    if (_cacheSamples.length >= samples * sizeof(UcrCacheSample))
        return true;
    if (!_cacheFrame)
    {
        const std::vector<float> parameters = initialCacheParameters();
        const std::vector<float> zero(UCR_CACHE_PARAMETERS * 2, 0.0f);
        const size_t bytes = parameters.size() * sizeof(float);
        _cacheParameters = makeBuffer(parameters.data(), bytes, @"radiance cache");
        _cacheGradients = makeBuffer(zero.data(), bytes, @"radiance cache gradients");
        _cacheMoments = makeBuffer(zero.data(), bytes * 2, @"radiance cache moments");
        _cacheFrame = makeBuffer(nullptr, sizeof(UcrCacheFrame), @"radiance cache frame");
        _cacheStep = 0;
    }
    _cacheSamples = makeBuffer(nullptr, samples * sizeof(UcrCacheSample), @"radiance cache samples");
    updateResidency();
    [_residency commit];
    return _cacheFrame && _cacheParameters && _cacheGradients && _cacheMoments && _cacheSamples;
}

bool MetalDevice::renderInteractive(const FrameRequest& request)
{
    noteFrame(frameParams(request), request);
    bool ready = prepareInteractive(request.width, request.height, request.interactiveScale);
    if (!ready && request.interactiveCapture)
    {
        // A capture waits for the scaler, which takes a second or more to make the first time.
        dispatch_group_wait(_background, DISPATCH_TIME_FOREVER);
        ready = prepareInteractive(request.width, request.height, request.interactiveScale);
    }
    if (!ready)
        return false;
    const bool reuse = request.interactiveReuse && samplesLights() && prepareReuse();
    const bool cache = request.interactiveCache && prepareCache();
    id<MTLComputePipelineState> pipeline =
        _pipelines.pathTrace(uses(UCR_FEATURE_INTERACTIVE | (reuse ? UCR_FEATURE_REUSE : 0u) |
                                  (cache ? UCR_FEATURE_CACHE : 0u)));
    id<MTLComputePipelineState> gradient = cache ? _pipelines.plain(@"ucr_cache_gradient_kernel") : nil;
    id<MTLComputePipelineState> update = cache ? _pipelines.plain(@"ucr_cache_update_kernel") : nil;
    id<MTLComputePipelineState> present = _pipelines.plain(@"ucr_present_kernel");
    if (!pipeline || !present)
        return false;

    UcrFrameParams params = frameParams(request);
    interactiveParams(params, _interactive->inputWidth(), _interactive->inputHeight());
    // A capture is traced through pixel centres and kept as it is.
    const bool capture = request.interactiveCapture;
    if (capture)
    {
        params.flags |= UCR_FRAME_CAPTURE;
        const size_t bytes = size_t(params.width) * size_t(params.height) * sizeof(UcrInteractiveCapture);
        if (_capture.length < bytes)
        {
            _capture = makeBuffer(nullptr, bytes, @"interactive capture");
            if (!_capture)
                return false;
            updateResidency();
            [_residency commit];
        }
    }
    else
        interactiveJitter(request.sampleIndex, params.jitter);
    if (!_interactiveHistory)
    {
        std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
        _previousInstances = _instanceTable;
        _previousInstanceCount = _instanceCount;
        _previousShadingVersion = _scene->shadingVersion;
    }
    std::memcpy(params.previousWorldToClip, _previousWorldToClip, sizeof(_previousWorldToClip));
    params.previousInstanceCount = _previousInstanceCount;
    // After an edit the frames before it say less: little less where prims moved (their
    // shadows and reflections did too), much less where materials or lights changed.
    if (_scene->shadingVersion != _previousShadingVersion)
        params.reactive = 0.9f;
    else if (_previousInstances != _instanceTable)
        params.reactive = 0.3f;
    std::memcpy(_params.contents, &params, sizeof(params));
    if (reuse)
    {
        UcrReuseFrame frame{};
        const uint64_t now = _interactive->reservoirs[0].gpuAddress, before = _interactive->reservoirs[1].gpuAddress;
        std::memcpy(&frame.now, &now, sizeof(now));
        std::memcpy(&frame.before, &before, sizeof(before));
        // Samples name lights by their place in the scene, and their weights are for the lights as they were.
        frame.history = _reuseHistory && _interactiveHistory && _scene->shadingVersion == _previousShadingVersion;
        // Measured (docs/ARCHITECTURE.md §11.3): more of either costs time and brings little.
        frame.candidates = 4;
        frame.neighbours = 1;
        frame.radius = 16.0f;
        frame.countLimit = 20.0f;
        std::memcpy(_reuseFrame.contents, &frame, sizeof(frame));
    }

    const NSUInteger cacheSamples =
        NSUInteger(params.width / UCR_CACHE_BLOCK) * NSUInteger(params.height / UCR_CACHE_BLOCK);
    if (cache)
    {
        UcrCacheFrame frame{};
        const uint64_t addresses[] = {_cacheParameters.gpuAddress, _cacheGradients.gpuAddress, _cacheMoments.gpuAddress,
                                      _cacheSamples.gpuAddress};
        static_assert(offsetof(UcrCacheFrame, samples) == 3 * sizeof(uint64_t), "four pointers first");
        std::memcpy(&frame, addresses, sizeof(addresses));
        // The eye: where the rays of the near plane's middle start.
        const float* m = params.clipToWorld;
        const float w = -m[11] + m[15];
        for (int k = 0; k < 3; ++k)
            frame.eye[k] = (-m[8 + k] + m[12 + k]) / w;
        frame.step = _cacheStep;
        frame.sampleCount = uint32_t(cacheSamples);
        frame.use = _cacheStep >= 16;
        frame.gridRate = 0.02f;
        frame.networkRate = 0.003f;
        std::memcpy(_cacheFrame.contents, &frame, sizeof(frame));
        ++_cacheStep;
    }

    bindScene();
    if (cache)
        [_arguments setAddress:_cacheFrame.gpuAddress atIndex:kSlotCache];
    if (reuse)
        [_arguments setAddress:_reuseFrame.gpuAddress atIndex:kSlotReuse];
    [_arguments setAddress:_interactive->depth.gpuAddress atIndex:kSlotDepth];
    [_arguments setAddress:_interactive->primId.gpuAddress atIndex:kSlotPrimId];
    [_arguments setAddress:_interactive->instanceId.gpuAddress atIndex:kSlotInstanceId];
    [_arguments setAddress:_interactive->elementId.gpuAddress atIndex:kSlotElementId];
    [_arguments setAddress:_previousInstances.gpuAddress atIndex:kSlotPreviousInstances];
    // Bound always; written only in a capture.
    [_arguments setAddress:(capture ? _capture : _params).gpuAddress atIndex:kSlotCapture];
    _interactive->bindTrace(_arguments);

    NSUInteger slot = 0;
    for (id<MTLBuffer> buffer : {_params, _color, _interactive->shown, _depth, _primId, _instanceId, _elementId,
                                 _interactive->depth, _interactive->primId, _interactive->instanceId,
                                 _interactive->elementId})
        [_presentArguments setAddress:buffer.gpuAddress atIndex:slot++];
    [_presentArguments setTexture:_interactive->image().gpuResourceID atIndex:0];
    [_presentArguments setTexture:_interactive->traced().gpuResourceID atIndex:1];

    const float* jitter = params.jitter;
    const bool reset = !_interactiveHistory;
    const MTLSize traced = MTLSizeMake(params.width, params.height, 1);
    const MTLSize output = MTLSizeMake(NSUInteger(_width), NSUInteger(_height), 1);
    const MTLSize group = MTLSizeMake(kGroupWidth, kGroupHeight, 1);
    const bool ok = submitCommands(^(id<MTL4CommandBuffer> commands) {
        id<MTL4ComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:_arguments];
        [encoder dispatchThreads:traced threadsPerThreadgroup:group];
        if (gradient && update)
        {
            for (id<MTLComputePipelineState> pass : {gradient, update})
            {
                [encoder barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                [encoder setComputePipelineState:pass];
                const NSUInteger threads = pass == gradient ? (cacheSamples + 31) / 32 * 32 : UCR_CACHE_PARAMETERS;
                [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        [encoder updateFence:_interactive->fence() afterEncoderStages:MTLStageDispatch];
        [encoder endEncoding];
        _interactive->encodeScaler(commands, request, jitter, reset);
        encoder = [commands computeCommandEncoder];
        [encoder waitForFence:_interactive->fence() beforeEncoderStages:MTLStageDispatch];
        [encoder setComputePipelineState:present];
        [encoder setArgumentTable:_presentArguments];
        [encoder dispatchThreads:output threadsPerThreadgroup:group];
        [encoder endEncoding];
    });
    if (!ok)
        return false;
    if (reuse)
        std::swap(_interactive->reservoirs[0], _interactive->reservoirs[1]);
    _reuseHistory = reuse;
    _interactiveHistory = true;
    _previousShadingVersion = _scene->shadingVersion;
    std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
    if (_previousInstances != _instanceTable)
    {
        _previousInstances = _instanceTable;
        _previousInstanceCount = _instanceCount;
    }
    _captureWidth = capture ? int(params.width) : 0;
    _captureHeight = capture ? int(params.height) : 0;
    _activePixels = -1;
    return true;
}

InteractiveCaptureView MetalDevice::interactiveCapture() const
{
    if (_captureWidth == 0 || !_capture)
        return {};
    return {_captureWidth, _captureHeight, static_cast<const UcrInteractiveCapture*>(_capture.contents)};
}

bool MetalDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0)
        return false;
    if (!buildScene())
        return false;
    if ((request.width != _width || request.height != _height) &&
        !resizeFilm(request.width, request.height))
        return false;

    _timed = false;
    if (request.interactive)
        return renderInteractive(request);
    const auto renderStart = std::chrono::steady_clock::now();

    // An image without AOVs frees the memory of the one before that had some.
    const bool gathering = !request.aovs.empty() || request.cryptoMask != 0u;
    if (gathering)
    {
        if (!prepareAovs(request))
            return false;
    }
    else if (_aovFilm)
    {
        _aovFilm = _aovCrypto = nil;
        _aovCount = _aovCryptoMask = 0;
        updateResidency();
        [_residency commit];
    }

    // Lazily allocate firefly re-weighting cascades only when requested.
    bool reweighting = request.fireflyReweight;
    if (reweighting && !_cascades)
    {
        const size_t bytes = size_t(_width) * size_t(_height) * UCR_FIREFLY_CASCADES * 4 * sizeof(float);
        _cascades = makeBuffer(nullptr, bytes, @"firefly cascades");
        if (_cascades)
        {
            updateResidency();
            [_residency commit];
        }
        else
            reweighting = false;
    }
    {
        const uint64_t cascadesAddress = reweighting ? _cascades.gpuAddress : 0ull;
        std::memcpy(&static_cast<UcrAovFrame*>(_aovFrame.contents)->cascades, &cascadesAddress, sizeof(uint64_t));
    }

    UcrFrameParams params = frameParams(request);
    const uint32_t lastSample = params.sampleIndex + params.samplesPerPixel;
    const uint32_t blendSamples = _interactiveHistory && _interactive->matches(_width, _height, request.interactiveScale)
                                      ? request.blendSamples
                                      : 0u;
    // One pass more than the fade needs, at the film's full share: pixels that stopped sampling
    // are not written again by the path tracer.
    const bool blending = blendSamples > 0u && params.sampleIndex < blendSamples;
    if (params.sampleIndex == 0)
        _activeTileCount = _totalTileCount;
    const bool compactTiles =
        params.sampleIndex > 0 && params.noiseThreshold > 0.0f && _activeTileCount > 0 && _activeTileCount < _totalTileCount;
    if (compactTiles)
        params.flags |= UCR_FRAME_COMPACT_TILES;
    if (blending)
        params.blend = std::min(1.0f, float(lastSample) / float(blendSamples));
    std::memcpy(_params.contents, &params, sizeof(params));

    bindScene();
    [_arguments setAddress:_accum.gpuAddress atIndex:kSlotAccum];
    [_arguments setAddress:_color.gpuAddress atIndex:kSlotColor];
    [_arguments setAddress:_depth.gpuAddress atIndex:kSlotDepth];
    [_arguments setAddress:_primId.gpuAddress atIndex:kSlotPrimId];
    [_arguments setAddress:_instanceId.gpuAddress atIndex:kSlotInstanceId];
    [_arguments setAddress:_elementId.gpuAddress atIndex:kSlotElementId];
    [_arguments setAddress:_accumHalf.gpuAddress atIndex:kSlotAccumHalf];
    [_arguments setAddress:_pixelCount.gpuAddress atIndex:kSlotPixelCount];
    [_arguments setAddress:_belowThreshold.gpuAddress atIndex:kSlotBelowThreshold];
    [_arguments setAddress:_activeCounter.gpuAddress atIndex:kSlotActivePixels];
    [_arguments setAddress:_activeTiles.gpuAddress atIndex:kSlotActiveTiles];
    [_arguments setAddress:_blueNoise.gpuAddress atIndex:kSlotBlueNoise];

    // Path guiding: its grid, emptied when the image starts again and otherwise refitted
    // before the samples that use it.
    bool guiding = request.pathGuiding;
    if (guiding && !_guideKeys)
    {
        const size_t cells = UCR_GUIDE_CELLS;
        _guideKeys = makeBuffer(nullptr, cells * sizeof(uint32_t), @"guide keys");
        _guideTrain = makeBuffer(nullptr, cells * UCR_GUIDE_STATS * sizeof(float), @"guide statistics");
        _guideCounts = makeBuffer(nullptr, cells * 2 * sizeof(float), @"guide counts");
        _guideModel = makeBuffer(nullptr, cells * UCR_GUIDE_MODEL * sizeof(float), @"guide models");
        if (!_guideKeys || !_guideTrain || !_guideCounts || !_guideModel)
        {
            _guideKeys = _guideTrain = _guideCounts = _guideModel = nil;
            NSLog(@"usdcc-render: could not allocate the path guiding grid");
        }
        else
        {
            updateResidency();
            [_residency commit];
        }
    }
    guiding = guiding && _guideKeys;
    id<MTLComputePipelineState> guidePipeline = nil;
    if (guiding)
    {
        [_arguments setAddress:_guideKeys.gpuAddress atIndex:kSlotGuideKeys];
        [_arguments setAddress:_guideTrain.gpuAddress atIndex:kSlotGuideTrain];
        [_arguments setAddress:_guideCounts.gpuAddress atIndex:kSlotGuideCounts];
        [_arguments setAddress:_guideModel.gpuAddress atIndex:kSlotGuideModel];
        const GuideStep step = guideStep(params);
        guidePipeline = step == GuideStep::Clear   ? _pipelines.plain(@"ucr_guide_clear_kernel")
                        : step == GuideStep::Build ? _pipelines.plain(@"ucr_guide_build_kernel")
                                                   : nil;
        guiding = step == GuideStep::None || guidePipeline != nil;
    }
    const MTLSize guideGrid = MTLSizeMake(UCR_GUIDE_CELLS, 1, 1);

    _gathers = gathering;
    _guided = guiding;
    noteFrame(params, request);
    PathTraceUses wanted = uses((guiding ? UCR_FEATURE_GUIDING : 0u) | (gathering ? UCR_FEATURE_AOVS : 0u));
    // A benchmark's choice of the materials' features, which are the reference BSDF's: the fast one
    // goes by the kinds of the scene's materials. Dispersion needs the wavelengths.
    if (((request.featuresOn | request.featuresOff) & UCR_FEATURE_MATERIAL_ALL) != 0u)
        wanted.kinds = 0u;
    wanted.features = (wanted.features | (request.featuresOn & UCR_FEATURE_MATERIAL_ALL)) &
                      ~uint64_t(request.featuresOff & UCR_FEATURE_MATERIAL_ALL);
    if ((request.featuresOn & UCR_FEATURE_DISPERSION) != 0u)
        wanted.features |= UCR_FEATURE_WAVELENGTHS;
    PathTraceUses variant = wanted;
    const uint32_t ablate = request.ablate & UCR_ABLATE_ALL;
    // The deep bounces in a dispatch of their own (kernel/integrator/survivors.h), in bands of the
    // image that one list has room for. Its two pipelines are asked for when the scene's own is
    // there, and until they are too a sample is one dispatch: nothing waits for them.
    const uint32_t bandStep = compactTiles ? UCR_SURVIVOR_CAPACITY / uint32_t(kGroupWidth * kGroupHeight)
                                           : UCR_SURVIVOR_CAPACITY / uint32_t(_width) / uint32_t(kGroupHeight) *
                                                 uint32_t(kGroupHeight);
    const bool lightPaths = std::any_of(request.aovs.begin(), request.aovs.end(),
                                        [](const UcrAovChannel& channel) { return channel.type == UCR_AOV_LPE; });
    bool deepPass = request.deepPass && params.samplesPerPixel == 1u && params.maxBounces > UCR_SURVIVOR_BOUNCE &&
                    !guiding && !lightPaths &&
                    params.debugView == UCR_DEBUG_VIEW_NONE && bandStep > 0u;
    const bool waits = request.exactPipeline || ablate != 0u;
    id<MTLComputePipelineState> pipeline = nil, restPipeline = nil, gridPipeline = nil;
    if (!deepPass && _survivors)
    {
        _survivors = nil;
        updateResidency();
        [_residency commit];
    }
    // Few paths are not worth it, and a sample has hardly more of them than the one before.
    if (params.sampleIndex == 0)
        _deepPaths = -1;
    deepPass = deepPass && (_deepPaths < 0 || _deepPaths >= int64_t(request.deepPassMin));
    if (deepPass && waits)
    {
        _pipelines.requestPathTrace(wanted, ablate);
        _pipelines.requestPathTrace(wanted, ablate | UCR_SURVIVORS_REST);
        pipeline = _pipelines.pathTrace(wanted, ablate | UCR_SURVIVORS_LIST, true, &variant);
        restPipeline = _pipelines.pathTrace(wanted, ablate | UCR_SURVIVORS_REST, true);
    }
    else
    {
        pipeline = _pipelines.pathTrace(wanted, ablate, request.exactPipeline, &variant);
        if (deepPass && variant == wanted)
        {
            id<MTLComputePipelineState> list = _pipelines.pathTraceIfReady(wanted, UCR_SURVIVORS_LIST);
            restPipeline = _pipelines.pathTraceIfReady(wanted, UCR_SURVIVORS_REST);
            if (list && restPipeline)
                pipeline = list;
            else
                restPipeline = nil;
        }
    }
    deepPass = deepPass && pipeline && restPipeline;
    if (deepPass)
    {
        gridPipeline = _pipelines.plain(@"ucr_survivor_grid_kernel");
        if (!_survivors)
        {
            const size_t entries = std::min(size_t(_width) * size_t(_height), size_t(UCR_SURVIVOR_CAPACITY));
            static_assert(sizeof(UcrSurvivor) == 128, "survivors.h says how large the list is");
            _survivors = makeBuffer(nullptr, entries * sizeof(UcrSurvivor), @"surviving paths");
            updateResidency();
            [_residency commit];
        }
        deepPass = gridPipeline && _survivors;
    }
    if (!deepPass && (restPipeline || !pipeline))
        pipeline = _pipelines.pathTrace(wanted, ablate, request.exactPipeline, &variant);
    if (!pipeline)
        return false;
    uint32_t* survivorNumbers = static_cast<uint32_t*>(_activeCounter.contents) + 2;
    {
        const uint64_t list = deepPass ? _survivors.gpuAddress : 0ull;
        const uint64_t numbers = deepPass ? _activeCounter.gpuAddress + 2 * sizeof(uint32_t) : 0ull;
        auto* frame = static_cast<UcrAovFrame*>(_aovFrame.contents);
        std::memcpy(&frame->survivors, &list, sizeof(uint64_t));
        std::memcpy(&frame->survivorNumbers, &numbers, sizeof(uint64_t));
        std::fill(survivorNumbers, survivorNumbers + UCR_SURVIVOR_NUMBERS, 0u);
        survivorNumbers[UCR_SURVIVOR_STEP] = bandStep;
    }
    const MTLGPUAddress survivorGrid = _activeCounter.gpuAddress + (2 + UCR_SURVIVOR_GRID) * sizeof(uint32_t);
    // A benchmark's timestamps around each pass of the frame, on the GPU's own clock.
    constexpr NSUInteger kMaxPasses = 7;
    if (request.profile >= 2 && !_timestamps)
    {
        MTL4CounterHeapDescriptor* heap = [MTL4CounterHeapDescriptor new];
        heap.type = MTL4CounterHeapTypeTimestamp;
        heap.count = kMaxPasses + 1;
        NSError* error = nil;
        _timestamps = [_device newCounterHeapWithDescriptor:heap error:&error];
        if (!_timestamps)
            NSLog(@"usdcc-render: no GPU timestamps: %@", error.localizedDescription);
    }
    id<MTL4CounterHeap> stamps = request.profile >= 2 ? _timestamps : nil;
    __block NSUInteger stampCount = 0;
    const char* passNames[kMaxPasses] = {};
    const char** passName = passNames;
    // Before the first pass and after each: pass k is between stamps k and k + 1.
    void (^stamp)(id<MTL4ComputeCommandEncoder>, const char*) = ^(id<MTL4ComputeCommandEncoder> encoder, const char* name) {
        if (!stamps || stampCount > kMaxPasses)
            return;
        if (stampCount > 0)
            passName[stampCount - 1] = name;
        [encoder writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:stamps atIndex:stampCount++];
    };
    if (stamps)
        [stamps invalidateCounterRange:NSMakeRange(0, kMaxPasses + 1)];
    _profiling = request.profile > 0;
    _captureTo = request.gpuTrace;
    const bool check = checksNoise(params);
    id<MTLComputePipelineState> errorPipeline = check ? _pipelines.plain(@"ucr_adaptive_error_kernel") : nil;
    id<MTLComputePipelineState> stopPipeline = check ? _pipelines.plain(@"ucr_adaptive_stop_kernel") : nil;
    const bool checking = errorPipeline && stopPipeline;
    if (checking)
    {
        auto* counters = static_cast<uint32_t*>(_activeCounter.contents);
        counters[0] = 0u;
        counters[1] = 0u;
    }

    id<MTLComputePipelineState> blendPipeline = blending ? _pipelines.plain(@"ucr_blend_kernel") : nil;
    id<MTLComputePipelineState> reweightPipeline =
        reweighting && !blending && params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT
            ? _pipelines.plain(@"ucr_reweight_kernel")
            : nil;
    if (blendPipeline)
    {
        NSUInteger slot = 0;
        for (id<MTLBuffer> buffer : {_params, _accum, _pixelCount, _interactive->shown, _color})
            [_presentArguments setAddress:buffer.gpuAddress atIndex:slot++];
    }
    else if (reweightPipeline)
    {
        NSUInteger slot = 0;
        for (id<MTLBuffer> buffer : {_params, _accum, _pixelCount, _cascades, _color})
            [_presentArguments setAddress:buffer.gpuAddress atIndex:slot++];
    }
    id<MTL4ArgumentTable> arguments = _arguments;
    const MTLSize grid = MTLSizeMake(NSUInteger(_width), NSUInteger(_height), 1);
    const MTLSize group = MTLSizeMake(kGroupWidth, kGroupHeight, 1);
    const MTLSize traceGrid =
        compactTiles ? MTLSizeMake(NSUInteger(_activeTileCount) * kGroupWidth, kGroupHeight, 1) : grid;
    const MTLSize stopGrid =
        MTLSizeMake(((NSUInteger(_width) + kGroupWidth - 1) / kGroupWidth) * kGroupWidth,
                    ((NSUInteger(_height) + kGroupHeight - 1) / kGroupHeight) * kGroupHeight, 1);
    const bool ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
        stamp(encoder, "");
        if (guidePipeline)
        {
            [encoder setComputePipelineState:guidePipeline];
            [encoder setArgumentTable:arguments];
            [encoder dispatchThreads:guideGrid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            stamp(encoder, "guide");
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:arguments];
        const uint32_t whole = compactTiles ? uint32_t(_activeTileCount) : uint32_t(_height);
        if (!deepPass)
            [encoder dispatchThreads:traceGrid threadsPerThreadgroup:group];
        for (uint32_t start = 0; deepPass && start < whole; start += bandStep)
        {
            void (^barrier)() = ^{
                [encoder barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
            };
            const NSUInteger band = std::min(bandStep, whole - start);
            if (start > 0)
            {
                barrier();
                [encoder setComputePipelineState:pipeline];
            }
            [encoder dispatchThreads:compactTiles ? MTLSizeMake(band * kGroupWidth, kGroupHeight, 1)
                                                  : MTLSizeMake(NSUInteger(_width), band, 1)
                threadsPerThreadgroup:group];
            barrier();
            // One band's passes are a benchmark's to tell apart; of several it gets the sum.
            if (whole <= bandStep)
                stamp(encoder, "pathTraceFirst");
            [encoder setComputePipelineState:gridPipeline];
            [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            barrier();
            if (whole <= bandStep)
                stamp(encoder, "survivorGrid");
            [encoder setComputePipelineState:restPipeline];
            [encoder dispatchThreadsWithIndirectBuffer:survivorGrid];
        }
        if (blendPipeline || reweightPipeline)
        {
            [encoder barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            stamp(encoder, "pathTrace");
            [encoder setComputePipelineState:blendPipeline ? blendPipeline : reweightPipeline];
            [encoder setArgumentTable:_presentArguments];
            [encoder dispatchThreads:grid threadsPerThreadgroup:group];
            [encoder setArgumentTable:arguments];
        }
        const char* last = blendPipeline ? "blend" : reweightPipeline ? "reweight" : "pathTrace";
        if (!checking)
        {
            stamp(encoder, last);
            return;
        }
        [encoder barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        stamp(encoder, last);
        [encoder setComputePipelineState:errorPipeline];
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        stamp(encoder, "adaptiveError");
        [encoder setComputePipelineState:stopPipeline];
        [encoder dispatchThreads:stopGrid threadsPerThreadgroup:group];
        stamp(encoder, "adaptiveStop");
    });
    _profiling = false;
    _captureTo.clear();
    if (!ok)
        return false;
    if (deepPass)
        _deepPaths = int64_t(survivorNumbers[UCR_SURVIVOR_TOTAL]);
    if (request.profile > 0)
    {
        _timing = FrameTiming{};
        _timing.wallMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - renderStart).count();
        // What render() did before the commands went to the GPU, the encoding included.
        _timing.encodeMs = std::chrono::duration<double, std::milli>(_committed - renderStart).count();
        _timing.gpuMs = _submitGpuMs;
        _timing.variant = variant.features;
        _timing.exactVariant = variant == wanted;
        if (deepPass)
            _timing.deepPaths = _deepPaths;
        if (stamps && stampCount > 1)
            if (NSData* data = [stamps resolveCounterRange:NSMakeRange(0, stampCount)])
            {
                const NSUInteger entry = [_device sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp];
                const double msPerTick = 1000.0 / double([_device queryTimestampFrequency]);
                const auto* bytes = static_cast<const uint8_t*>(data.bytes);
                for (NSUInteger i = 0; i + 1 < stampCount && (i + 2) * entry <= data.length; ++i)
                {
                    MTL4TimestampHeapEntry from, to;
                    std::memcpy(&from, bytes + i * entry, sizeof(from));
                    std::memcpy(&to, bytes + (i + 1) * entry, sizeof(to));
                    _timing.passes.push_back({passNames[i], double(to.timestamp - from.timestamp) * msPerTick});
                }
            }
        _timed = true;
    }
    if (checking)
    {
        const auto* counters = static_cast<const uint32_t*>(_activeCounter.contents);
        _activePixels = int64_t(counters[0]);
        _activeTileCount = counters[1];
    }
    else if (params.sampleIndex == 0)
        _activePixels = params.noiseThreshold > 0.0f ? int64_t(_width) * _height : -1;
    return true;
}

FilmView MetalDevice::film(uint32_t /*parts*/) const
{
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.color = _color ? static_cast<const float*>(_color.contents) : nullptr;
    view.depth = _depth ? static_cast<const float*>(_depth.contents) : nullptr;
    view.primId = _primId ? static_cast<const int32_t*>(_primId.contents) : nullptr;
    view.instanceId = _instanceId ? static_cast<const int32_t*>(_instanceId.contents) : nullptr;
    view.elementId = _elementId ? static_cast<const int32_t*>(_elementId.contents) : nullptr;
    view.pixelCount = _pixelCount ? static_cast<const uint32_t*>(_pixelCount.contents) : nullptr;
    view.aovs = _aovCount > 0 ? static_cast<const float*>(_aovFilm.contents) : nullptr;
    view.aovCount = _aovCount;
    view.crypto = _aovCryptoMask ? static_cast<const UcrCryptoSlot*>(_aovCrypto.contents) : nullptr;
    view.cryptoMask = _aovCryptoMask;
    return view;
}

}  // namespace

std::unique_ptr<Device> createMetalDevice(const DeviceOptions& options, std::string* reason)
{
    @autoreleasepool
    {
        if (@available(macOS 26.0, *))
        {
            auto device = std::make_unique<MetalDevice>();
            std::string why;
            if (!device->init(options, &why))
            {
                if (reason)
                    *reason = why;
                return nullptr;
            }
            return device;
        }
        if (reason)
            *reason = "Metal 4 requires macOS 26 or later";
        return nullptr;
    }
}

}  // namespace ucr
