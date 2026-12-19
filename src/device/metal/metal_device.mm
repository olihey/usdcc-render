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

#include "device/metal/interactive.h"
#include "device/metal/pipelines.h"

#include "kernel/film/film_types.h"
#include "kernel/scene/scene_types.h"

#if UCR_METAL_KERNELS_SOURCE
#include "ucr_metal_kernel_source.h"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ucr {
namespace {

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
    kSlotActivePixels = 18,
    kSlotLightData = 19,
    kSlotLightTree = 20,
    kSlotEmitters = 21,
    kSlotGuideKeys = 22,
    kSlotGuideTrain = 23,
    kSlotGuideCounts = 24,
    kSlotGuideModel = 25,
    kSlotPreviousInstances = 26,
    kSlotAovs = 27,
    kSlotMotion = 28,
    kSlotVolumes = 29,
    kSlotCount = 30,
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
    id<MTLBuffer> primvarTable = nil;  // UcrPrimvarGpu per primvar, pointing into data
    // Of a mesh that changes shape, where each key's vertices or control points are, then its radii.
    id<MTLBuffer> keyTable = nil;

    // Where the GPU finds an array of the mesh.
    template <class T>
    uint64_t address(const ArrayView<T>& array) const
    {
        return data.gpuAddress + uint64_t(reinterpret_cast<const char*>(array.data()) -
                                          static_cast<const char*>(desc->block));
    }
    id<MTLAccelerationStructure> blas = nil;
};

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
MTL4BufferRange keyRanges(const MeshEntry& entry, size_t run, uint64_t address, size_t count, size_t stride)
{
    const size_t keys = entry.desc->keys;
    MTL4BufferRange* ranges = static_cast<MTL4BufferRange*>(entry.keyTable.contents) + run * keys;
    for (size_t k = 0; k < keys; ++k)
        ranges[k] = MTL4BufferRangeMake(address + k * count * stride, count * stride);
    return MTL4BufferRangeMake(entry.keyTable.gpuAddress + run * keys * sizeof(MTL4BufferRange),
                               keys * sizeof(MTL4BufferRange));
}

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
struct MeshBuild
{
    MeshEntry entry;
    MTL4PrimitiveAccelerationStructureDescriptor* descriptor = nil;
    id<MTLBuffer> scratch = nil;
};

// Acceleration structures and scratch memory built at a time.
constexpr size_t kMeshBatchBytes = size_t(256) << 20;

class MetalDevice final : public Device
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
    FilmView film() const override;
    int64_t activePixels() const override { return _activePixels; }
    int backgroundWork() const override { return _pipelines.pending() + (_pendingInteractive ? 1 : 0); }
    size_t geometryBytes() const override
    {
        size_t bytes = 0;
        for (const auto& entry : _meshes)
            bytes += entry.second.data.length + entry.second.primvarTable.length + entry.second.blas.size;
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
    bool prepareMesh(const std::shared_ptr<const MeshDesc>& mesh, MeshBuild* build);
    bool buildBatch(std::vector<MeshBuild>& batch);
    bool buildInstances(const SceneDesc& scene);
    bool buildTextures(const SceneDesc& scene);
    bool buildVolumes(const SceneDesc& scene);
    bool resizeFilm(int width, int height);
    // The buffers and tables of the frame's AOVs, made again when it asks for others.
    bool prepareAovs(const FrameRequest& request);
    // Puts every allocation the device owns in the residency set; the caller commits it.
    void updateResidency();
    // Encodes work with encode, commits it and waits for it.
    bool submit(void (^encode)(id<MTL4ComputeCommandEncoder> encoder));
    bool submitCommands(void (^encode)(id<MTL4CommandBuffer> commands));
    // The part of the frame's parameters and bindings every path tracer variant takes.
    UcrFrameParams frameParams(const FrameRequest& request) const;
    void bindScene();
    bool renderInteractive(const FrameRequest& request);

    id<MTLDevice> _device = nil;
    id<MTL4CommandQueue> _queue = nil;
    id<MTL4CommandAllocator> _allocator = nil;
    id<MTL4CommandBuffer> _commandBuffer = nil;
    id<MTL4ArgumentTable> _arguments = nil;
    id<MTL4ArgumentTable> _presentArguments = nil;  // of the present and blend kernels
    id<MTLResidencySet> _residency = nil;
    id<MTLSharedEvent> _done = nil;
    uint64_t _doneValue = 0;

    id<MTL4Compiler> _compiler = nil;
    id<MTLLibrary> _library = nil;
    PipelineCache _pipelines;
    uint32_t _sceneFeatures = UCR_FEATURE_GENERIC;
    bool _sceneHasCutouts = false;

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
    id<MTLAccelerationStructure> _tlas = nil;
    uint32_t _instanceCount = 0;
    uint32_t _lightCount = 0;

    // The film. Shared storage: the CPU reads the finished images in place.
    id<MTLBuffer> _params = nil;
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
    id<MTLBuffer> _activeCounter = nil;
    int64_t _activePixels = -1;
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
    uint32_t _previousInstanceCount = 0;
    uint64_t _previousShadingVersion = 0;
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
    if (!options.kernelDirectory.empty())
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
    if (!_params || !_aovFrame)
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
    // Every submission is waited for, so the allocator's memory is free to reuse.
    [_allocator reset];
    [_commandBuffer beginCommandBufferWithAllocator:_allocator];
    encode(_commandBuffer);
    [_commandBuffer endCommandBuffer];

    id<MTL4CommandBuffer> buffers[] = {_commandBuffer};
    [_queue commit:buffers count:1];
    [_queue signalEvent:_done value:++_doneValue];
    return [_done waitUntilSignaledValue:_doneValue timeoutMS:kWaitTimeoutMs];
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
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                   width:NSUInteger(image->width)
                                                                  height:NSUInteger(image->height)
                                                               mipmapped:NO];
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
            [texture replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(image->width), NSUInteger(image->height))
                       mipmapLevel:0
                         withBytes:pixels->data()
                       bytesPerRow:NSUInteger(image->width) * image->bytesPerPixel()];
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

    // The scene's textures first, as the programs number them; the tiles of UDIM sets after.
    std::vector<UcrTextureGpu> table(scene.textures.size());
    for (size_t i = 0; i < scene.textures.size(); ++i)
    {
        const TextureDesc& t = scene.textures[i];
        if (t.tiles.empty())
        {
            table[i] = entryFor(t.image.get());
            continue;
        }
        int count = 0;
        for (const TextureDesc::Tile& tile : t.tiles)
            count = std::max(count, tile.index + 1);
        table[i] = UcrTextureGpu{};
        table[i].flags = UCR_TEXTURE_UDIM;
        table[i].udimFirst = uint32_t(table.size());
        table[i].udimCount = uint32_t(count);
        const size_t first = table.size();
        table.resize(first + size_t(count), UcrTextureGpu{});
        for (const TextureDesc::Tile& tile : t.tiles)
            table[first + size_t(tile.index)] = entryFor(tile.image.get());
    }
    _textureTable = makeBuffer(table.data(), std::max<size_t>(table.size(), 1) * sizeof(UcrTextureGpu),
                               @"texture table");
    _textureCount = uint32_t(table.size());
    return _textureTable != nil;
}

bool MetalDevice::buildMeshes(const SceneDesc& scene)
{
    // Drop what the scene no longer has.
    std::unordered_set<const MeshDesc*> wanted;
    for (const auto& mesh : scene.meshes)
        wanted.insert(mesh.get());
    for (auto it = _meshes.begin(); it != _meshes.end();)
        it = wanted.count(it->first) ? std::next(it) : _meshes.erase(it);

    // Acceleration structures for the new ones, in batches: what a batch builds takes about twice
    // the memory that is left of it, and its scratch memory on top.
    std::vector<MeshBuild> batch;
    size_t batchBytes = 0;
    for (const auto& mesh : scene.meshes)
    {
        if (_meshes.count(mesh.get()))
            continue;
        MeshBuild build;
        if (!prepareMesh(mesh, &build))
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
    return batch.empty() || buildBatch(batch);
}

bool MetalDevice::prepareMesh(const std::shared_ptr<const MeshDesc>& mesh, MeshBuild* build)
{
    MeshEntry& entry = build->entry;
    entry.desc = mesh;
    // The buffer keeps the mesh alive: it is the mesh's memory.
    std::shared_ptr<const MeshDesc> owner = mesh;
    entry.data = [_device newBufferWithBytesNoCopy:mesh->block
                                            length:mesh->blockSize
                                           options:MTLResourceStorageModeShared
                                       deallocator:^(void*, NSUInteger) { (void)owner; }];
    if (!entry.data)
        return false;
    entry.data.label = @"mesh";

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
    entry.blas = [_device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    build->scratch = [_device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16)
                                          options:MTLResourceStorageModePrivate];
    return entry.blas && build->scratch;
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

bool MetalDevice::buildInstances(const SceneDesc& scene)
{
    // The tables the kernel reads.
    std::vector<UcrMeshGpu> meshTable(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); ++i)
    {
        const MeshEntry& entry = _meshes.at(scene.meshes[i].get());
        UcrMeshGpu& gpu = meshTable[i];
        gpu = UcrMeshGpu{};
        gpu.positions = reinterpret_cast<const float*>(entry.address(entry.desc->positions));
        gpu.normals = reinterpret_cast<const float*>(entry.address(entry.desc->normals));
        gpu.triangles = reinterpret_cast<const uint32_t*>(entry.address(entry.desc->triangles));
        gpu.faceIds = reinterpret_cast<const int32_t*>(entry.address(entry.desc->faceIds));
        gpu.primvars = reinterpret_cast<const UcrPrimvarGpu*>(entry.primvarTable.gpuAddress);
        gpu.primvarCount = uint32_t(entry.desc->primvars.size());
        gpu.triangleCount = uint32_t(entry.desc->triangleCount());
        gpu.segments = reinterpret_cast<const uint32_t*>(entry.address(entry.desc->segments));
        gpu.controls = reinterpret_cast<const float*>(entry.address(entry.desc->controls));
        if (entry.desc->isCurves())
            gpu.flags |= UCR_MESH_CURVES | (entry.desc->spheres ? UCR_MESH_SPHERES : 0u) |
                         (entry.desc->segmentControls == 2 ? UCR_MESH_STRAIGHT : 0u);
        gpu.keys = entry.desc->keys;
        gpu.keyPositions = uint32_t(entry.desc->vertexCount());
        gpu.keyNormals = uint32_t(entry.desc->normals.size() / 3 / gpu.keys);
        gpu.keyControls = uint32_t(entry.desc->controls.size() / 4 / gpu.keys);
        if (!entry.desc->normals.empty())
            gpu.flags |= UCR_MESH_HAS_NORMALS;
        if (entry.desc->normalsPerCorner)
            gpu.flags |= UCR_MESH_NORMALS_PER_CORNER;
    }

    std::vector<UcrInstanceGpu> instanceTable;
    std::vector<MTLIndirectAccelerationStructureInstanceDescriptor> descriptors;
    // Where anything moves every instance has a motion descriptor and at least one key.
    std::vector<MTLIndirectAccelerationStructureMotionInstanceDescriptor> movingDescriptors;
    std::vector<float> motion;
    bool moving = !scene.motion.empty();
    for (const auto& mesh : scene.meshes)
        moving = moving || mesh->keys > 1;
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
        UcrInstanceGpu gpu{};
        // Row vectors to column vectors: row r of the 3x4 matrix is column r of Hydra's.
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c)
                gpu.objectToWorld[r * 4 + c] = float(m[c * 4 + r]);
        // For column vectors the normal matrix is inverse(A)^T with A = transpose(L), L being
        // Hydra's 3x3 part; that is inverse(L), read row by row.
        const double a = m[0], b = m[1], c = m[2];
        const double d = m[4], e = m[5], f = m[6];
        const double g = m[8], h = m[9], k = m[10];
        const double det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
        const double inv = std::abs(det) > 1e-30 ? 1.0 / det : 0.0;
        const double n[9] = {(e * k - f * h) * inv, (c * h - b * k) * inv, (b * f - c * e) * inv,
                             (f * g - d * k) * inv, (a * k - c * g) * inv, (c * d - a * f) * inv,
                             (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv};
        for (int i = 0; i < 9; ++i)
            gpu.normalToWorld[i] = float(n[i]);
        gpu.mesh = inst.mesh;
        gpu.material = inst.material < scene.materials.size() ? inst.material : 0;
        gpu.primId = inst.primId;
        gpu.instanceId = inst.instanceId;
        gpu.emitterOffset = inst.emitterOffset;
        gpu.linkMask = inst.linkMask;
        gpu.motionKeys = inst.motionKeys;
        gpu.motionOffset = inst.motionOffset;
        instanceTable.push_back(gpu);

        if (moving)
        {
            MTLIndirectAccelerationStructureMotionInstanceDescriptor desc{};
            desc.options = MTLAccelerationStructureInstanceOptionOpaque |
                           MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
            desc.mask = inst.linkMask;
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
        desc.mask = inst.linkMask;  // shadow rays of shadow-linked lights look for their category
        desc.intersectionFunctionTableOffset = 0;
        desc.userID = uint32_t(descriptors.size());
        desc.accelerationStructureID =
            _meshes.at(scene.meshes[inst.mesh].get()).blas.gpuResourceID;
        descriptors.push_back(desc);
    }

    std::vector<UcrMaterialGpu> materials = scene.materials;
    if (materials.empty())
        materials.push_back(defaultMaterial());
    _sceneFeatures = 0;
    _sceneHasCutouts = false;
    for (const UcrMaterialGpu& m : materials)
    {
        _sceneFeatures |= (m.flags >> UCR_MATERIAL_FEATURE_SHIFT) & UCR_FEATURE_MATERIAL_ALL;
        _sceneHasCutouts = _sceneHasCutouts || (m.flags & UCR_MATERIAL_HAS_OPACITY) != 0u;
    }
    if (_sceneHasCutouts)
        _sceneFeatures |= UCR_FEATURE_CUTOUTS;
    if (moving)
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
    }
    for (const UcrEmitterGpu& e : scene.emitters)
        if (e.light == UCR_NO_EMITTER)
        {
            _sceneFeatures |= UCR_FEATURE_EMITTERS;
            break;
        }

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
    _lightTable =
        makeBuffer(scene.lights.data(),
                   scene.lights.size() * sizeof(UcrLightGpu), @"lights");
    _lightCount = uint32_t(scene.lights.size());
    _lightData = makeBuffer(scene.lightData.data(), scene.lightData.size() * sizeof(float), @"light data");
    _lightTree = makeBuffer(scene.lightTree.data(), scene.lightTree.size() * sizeof(UcrLightTreeNodeGpu),
                            @"light tree");
    _emitters = makeBuffer(scene.emitters.data(), scene.emitters.size() * sizeof(UcrEmitterGpu), @"emitters");
    _instanceCount = uint32_t(instanceTable.size());
    _instanceMotion = makeBuffer(motion.data(), motion.size() * sizeof(float), @"instance motion");
    if (!buildVolumes(scene))
        return false;
    std::vector<uint32_t> cryptoIds;
    cryptoIds.reserve(scene.instances.size() * UCR_CRYPTO_LAYERS);
    for (const InstanceDesc& inst : scene.instances)
        cryptoIds.insert(cryptoIds.end(), inst.cryptoIds, inst.cryptoIds + UCR_CRYPTO_LAYERS);
    _cryptoIds = makeBuffer(cryptoIds.data(), cryptoIds.size() * sizeof(uint32_t), @"cryptomatte ids");
    _tlas = nil;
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
    _instanceDescriptors =
        makeBuffer(moving ? static_cast<const void*>(movingDescriptors.data()) : descriptors.data(),
                   instanceTable.size() * stride, @"instance descriptors");
    MTL4InstanceAccelerationStructureDescriptor* descriptor =
        [MTL4InstanceAccelerationStructureDescriptor new];
    descriptor.instanceDescriptorBuffer =
        MTL4BufferRangeMake(_instanceDescriptors.gpuAddress, _instanceDescriptors.length);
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
    _tlas = [_device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch =
        [_device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16)
                             options:MTLResourceStorageModePrivate];
    if (!_instanceDescriptors || !_tlas || !scratch)
        return false;

    updateResidency();
    [_residency addAllocation:scratch];
    [_residency commit];
    id<MTLAccelerationStructure> tlas = _tlas;
    const bool ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
        [encoder buildAccelerationStructure:tlas
                                 descriptor:descriptor
                              scratchBuffer:MTL4BufferRangeMake(scratch.gpuAddress,
                                                                scratch.length)];
    });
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
    _pipelines.requestPathTrace(_sceneFeatures);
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
    if (!_activeCounter)
        _activeCounter = makeBuffer(nullptr, sizeof(uint32_t), @"film active pixels");
    if (!accum || !color || !depth || !primId || !instanceId || !elementId || !accumHalf ||
        !pixelCount || !below || !_activeCounter)
        return false;
    _accumHalf = accumHalf;
    _pixelCount = pixelCount;
    _belowThreshold = below;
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
    uint32_t layers = 0;
    for (uint32_t k = 0; k < UCR_CRYPTO_LAYERS; ++k)
        layers += request.cryptoMask >> k & 1u;
    const uint32_t count = uint32_t(std::min<size_t>(request.aovs.size(), UCR_MAX_AOVS));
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

    UcrAovFrame frame{};
    const uint64_t addresses[] = {_aovFilm.gpuAddress, _aovCrypto.gpuAddress, _cryptoIds.gpuAddress,
                                  _aovLpeNext.gpuAddress, _aovLpeAccept.gpuAddress};
    std::memcpy(&frame.film, &addresses[0], sizeof(uint64_t));
    std::memcpy(&frame.crypto, &addresses[1], sizeof(uint64_t));
    std::memcpy(&frame.cryptoIds, &addresses[2], sizeof(uint64_t));
    std::memcpy(&frame.lpeNext, &addresses[3], sizeof(uint64_t));
    std::memcpy(&frame.lpeAccept, &addresses[4], sizeof(uint64_t));
    frame.channelCount = count;
    frame.cryptoMask = request.cryptoMask;
    frame.cryptoLayers = layers;
    for (int i = 0; i < 16; ++i)
        frame.worldToView[i] = float(request.worldToView[i]);
    for (uint32_t c = 0; c < count; ++c)
    {
        frame.channels[c] = request.aovs[c];
        if (request.aovs[c].type != UCR_AOV_LPE || frame.lpeCount == UCR_MAX_LPES || !request.lpes ||
            request.aovs[c].param >= request.lpes->start.size())
            continue;
        frame.lpeStart[frame.lpeCount] = request.lpes->start[request.aovs[c].param];
        frame.lpeChannel[frame.lpeCount++] = c;
    }
    std::memcpy(_aovFrame.contents, &frame, sizeof(frame));
    _aovCount = count;
    _aovCryptoMask = request.cryptoMask;
    return true;
}

bool MetalDevice::buildVolumes(const SceneDesc& scene)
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
        UcrVolumeGpu gpu{};
        gpu.index = reinterpret_cast<const uint32_t*>(at(volume.index));
        gpu.majorants = reinterpret_cast<const float*>(at(volume.majorants));
        gpu.data = reinterpret_cast<const uint16_t*>(at(volume.data));
        // Voxels to the world, whose inverse the kernels need; rows of m are for row vectors.
        double m[4][4] = {};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                for (int k = 0; k < 4; ++k)
                    m[r][c] += volume.gridToVolume[r * 4 + k] * inst.volumeToWorld[k * 4 + c];
        const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        if (!(std::abs(det) > 1e-300))
            continue;
        for (int r = 0; r < 3; ++r)
        {
            double offset = 0.0;
            for (int c = 0; c < 3; ++c)
            {
                // The inverse's element (c, r), which for column vectors is at row r, column c.
                const int a = (r + 1) % 3, b = (r + 2) % 3, d = (c + 1) % 3, e = (c + 2) % 3;
                const double inverse = (m[a][d] * m[b][e] - m[a][e] * m[b][d]) / det;
                gpu.worldToGrid[r * 4 + c] = float(inverse);
                offset -= m[3][c] * inverse;
            }
            gpu.worldToGrid[r * 4 + 3] = float(offset);
        }
        for (int k = 0; k < 3; ++k)
        {
            gpu.bricks[k] = volume.bricks[k];
            gpu.extinction[k] = volume.extinction[k];
            gpu.albedo[k] = volume.albedo[k];
            gpu.emission[k] = volume.emission[k];
        }
        gpu.channels = volume.channels();
        gpu.extinctionChannels = volume.extinctionChannels;
        gpu.scatteringChannels = volume.scatteringChannels;
        gpu.emissionChannels = volume.emissionChannels;
        gpu.anisotropy = volume.anisotropy;
        gpu.primId = inst.primId;
        gpu.instanceId = inst.instanceId;
        gpu.linkMask = inst.linkMask;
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
        add(entry.second.primvarTable);
        add(entry.second.blas);
    }
    add(_params);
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
    add(_tlas);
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
    add(_aovFrame);
    add(_aovFilm);
    add(_aovCrypto);
    add(_aovLpeNext);
    add(_aovLpeAccept);
    add(_cryptoIds);
    add(_previousInstances);
    std::vector<id<MTLAllocation>> interactive;
    _interactive->allocations(&interactive);
    for (id<MTLAllocation> allocation : interactive)
        add(allocation);
}

UcrFrameParams MetalDevice::frameParams(const FrameRequest& request) const
{
    UcrFrameParams params{};
    for (int i = 0; i < 16; ++i)
    {
        params.clipToWorld[i] = float(request.clipToWorld[i]);
        params.worldToClip[i] = float(request.worldToClip[i]);
    }
    for (int i = 0; i < 2; ++i)
    {
        params.ndcScale[i] = request.ndcScale[i];
        params.ndcOffset[i] = request.ndcOffset[i];
    }
    params.pixelOffsetX = request.pixelOffset[0];
    params.pixelOffsetY = request.pixelOffset[1];
    params.sampledLightCount = _scene ? _scene->sampledLightCount : 0u;
    params.infiniteLightCount = _scene ? _scene->infiniteLightCount : 0u;
    params.emitterCount = _scene ? uint32_t(_scene->emitters.size()) : 0u;
    params.lightCount = _lightCount;
    params.width = params.outputWidth = uint32_t(_width);
    params.height = params.outputHeight = uint32_t(_height);
    params.blend = 1.0f;
    params.sampleIndex = request.sampleIndex;
    params.samplesPerPixel = std::max<uint32_t>(request.samplesPerPixel, 1);
    params.maxBounces = request.maxBounces;
    params.clampIndirect = request.clampIndirect;
    params.glossyFilter = request.glossyFilter;
    params.seed = request.seed;
    params.instanceCount = _instanceCount;
    params.volumeCount = _volumeCount;
    params.debugView = request.debugView;
    const bool domeSeen = request.domeVisibleToCamera && !(_scene && _scene->domeIsDefault);
    params.flags = (domeSeen ? UCR_FRAME_DOME_VISIBLE_TO_CAMERA : 0u) | (_sceneHasCutouts ? UCR_FRAME_HAS_CUTOUTS : 0u);
    params.textureCount = _textureCount;
    params.noiseThreshold = std::max(request.noiseThreshold, 0.0f);
    params.minSamples = std::max<uint32_t>(request.minSamples, 2);
    params.maxSamples = request.maxSamples;
    params.frameTime = request.frameTime;
    params.cameraKeys = uint32_t(std::min<size_t>(request.cameraMotion.size() / 16, UCR_MAX_CAMERA_KEYS));
    std::copy_n(request.cameraMotion.begin(), params.cameraKeys * 16, params.cameraMotion);
    return params;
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
    if (_tlas)
        [_arguments setResource:_tlas.gpuResourceID atBufferIndex:kSlotAccel];
}
bool MetalDevice::prepareInteractive(int width, int height, float scale)
{
    _pipelines.requestPathTrace(UCR_FEATURE_GENERIC | UCR_FEATURE_INTERACTIVE);
    _pipelines.requestPathTrace(_sceneFeatures | UCR_FEATURE_INTERACTIVE);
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


bool MetalDevice::renderInteractive(const FrameRequest& request)
{
    if (!prepareInteractive(request.width, request.height, request.interactiveScale))
        return false;
    id<MTLComputePipelineState> pipeline = _pipelines.pathTrace(_sceneFeatures | UCR_FEATURE_INTERACTIVE);
    id<MTLComputePipelineState> present = _pipelines.plain(@"ucr_present_kernel");
    if (!pipeline || !present)
        return false;

    UcrFrameParams params = frameParams(request);
    params.width = uint32_t(_interactive->inputWidth());
    params.height = uint32_t(_interactive->inputHeight());
    params.ndcScale[0] *= float(_width) / float(params.width);
    params.ndcScale[1] *= float(_height) / float(params.height);
    params.samplesPerPixel = 1;
    params.cameraKeys = 0;
    params.debugView = UCR_DEBUG_VIEW_NONE;
    InteractiveFrame::jitter(request.sampleIndex, params.jitter);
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

    bindScene();
    [_arguments setAddress:_interactive->depth.gpuAddress atIndex:kSlotDepth];
    [_arguments setAddress:_interactive->primId.gpuAddress atIndex:kSlotPrimId];
    [_arguments setAddress:_interactive->instanceId.gpuAddress atIndex:kSlotInstanceId];
    [_arguments setAddress:_interactive->elementId.gpuAddress atIndex:kSlotElementId];
    [_arguments setAddress:_previousInstances.gpuAddress atIndex:kSlotPreviousInstances];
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
    _interactiveHistory = true;
    _previousShadingVersion = _scene->shadingVersion;
    std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
    if (_previousInstances != _instanceTable)
    {
        _previousInstances = _instanceTable;
        _previousInstanceCount = _instanceCount;
    }
    _activePixels = -1;
    return true;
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

    if (request.interactive)
        return renderInteractive(request);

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

    UcrFrameParams params = frameParams(request);
    const uint32_t lastSample = params.sampleIndex + params.samplesPerPixel;
    const uint32_t blendSamples = _interactiveHistory && _interactive->matches(_width, _height, request.interactiveScale)
                                      ? request.blendSamples
                                      : 0u;
    // One pass more than the fade needs, at the film's full share: pixels that stopped sampling
    // are not written again by the path tracer.
    const bool blending = blendSamples > 0u && params.sampleIndex < blendSamples;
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
        // The distributions change most in the first samples; later they are rebuilt every
        // eighth sample (the pass reads the whole grid), and once training ends
        // (UCR_GUIDE_TRAIN_SAMPLES) no more. Between rebuilds samples keep using the last ones,
        // which keeps each sample's pdfs consistent.
        const uint32_t s = params.sampleIndex, previous = s - std::min(s, params.samplesPerPixel);
        const bool clear = s == 0u;
        const bool build = s <= 32u || (previous < UCR_GUIDE_TRAIN_SAMPLES && s / 8u != previous / 8u);
        guidePipeline = clear ? _pipelines.plain(@"ucr_guide_clear_kernel")
                        : build ? _pipelines.plain(@"ucr_guide_build_kernel")
                                : nil;
        guiding = !(clear || build) || guidePipeline != nil;
    }
    const MTLSize guideGrid = MTLSizeMake(UCR_GUIDE_CELLS, 1, 1);

    id<MTLComputePipelineState> pipeline =
        _pipelines.pathTrace(_sceneFeatures | (guiding ? UCR_FEATURE_GUIDING : 0u) |
                             (gathering ? UCR_FEATURE_AOVS : 0u));
    if (!pipeline)
        return false;
    // Which pixels may stop: checked at even sample counts from minSamples on, every fourth
    // sample, as the check costs two passes over the film.
    const uint32_t samplesAfter = params.sampleIndex + params.samplesPerPixel;
    const bool check = params.noiseThreshold > 0.0f && samplesAfter >= params.minSamples &&
                       samplesAfter % 4u == 0u;
    id<MTLComputePipelineState> errorPipeline = check ? _pipelines.plain(@"ucr_adaptive_error_kernel") : nil;
    id<MTLComputePipelineState> stopPipeline = check ? _pipelines.plain(@"ucr_adaptive_stop_kernel") : nil;
    const bool checking = errorPipeline && stopPipeline;
    if (checking)
        *static_cast<uint32_t*>(_activeCounter.contents) = 0u;

    id<MTLComputePipelineState> blendPipeline = blending ? _pipelines.plain(@"ucr_blend_kernel") : nil;
    if (blendPipeline)
    {
        NSUInteger slot = 0;
        for (id<MTLBuffer> buffer : {_params, _accum, _pixelCount, _interactive->shown, _color})
            [_presentArguments setAddress:buffer.gpuAddress atIndex:slot++];
    }
    id<MTL4ArgumentTable> arguments = _arguments;
    const MTLSize grid = MTLSizeMake(NSUInteger(_width), NSUInteger(_height), 1);
    const MTLSize group = MTLSizeMake(kGroupWidth, kGroupHeight, 1);
    const bool ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
        if (guidePipeline)
        {
            [encoder setComputePipelineState:guidePipeline];
            [encoder setArgumentTable:arguments];
            [encoder dispatchThreads:guideGrid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:arguments];
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        if (blendPipeline)
        {
            [encoder barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            [encoder setComputePipelineState:blendPipeline];
            [encoder setArgumentTable:_presentArguments];
            [encoder dispatchThreads:grid threadsPerThreadgroup:group];
            [encoder setArgumentTable:arguments];
        }
        if (!checking)
            return;
        [encoder barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        [encoder setComputePipelineState:errorPipeline];
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
        [encoder setComputePipelineState:stopPipeline];
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
    });
    if (!ok)
        return false;
    if (checking)
        _activePixels = int64_t(*static_cast<const uint32_t*>(_activeCounter.contents));
    else if (params.sampleIndex == 0)
        _activePixels = params.noiseThreshold > 0.0f ? int64_t(_width) * _height : -1;
    return true;
}

FilmView MetalDevice::film() const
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
}

}  // namespace ucr
