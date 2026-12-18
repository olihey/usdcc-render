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

#include "kernel/film/film_types.h"
#include "kernel/scene/scene_types.h"

#if UCR_METAL_KERNELS_SOURCE
#include "ucr_metal_kernel_source.h"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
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
    kSlotDistantLights = 4,
    kSlotAccel = 5,
    kSlotAccum = 6,
    kSlotColor = 7,
    kSlotDepth = 8,
    kSlotPrimId = 9,
    kSlotInstanceId = 10,
    kSlotElementId = 11,
    kSlotCount = 12,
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
    id<MTLBuffer> positions = nil;
    id<MTLBuffer> normals = nil;
    id<MTLBuffer> triangles = nil;
    id<MTLBuffer> faceIds = nil;
    id<MTLAccelerationStructure> blas = nil;
};

class MetalDevice final : public Device
{
public:
    bool init(const DeviceOptions& options, std::string* reason);

    Backend backend() const override { return Backend::Metal; }
    std::string description() const override;

    void setScene(std::shared_ptr<const SceneDesc> scene) override;
    bool render(const FrameRequest& request) override;
    FilmView film() const override;

private:
    id<MTLLibrary> loadKernels(id<MTL4Compiler> compiler,
                               const DeviceOptions& options,
                               std::string* reason);
    // A shared buffer holding bytes, at least minLength long; Metal has no empty buffers.
    id<MTLBuffer> makeBuffer(const void* bytes, size_t length, NSString* label,
                             size_t minLength = 16);
    bool buildScene();
    bool buildMeshes(const SceneDesc& scene);
    bool buildInstances(const SceneDesc& scene);
    bool resizeFilm(int width, int height);
    // Puts every allocation the device owns in the residency set; the caller commits it.
    void updateResidency();
    // Encodes work with encode, commits it and waits for it.
    bool submit(void (^encode)(id<MTL4ComputeCommandEncoder> encoder));

    id<MTLDevice> _device = nil;
    id<MTL4CommandQueue> _queue = nil;
    id<MTL4CommandAllocator> _allocator = nil;
    id<MTL4CommandBuffer> _commandBuffer = nil;
    id<MTL4ArgumentTable> _arguments = nil;
    id<MTLResidencySet> _residency = nil;
    id<MTLSharedEvent> _done = nil;
    uint64_t _doneValue = 0;

    id<MTLComputePipelineState> _pathTrace = nil;

    // The scene: what setScene gave, and what was built from it.
    std::shared_ptr<const SceneDesc> _scene;
    uint64_t _builtVersion = ~0ull;
    std::unordered_map<const MeshDesc*, MeshEntry> _meshes;
    id<MTLBuffer> _meshTable = nil;
    id<MTLBuffer> _instanceTable = nil;
    id<MTLBuffer> _materialTable = nil;
    id<MTLBuffer> _distantLightTable = nil;
    id<MTLBuffer> _instanceDescriptors = nil;
    id<MTLAccelerationStructure> _tlas = nil;
    uint32_t _instanceCount = 0;
    uint32_t _distantLightCount = 0;

    // The film. Shared storage: the CPU reads the finished images in place.
    id<MTLBuffer> _params = nil;
    id<MTLBuffer> _accum = nil;
    id<MTLBuffer> _color = nil;
    id<MTLBuffer> _depth = nil;
    id<MTLBuffer> _primId = nil;
    id<MTLBuffer> _instanceId = nil;
    id<MTLBuffer> _elementId = nil;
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
    NSError* error = nil;
    _arguments = [_device newArgumentTableWithDescriptor:tableDesc error:&error];

    MTLResidencySetDescriptor* residencyDesc = [MTLResidencySetDescriptor new];
    residencyDesc.label = @"usdcc-render";
    _residency = [_device newResidencySetWithDescriptor:residencyDesc error:&error];

    if (!_queue || !_allocator || !_commandBuffer || !_done || !_arguments || !_residency)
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

    id<MTLLibrary> library = loadKernels(compiler, options, reason);
    if (!library)
        return false;

    MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
    function.name = @"ucr_path_trace_kernel";
    function.library = library;
    MTL4ComputePipelineDescriptor* pipelineDesc = [MTL4ComputePipelineDescriptor new];
    pipelineDesc.computeFunctionDescriptor = function;
    _pathTrace = [compiler newComputePipelineStateWithDescriptor:pipelineDesc
                                             compilerTaskOptions:nil
                                                           error:&error];
    if (!_pathTrace)
    {
        *reason = "pipeline creation failed: " + toString(error);
        return false;
    }

    _params = makeBuffer(nullptr, sizeof(UcrFrameParams), @"frame params");
    if (!_params)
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
    // Every submission is waited for, so the allocator's memory is free to reuse.
    [_allocator reset];
    [_commandBuffer beginCommandBufferWithAllocator:_allocator];
    id<MTL4ComputeCommandEncoder> encoder = [_commandBuffer computeCommandEncoder];
    encode(encoder);
    [encoder endEncoding];
    [_commandBuffer endCommandBuffer];

    id<MTL4CommandBuffer> buffers[] = {_commandBuffer};
    [_queue commit:buffers count:1];
    [_queue signalEvent:_done value:++_doneValue];
    return [_done waitUntilSignaledValue:_doneValue timeoutMS:kWaitTimeoutMs];
}

bool MetalDevice::buildMeshes(const SceneDesc& scene)
{
    // Drop what the scene no longer has.
    std::unordered_set<const MeshDesc*> wanted;
    for (const auto& mesh : scene.meshes)
        wanted.insert(mesh.get());
    for (auto it = _meshes.begin(); it != _meshes.end();)
        it = wanted.count(it->first) ? std::next(it) : _meshes.erase(it);

    // Buffers and acceleration structures for the new ones.
    struct Build
    {
        id<MTLAccelerationStructure> blas;
        MTL4PrimitiveAccelerationStructureDescriptor* descriptor;
        id<MTLBuffer> scratch;
    };
    std::vector<Build> builds;
    for (const auto& mesh : scene.meshes)
    {
        if (_meshes.count(mesh.get()))
            continue;
        MeshEntry entry;
        entry.desc = mesh;
        entry.positions = makeBuffer(mesh->positions.data(),
                                     mesh->positions.size() * sizeof(float), @"mesh positions");
        entry.normals = makeBuffer(mesh->normals.data(), mesh->normals.size() * sizeof(float),
                                   @"mesh normals");
        entry.triangles = makeBuffer(mesh->triangles.data(),
                                     mesh->triangles.size() * sizeof(uint32_t), @"mesh triangles");
        entry.faceIds = makeBuffer(mesh->faceIds.data(), mesh->faceIds.size() * sizeof(int32_t),
                                   @"mesh face ids");
        if (!entry.positions || !entry.normals || !entry.triangles || !entry.faceIds)
            return false;

        MTL4AccelerationStructureTriangleGeometryDescriptor* geometry =
            [MTL4AccelerationStructureTriangleGeometryDescriptor new];
        geometry.vertexBuffer = MTL4BufferRangeMake(entry.positions.gpuAddress,
                                                    mesh->positions.size() * sizeof(float));
        geometry.vertexFormat = MTLAttributeFormatFloat3;
        geometry.vertexStride = 3 * sizeof(float);
        geometry.indexBuffer = MTL4BufferRangeMake(entry.triangles.gpuAddress,
                                                   mesh->triangles.size() * sizeof(uint32_t));
        geometry.indexType = MTLIndexTypeUInt32;
        geometry.triangleCount = mesh->triangleCount();
        geometry.opaque = YES;

        MTL4PrimitiveAccelerationStructureDescriptor* descriptor =
            [MTL4PrimitiveAccelerationStructureDescriptor new];
        descriptor.geometryDescriptors = @[geometry];

        const MTLAccelerationStructureSizes sizes =
            [_device accelerationStructureSizesWithDescriptor:descriptor];
        entry.blas = [_device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        id<MTLBuffer> scratch =
            [_device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16)
                                 options:MTLResourceStorageModePrivate];
        if (!entry.blas || !scratch)
            return false;
        builds.push_back({entry.blas, descriptor, scratch});
        _meshes.emplace(mesh.get(), entry);
    }
    if (builds.empty())
        return true;

    // The builds read the new buffers and write the new structures, so all of them have to be
    // resident first.
    updateResidency();
    for (const Build& build : builds)
        [_residency addAllocation:build.scratch];
    [_residency commit];

    const bool ok = submit(^(id<MTL4ComputeCommandEncoder> encoder) {
        for (const Build& build : builds)
            [encoder buildAccelerationStructure:build.blas
                                     descriptor:build.descriptor
                                  scratchBuffer:MTL4BufferRangeMake(build.scratch.gpuAddress,
                                                                    build.scratch.length)];
    });
    for (const Build& build : builds)
        [_residency removeAllocation:build.scratch];
    [_residency commit];
    return ok;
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
        gpu.positions = reinterpret_cast<const float*>(entry.positions.gpuAddress);
        gpu.normals = reinterpret_cast<const float*>(entry.normals.gpuAddress);
        gpu.triangles = reinterpret_cast<const uint32_t*>(entry.triangles.gpuAddress);
        gpu.faceIds = reinterpret_cast<const int32_t*>(entry.faceIds.gpuAddress);
        gpu.triangleCount = uint32_t(entry.desc->triangleCount());
        if (!entry.desc->normals.empty())
            gpu.flags |= UCR_MESH_HAS_NORMALS;
        if (entry.desc->normalsPerCorner)
            gpu.flags |= UCR_MESH_NORMALS_PER_CORNER;
    }

    std::vector<UcrInstanceGpu> instanceTable;
    std::vector<MTLIndirectAccelerationStructureInstanceDescriptor> descriptors;
    instanceTable.reserve(scene.instances.size());
    descriptors.reserve(scene.instances.size());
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
        instanceTable.push_back(gpu);

        MTLIndirectAccelerationStructureInstanceDescriptor desc{};
        for (int col = 0; col < 4; ++col)
            desc.transformationMatrix.columns[col] = MTLPackedFloat3Make(
                float(m[col * 4 + 0]), float(m[col * 4 + 1]), float(m[col * 4 + 2]));
        desc.options = MTLAccelerationStructureInstanceOptionOpaque |
                       MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
        desc.mask = 0xFFu;
        desc.intersectionFunctionTableOffset = 0;
        desc.userID = uint32_t(descriptors.size());
        desc.accelerationStructureID =
            _meshes.at(scene.meshes[inst.mesh].get()).blas.gpuResourceID;
        descriptors.push_back(desc);
    }

    std::vector<UcrMaterialGpu> materials = scene.materials;
    if (materials.empty())
        materials.push_back(defaultMaterial());

    _meshTable =
        makeBuffer(meshTable.data(), meshTable.size() * sizeof(UcrMeshGpu), @"mesh table");
    _instanceTable = makeBuffer(instanceTable.data(),
                                instanceTable.size() * sizeof(UcrInstanceGpu), @"instance table");
    _materialTable = makeBuffer(materials.data(), materials.size() * sizeof(UcrMaterialGpu),
                                @"material table");
    _distantLightTable =
        makeBuffer(scene.distantLights.data(),
                   scene.distantLights.size() * sizeof(UcrDistantLightGpu), @"distant lights");
    _distantLightCount = uint32_t(scene.distantLights.size());
    _instanceCount = uint32_t(descriptors.size());
    _tlas = nil;
    _instanceDescriptors = nil;
    if (!_meshTable || !_instanceTable || !_materialTable || !_distantLightTable)
        return false;
    if (descriptors.empty())
    {
        updateResidency();
        [_residency commit];
        return true;
    }

    _instanceDescriptors = makeBuffer(
        descriptors.data(),
        descriptors.size() * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor),
        @"instance descriptors");
    MTL4InstanceAccelerationStructureDescriptor* descriptor =
        [MTL4InstanceAccelerationStructureDescriptor new];
    descriptor.instanceDescriptorBuffer =
        MTL4BufferRangeMake(_instanceDescriptors.gpuAddress, _instanceDescriptors.length);
    descriptor.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    descriptor.instanceCount = descriptors.size();
    descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;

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
        if (!buildMeshes(*_scene) || !buildInstances(*_scene))
            return false;
    }
    _builtVersion = _scene->version;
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
    if (!accum || !color || !depth || !primId || !instanceId || !elementId)
        return false;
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

void MetalDevice::updateResidency()
{
    [_residency removeAllAllocations];
    auto add = [this](id<MTLAllocation> allocation) {
        if (allocation)
            [_residency addAllocation:allocation];
    };
    for (const auto& entry : _meshes)
    {
        add(entry.second.positions);
        add(entry.second.normals);
        add(entry.second.triangles);
        add(entry.second.faceIds);
        add(entry.second.blas);
    }
    add(_params);
    add(_meshTable);
    add(_instanceTable);
    add(_materialTable);
    add(_distantLightTable);
    add(_instanceDescriptors);
    add(_tlas);
    add(_accum);
    add(_color);
    add(_depth);
    add(_primId);
    add(_instanceId);
    add(_elementId);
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
    for (int c = 0; c < 3; ++c)
        params.domeRadiance[c] = _scene ? _scene->domeRadiance[c] : 0.0f;
    params.distantLightCount = _distantLightCount;
    params.width = uint32_t(_width);
    params.height = uint32_t(_height);
    params.sampleIndex = request.sampleIndex;
    params.samplesPerPixel = std::max<uint32_t>(request.samplesPerPixel, 1);
    params.maxBounces = request.maxBounces;
    params.instanceCount = _instanceCount;
    params.debugView = request.debugView;
    params.flags = request.domeVisibleToCamera ? UCR_FRAME_DOME_VISIBLE_TO_CAMERA : 0u;
    std::memcpy(_params.contents, &params, sizeof(params));

    [_arguments setAddress:_params.gpuAddress atIndex:kSlotParams];
    [_arguments setAddress:_meshTable.gpuAddress atIndex:kSlotMeshes];
    [_arguments setAddress:_instanceTable.gpuAddress atIndex:kSlotInstances];
    [_arguments setAddress:_materialTable.gpuAddress atIndex:kSlotMaterials];
    [_arguments setAddress:_distantLightTable.gpuAddress atIndex:kSlotDistantLights];
    if (_tlas)
        [_arguments setResource:_tlas.gpuResourceID atBufferIndex:kSlotAccel];
    [_arguments setAddress:_accum.gpuAddress atIndex:kSlotAccum];
    [_arguments setAddress:_color.gpuAddress atIndex:kSlotColor];
    [_arguments setAddress:_depth.gpuAddress atIndex:kSlotDepth];
    [_arguments setAddress:_primId.gpuAddress atIndex:kSlotPrimId];
    [_arguments setAddress:_instanceId.gpuAddress atIndex:kSlotInstanceId];
    [_arguments setAddress:_elementId.gpuAddress atIndex:kSlotElementId];

    id<MTLComputePipelineState> pipeline = _pathTrace;
    id<MTL4ArgumentTable> arguments = _arguments;
    const MTLSize grid = MTLSizeMake(NSUInteger(_width), NSUInteger(_height), 1);
    return submit(^(id<MTL4ComputeCommandEncoder> encoder) {
        [encoder setComputePipelineState:pipeline];
        [encoder setArgumentTable:arguments];
        [encoder dispatchThreads:grid
            threadsPerThreadgroup:MTLSizeMake(kGroupWidth, kGroupHeight, 1)];
    });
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
