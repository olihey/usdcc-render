// The Metal backend on the Metal 4 API: one MTL4CommandQueue, one command allocator, one
// argument table, and a residency set on the queue that holds every buffer the kernels read.
//
// Kernels come from ucr_kernels.metallib, compiled when the plugin is built. A build without
// the Metal toolchain embeds their source instead and compiles it here at start-up.
#include "device/metal/metal_device.h"

#include "kernel/film/film_types.h"

#if UCR_METAL_KERNELS_SOURCE
#include "ucr_metal_kernel_source.h"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

namespace ucr {
namespace {

// Slots of the argument table; they match [[buffer(n)]] in kernels.metal.
enum : NSUInteger
{
    kSlotParams = 0,
    kSlotColor = 1,
    kSlotDepth = 2,
    kSlotPrimId = 3,
    kSlotCount = 4,
};

// Threads per threadgroup: 8 x 8 = 64, what Cycles uses on M3 and later, where Dynamic Caching
// decides occupancy.
constexpr NSUInteger kGroupWidth = 8;
constexpr NSUInteger kGroupHeight = 8;

constexpr uint64_t kWaitTimeoutMs = 10000;

constexpr const char* kKernelLibraryName = "ucr_kernels.metallib";

std::string toString(NSError* error)
{
    if (!error)
        return "unknown error";
    return std::string(error.localizedDescription.UTF8String ?: "unknown error");
}

class MetalDevice final : public Device
{
public:
    bool init(const DeviceOptions& options, std::string* reason);

    Backend backend() const override { return Backend::Metal; }
    std::string description() const override;

    bool render(const FrameRequest& request) override;
    FilmView film() const override;

private:
    id<MTLLibrary> loadKernels(id<MTL4Compiler> compiler,
                               const DeviceOptions& options,
                               std::string* reason);
    bool resizeFilm(int width, int height);
    void updateResidency();

    id<MTLDevice> _device = nil;
    id<MTL4CommandQueue> _queue = nil;
    id<MTL4CommandAllocator> _allocator = nil;
    id<MTL4CommandBuffer> _commandBuffer = nil;
    id<MTL4ArgumentTable> _arguments = nil;
    id<MTLResidencySet> _residency = nil;
    id<MTLSharedEvent> _done = nil;
    uint64_t _doneValue = 0;

    id<MTLComputePipelineState> _fillPipeline = nil;

    id<MTLBuffer> _params = nil;
    id<MTLBuffer> _color = nil;
    id<MTLBuffer> _depth = nil;
    id<MTLBuffer> _primId = nil;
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

    _queue = [_device newMTL4CommandQueue];
    _allocator = [_device newCommandAllocator];
    _commandBuffer = [_device newCommandBuffer];
    _done = [_device newSharedEvent];

    MTL4ArgumentTableDescriptor* tableDesc = [MTL4ArgumentTableDescriptor new];
    tableDesc.maxBufferBindCount = kSlotCount;
    NSError* error = nil;
    _arguments = [_device newArgumentTableWithDescriptor:tableDesc error:&error];

    MTLResidencySetDescriptor* residencyDesc = [MTLResidencySetDescriptor new];
    residencyDesc.label = @"usdcc-render film";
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

    MTL4LibraryFunctionDescriptor* fillFunction = [MTL4LibraryFunctionDescriptor new];
    fillFunction.name = @"ucr_film_fill";
    fillFunction.library = library;
    MTL4ComputePipelineDescriptor* pipelineDesc = [MTL4ComputePipelineDescriptor new];
    pipelineDesc.computeFunctionDescriptor = fillFunction;
    _fillPipeline = [compiler newComputePipelineStateWithDescriptor:pipelineDesc
                                                compilerTaskOptions:nil
                                                              error:&error];
    if (!_fillPipeline)
    {
        *reason = "pipeline creation failed: " + toString(error);
        return false;
    }

    _params = [_device newBufferWithLength:sizeof(UcrFilmFillParams)
                                   options:MTLResourceStorageModeShared];
    if (!_params)
    {
        *reason = "could not allocate the parameter buffer";
        return false;
    }
    _params.label = @"film fill params";
    updateResidency();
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

bool MetalDevice::resizeFilm(int width, int height)
{
    const NSUInteger pixels = NSUInteger(width) * NSUInteger(height);
    // Shared storage: the CPU reads the finished film in place, nothing is copied.
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    id<MTLBuffer> color = [_device newBufferWithLength:pixels * 4 * sizeof(float) options:shared];
    id<MTLBuffer> depth = [_device newBufferWithLength:pixels * sizeof(float) options:shared];
    id<MTLBuffer> primId = [_device newBufferWithLength:pixels * sizeof(int32_t) options:shared];
    if (!color || !depth || !primId)
        return false;
    color.label = @"film color";
    depth.label = @"film depth";
    primId.label = @"film primId";

    _color = color;
    _depth = depth;
    _primId = primId;
    _width = width;
    _height = height;
    updateResidency();
    return true;
}

void MetalDevice::updateResidency()
{
    [_residency removeAllAllocations];
    for (id<MTLBuffer> buffer : {_params, _color, _depth, _primId})
        if (buffer)
            [_residency addAllocation:buffer];
    [_residency commit];
}

bool MetalDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0)
        return false;
    if ((request.width != _width || request.height != _height) &&
        !resizeFilm(request.width, request.height))
        return false;

    UcrFilmFillParams params{};
    for (int c = 0; c < 4; ++c)
        params.color[c] = request.clearColor[c];
    params.width = uint32_t(_width);
    params.height = uint32_t(_height);
    std::memcpy(_params.contents, &params, sizeof(params));

    // The previous frame has been waited for, so the allocator's memory is free to reuse.
    [_allocator reset];
    [_commandBuffer beginCommandBufferWithAllocator:_allocator];
    id<MTL4ComputeCommandEncoder> encoder = [_commandBuffer computeCommandEncoder];
    [_arguments setAddress:_params.gpuAddress atIndex:kSlotParams];
    [_arguments setAddress:_color.gpuAddress atIndex:kSlotColor];
    [_arguments setAddress:_depth.gpuAddress atIndex:kSlotDepth];
    [_arguments setAddress:_primId.gpuAddress atIndex:kSlotPrimId];
    [encoder setComputePipelineState:_fillPipeline];
    [encoder setArgumentTable:_arguments];
    [encoder dispatchThreads:MTLSizeMake(NSUInteger(_width), NSUInteger(_height), 1)
        threadsPerThreadgroup:MTLSizeMake(kGroupWidth, kGroupHeight, 1)];
    [encoder endEncoding];
    [_commandBuffer endCommandBuffer];

    id<MTL4CommandBuffer> buffers[] = {_commandBuffer};
    [_queue commit:buffers count:1];
    [_queue signalEvent:_done value:++_doneValue];
    return [_done waitUntilSignaledValue:_doneValue timeoutMS:kWaitTimeoutMs];
}

FilmView MetalDevice::film() const
{
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.color = _color ? static_cast<const float*>(_color.contents) : nullptr;
    view.depth = _depth ? static_cast<const float*>(_depth.contents) : nullptr;
    view.primId = _primId ? static_cast<const int32_t*>(_primId.contents) : nullptr;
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
