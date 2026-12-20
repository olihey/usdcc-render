#include "device/metal/interactive.h"

#include <algorithm>
#include <cmath>

namespace ucr {
namespace {

constexpr MTLPixelFormat kColorFormat = MTLPixelFormatRGBA16Float;
constexpr MTLPixelFormat kDepthFormat = MTLPixelFormatR32Float;
constexpr MTLPixelFormat kMotionFormat = MTLPixelFormatRG16Float;
constexpr MTLPixelFormat kAlbedoFormat = MTLPixelFormatRGBA8Unorm;
constexpr MTLPixelFormat kNormalFormat = MTLPixelFormatRGBA16Float;
constexpr MTLPixelFormat kScalarFormat = MTLPixelFormatR16Float;

float radicalInverse(uint32_t i, uint32_t base)
{
    float f = 1.0f, r = 0.0f;
    for (; i > 0; i /= base)
    {
        f /= float(base);
        r += f * float(i % base);
    }
    return r;
}

// Hydra's matrices are for row vectors, row-major: their rows are the columns of the matrix
// for column vectors.
simd_float4x4 toSimd(const double* m)
{
    simd_float4x4 r;
    for (int c = 0; c < 4; ++c)
        r.columns[c] = simd_make_float4(float(m[c * 4]), float(m[c * 4 + 1]), float(m[c * 4 + 2]), float(m[c * 4 + 3]));
    return r;
}

}  // namespace

void InteractiveFrame::jitter(uint32_t frame, float* out)
{
    const uint32_t i = frame % 32u + 1u;
    out[0] = radicalInverse(i, 2) - 0.5f;
    out[1] = radicalInverse(i, 3) - 0.5f;
}

void InteractiveFrame::make(id<MTLDevice> device, id<MTL4Compiler> compiler, int width, int height, float scale)
{
    _width = width;
    _height = height;
    _scale = scale;

    const bool supported = [MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:device];
    if (supported)
    {
        // MetalFX's scales are output over input.
        const float lowest = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:device];
        const float highest = [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:device];
        scale = 1.0f / std::clamp(1.0f / scale, lowest, highest);
    }
    // Rounded up: the ratio must not pass the largest one supported.
    _inputWidth = std::clamp<NSUInteger>(NSUInteger(std::ceil(float(width) * scale)), 1, NSUInteger(width));
    _inputHeight = std::clamp<NSUInteger>(NSUInteger(std::ceil(float(height) * scale)), 1, NSUInteger(height));

    MTLFXTemporalDenoisedScalerDescriptor* descriptor = [MTLFXTemporalDenoisedScalerDescriptor new];
    descriptor.colorTextureFormat = kColorFormat;
    descriptor.depthTextureFormat = kDepthFormat;
    descriptor.motionTextureFormat = kMotionFormat;
    descriptor.diffuseAlbedoTextureFormat = kAlbedoFormat;
    descriptor.specularAlbedoTextureFormat = kAlbedoFormat;
    descriptor.normalTextureFormat = kNormalFormat;
    descriptor.roughnessTextureFormat = kScalarFormat;
    descriptor.specularHitDistanceTextureFormat = kScalarFormat;
    descriptor.specularHitDistanceTextureEnabled = YES;
    descriptor.outputTextureFormat = kColorFormat;
    descriptor.inputWidth = _inputWidth;
    descriptor.inputHeight = _inputHeight;
    descriptor.outputWidth = NSUInteger(width);
    descriptor.outputHeight = NSUInteger(height);
    descriptor.autoExposureEnabled = YES;
    descriptor.reactiveMaskTextureEnabled = YES;
    descriptor.reactiveMaskTextureFormat = kScalarFormat;
    descriptor.denoiseStrengthMaskTextureEnabled = YES;
    descriptor.denoiseStrengthMaskTextureFormat = kScalarFormat;
    if (supported)
        _scaler = [descriptor newTemporalDenoisedScalerWithDevice:device compiler:compiler];
    if (!_scaler)
        NSLog(@"usdcc-render: no MetalFX denoised scaler for %lux%lu to %dx%d; interactive frames stay noisy",
              (unsigned long)_inputWidth, (unsigned long)_inputHeight, width, height);

    auto texture = [&](MTLPixelFormat format, NSUInteger w, NSUInteger h, MTLTextureUsage usage, NSString* label) {
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                     width:w
                                                                                    height:h
                                                                                 mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = usage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> t = [device newTextureWithDescriptor:d];
        t.label = label;
        return t;
    };
    const NSUInteger w = _inputWidth, h = _inputHeight;
    _depthTexture = texture(kDepthFormat, w, h, _scaler.depthTextureUsage, @"interactive depth");
    _motion = texture(kMotionFormat, w, h, _scaler.motionTextureUsage, @"interactive motion");
    _diffuse = texture(kAlbedoFormat, w, h, _scaler.diffuseAlbedoTextureUsage, @"interactive diffuse albedo");
    _specular = texture(kAlbedoFormat, w, h, _scaler.specularAlbedoTextureUsage, @"interactive specular albedo");
    _normal = texture(kNormalFormat, w, h, _scaler.normalTextureUsage, @"interactive normal");
    _roughness = texture(kScalarFormat, w, h, _scaler.roughnessTextureUsage, @"interactive roughness");
    _hitDistance = texture(kScalarFormat, w, h, _scaler.specularHitDistanceTextureUsage, @"interactive hit distance");
    MTLTextureUsage reactiveUsage = 0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000
    if (@available(macOS 27.0, *))
        reactiveUsage = _scaler.reactiveMaskTextureUsage;
    else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        reactiveUsage = _scaler.reactiveTextureUsage;
#pragma clang diagnostic pop
    }
    _reactive = texture(kScalarFormat, w, h, reactiveUsage, @"interactive reactive mask");
    _noiseFree = texture(kScalarFormat, w, h, _scaler.denoiseStrengthMaskTextureUsage, @"interactive denoise mask");
    _output = texture(kColorFormat, NSUInteger(width), NSUInteger(height), _scaler.outputTextureUsage,
                      @"interactive output");
    auto buffer = [&](NSUInteger length, NSString* label) {
        id<MTLBuffer> b = [device newBufferWithLength:length options:MTLResourceStorageModePrivate];
        b.label = label;
        return b;
    };
    depth = buffer(w * h * sizeof(float), @"interactive depth");
    primId = buffer(w * h * sizeof(int32_t), @"interactive primId");
    instanceId = buffer(w * h * sizeof(int32_t), @"interactive instanceId");
    elementId = buffer(w * h * sizeof(int32_t), @"interactive elementId");
    shown = buffer(NSUInteger(width) * NSUInteger(height) * 4 * sizeof(float), @"interactive image");
    _fence = [device newFence];
    if (_depthTexture && _motion && _diffuse && _specular && _normal && _roughness && _hitDistance && _reactive &&
        _noiseFree && _output &&
        depth && primId && instanceId && elementId && shown && _fence)
        _color = texture(kColorFormat, w, h, _scaler.colorTextureUsage, @"interactive color");
}

void InteractiveFrame::allocations(std::vector<id<MTLAllocation>>* out) const
{
    for (id<MTLAllocation> a : {(id<MTLAllocation>)_color, (id<MTLAllocation>)_depthTexture, (id<MTLAllocation>)_motion,
                                (id<MTLAllocation>)_diffuse, (id<MTLAllocation>)_specular, (id<MTLAllocation>)_normal,
                                (id<MTLAllocation>)_roughness, (id<MTLAllocation>)_hitDistance,
                                (id<MTLAllocation>)_reactive, (id<MTLAllocation>)_noiseFree, (id<MTLAllocation>)_output, (id<MTLAllocation>)depth, (id<MTLAllocation>)primId,
                                (id<MTLAllocation>)instanceId, (id<MTLAllocation>)elementId, (id<MTLAllocation>)shown,
                                (id<MTLAllocation>)reservoirs[0], (id<MTLAllocation>)reservoirs[1]})
        if (a)
            out->push_back(a);
}

void InteractiveFrame::bindTrace(id<MTL4ArgumentTable> arguments) const
{
    NSUInteger slot = 0;
    for (id<MTLTexture> t : {_color, _depthTexture, _motion, _diffuse, _specular, _normal, _roughness, _hitDistance, _reactive,
                             _noiseFree})
        [arguments setTexture:t.gpuResourceID atIndex:slot++];
}

void InteractiveFrame::encodeScaler(id<MTL4CommandBuffer> commands, const FrameRequest& request, const float* jitter,
                                    bool resetHistory)
{
    if (!_scaler)
        return;
    _scaler.colorTexture = _color;
    _scaler.depthTexture = _depthTexture;
    _scaler.motionTexture = _motion;
    _scaler.diffuseAlbedoTexture = _diffuse;
    _scaler.specularAlbedoTexture = _specular;
    _scaler.normalTexture = _normal;
    _scaler.roughnessTexture = _roughness;
    _scaler.specularHitDistanceTexture = _hitDistance;
    _scaler.reactiveMaskTexture = _reactive;
    _scaler.denoiseStrengthMaskTexture = _noiseFree;
    _scaler.outputTexture = _output;
    _scaler.depthReversed = NO;  // 0 at the near plane
    _scaler.motionVectorScaleX = 1.0f;  // in traced pixels already
    _scaler.motionVectorScaleY = 1.0f;
    // The offset back to the pixel centre, rows top-down.
    _scaler.jitterOffsetX = -jitter[0];
    _scaler.jitterOffsetY = jitter[1];
    _scaler.shouldResetHistory = resetHistory;
    _scaler.worldToViewMatrix = toSimd(request.worldToView);
    simd_float4x4 projection = toSimd(request.viewToClip);
    for (int c = 0; c < 4; ++c)  // Hydra's clip z is [-w, w], Metal's [0, w]
        projection.columns[c].z = 0.5f * (projection.columns[c].z + projection.columns[c].w);
    _scaler.viewToClipMatrix = projection;
    _scaler.fence = _fence;
    [_scaler encodeToCommandBuffer:commands];
}

}  // namespace ucr
