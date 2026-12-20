// The frames shown while something moves (docs/ARCHITECTURE.md §6, §11): the textures a
// one-sample, low-resolution frame is traced into, and MetalFX's denoised scaler that turns
// them, and what it kept of the frames before, into an image of the film's size.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include "device/device.h"

#include <vector>

namespace ucr {

class API_AVAILABLE(macos(26.0)) InteractiveFrame
{
public:
    // Makes the textures and the scaler for an output size and scale. The scaler compiles its
    // own pipelines (over a second the first time on a machine), so not on the render thread.
    void make(id<MTLDevice> device, id<MTL4Compiler> compiler, int width, int height, float scale);
    bool matches(int width, int height, float scale) const
    {
        return width == _width && height == _height && scale == _scale;
    }
    bool ready() const { return _color != nil; }
    void allocations(std::vector<id<MTLAllocation>>* out) const;

    NSUInteger inputWidth() const { return _inputWidth; }
    NSUInteger inputHeight() const { return _inputHeight; }

    // The jitter of a frame, from the pixel centre, in traced pixels with y up.
    static void jitter(uint32_t frame, float* out);

    // Binds what the path tracer writes besides its buffers.
    void bindTrace(id<MTL4ArgumentTable> arguments) const;
    // Encodes the scaler between the encoders that trace and present; they order themselves
    // against it with fence().
    void encodeScaler(id<MTL4CommandBuffer> commands, const FrameRequest& request, const float* jitter,
                      bool resetHistory);
    id<MTLFence> fence() const { return _fence; }
    // What to present: the scaler's image, or the traced one where there is no scaler.
    id<MTLTexture> image() const { return _scaler ? _output : _color; }
    id<MTLTexture> traced() const { return _color; }

    id<MTLBuffer> depth = nil;  // the traced frame's, for presenting
    id<MTLBuffer> primId = nil;
    id<MTLBuffer> instanceId = nil;
    id<MTLBuffer> elementId = nil;
    // Reservoirs of light samples, this frame's and the last one's by turns; made when first asked for.
    id<MTLBuffer> reservoirs[2] = {nil, nil};
    id<MTLBuffer> shown = nil;  // the last presented image, which the film fades in over

private:
    id<MTL4FXTemporalDenoisedScaler> _scaler = nil;
    id<MTLFence> _fence = nil;
    id<MTLTexture> _color = nil;
    id<MTLTexture> _depthTexture = nil;
    id<MTLTexture> _motion = nil;
    id<MTLTexture> _diffuse = nil;
    id<MTLTexture> _specular = nil;
    id<MTLTexture> _normal = nil;
    id<MTLTexture> _roughness = nil;
    id<MTLTexture> _hitDistance = nil;
    id<MTLTexture> _reactive = nil;
    id<MTLTexture> _noiseFree = nil;
    id<MTLTexture> _output = nil;
    int _width = 0;
    int _height = 0;
    float _scale = 0.0f;
    NSUInteger _inputWidth = 0;
    NSUInteger _inputHeight = 0;
};

}  // namespace ucr
