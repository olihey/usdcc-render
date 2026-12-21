// OptiX's temporal denoiser for interactive frames (docs/ARCHITECTURE.md §11), the counterpart of
// MetalFX's denoised scaler: it takes a frame of one sample a pixel with its albedo, camera-space
// normals and flow (kernel/integrator/interactive.h, device/optix/kernels.cu) and what it made of
// the frames before, and returns the frame without noise. At half the film's size or less it doubles
// the frame's size too (OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X); the present program scales
// the rest of the way.
//
// Unlike MetalFX it is not told the frame's jitter, so OptiX's frames take none: each pixel takes the
// film's random place in it instead, noise the denoiser is made for (UCR_FRAME_PIXEL_JITTER).
#pragma once

#include "device/optix/optix_common.h"

#include <string>

namespace ucr::optix {

class TemporalDenoiser
{
public:
    TemporalDenoiser() = default;
    ~TemporalDenoiser();
    TemporalDenoiser(const TemporalDenoiser&) = delete;
    TemporalDenoiser& operator=(const TemporalDenoiser&) = delete;

    // For frames traced at width x height; upscale doubles them.
    bool create(OptixDeviceContext context, int width, int height, bool upscale, std::string* why);
    bool matches(int width, int height, bool upscale) const
    {
        return _denoiser && width == _width && height == _height && upscale == _upscale;
    }
    // Its layers are whole blocks of 32 pixels (__raygen__ucr_pad in kernels.cu says why), the
    // frame at their top left.
    static int layerSize(int size) { return (size + 31) / 32 * 32; }
    int layerWidth() const { return layerSize(_width); }
    int layerHeight() const { return layerSize(_height); }
    int scale() const { return _upscale ? 2 : 1; }

    // What the interactive program writes: colour and albedo as four floats a pixel, normals three,
    // flow two, its trustworthiness one, rows top-down.
    Buffer color, albedo, normal, flow, trust;

    // Denoises the frame in the layers above; without history, as the first of a sequence.
    bool denoise(bool history, std::string* why);
    // The last frame denoised, four floats a pixel, layerWidth x layerHeight times scale.
    const Buffer& output() const { return _output[_current]; }

private:
    OptixDenoiser _denoiser = nullptr;
    int _width = 0;
    int _height = 0;
    bool _upscale = false;
    Buffer _state, _scratch, _intensity;
    size_t _stateBytes = 0;
    size_t _scratchBytes = 0;
    size_t _guidePixelBytes = 0;
    Buffer _output[2], _guide[2];  // this frame's and the last one's, by turns
    int _current = 0;
};

}  // namespace ucr::optix
