#include "device/optix/optix_interactive.h"

#include <algorithm>

namespace ucr::optix {
namespace {

OptixImage2D image(const Buffer& buffer, int width, int height, OptixPixelFormat format, unsigned pixelBytes)
{
    OptixImage2D out{};
    out.data = buffer.ptr();
    out.width = unsigned(width);
    out.height = unsigned(height);
    out.pixelStrideInBytes = pixelBytes;
    out.rowStrideInBytes = unsigned(width) * pixelBytes;
    out.format = format;
    return out;
}

}  // namespace

TemporalDenoiser::~TemporalDenoiser()
{
    if (_denoiser)
        optixDenoiserDestroy(_denoiser);
}

bool TemporalDenoiser::create(OptixDeviceContext context, int width, int height, bool upscale, std::string* why)
{
    if (_denoiser)
    {
        optixDenoiserDestroy(_denoiser);
        _denoiser = nullptr;
    }
    OptixDenoiserOptions options{};
    options.guideAlbedo = 1;
    options.guideNormal = 1;
    options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    const OptixDenoiserModelKind kind =
        upscale ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X : OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV;
    OptixDenoiser denoiser = nullptr;
    if (!optixOk(optixDenoiserCreate(context, kind, &options, &denoiser), "optixDenoiserCreate", why))
        return false;
    OptixDenoiserSizes sizes{};
    if (!optixOk(optixDenoiserComputeMemoryResources(denoiser, unsigned(layerSize(width)), unsigned(layerSize(height)),
                                                     &sizes),
                 "optixDenoiserComputeMemoryResources", why))
    {
        optixDenoiserDestroy(denoiser);
        return false;
    }
    _denoiser = denoiser;
    _width = width;
    _height = height;
    _upscale = upscale;
    _stateBytes = sizes.stateSizeInBytes;
    _scratchBytes = std::max(sizes.withoutOverlapScratchSizeInBytes, sizes.computeIntensitySizeInBytes);
    _guidePixelBytes = sizes.internalGuideLayerPixelSizeInBytes;
    const int lw = layerWidth(), lh = layerHeight();
    const size_t pixels = size_t(lw) * size_t(lh);
    const size_t outputPixels = pixels * size_t(scale() * scale());
    if (!_state.reserve(sizes.stateSizeInBytes, why) || !_scratch.reserve(_scratchBytes, why) ||
        !_intensity.reserve(sizeof(float), why) || !color.reserve(pixels * 4 * sizeof(float), why) ||
        !albedo.reserve(pixels * 4 * sizeof(float), why) || !normal.reserve(pixels * 3 * sizeof(float), why) ||
        !flow.reserve(pixels * 2 * sizeof(float), why) || !trust.reserve(pixels * sizeof(float), why))
        return false;
    for (int i = 0; i < 2; ++i)
        if (!_output[i].reserve(outputPixels * 4 * sizeof(float), why) ||
            !_guide[i].reserve(std::max<size_t>(outputPixels * _guidePixelBytes, 16), why))
            return false;
    return optixOk(optixDenoiserSetup(_denoiser, nullptr, unsigned(lw), unsigned(lh), _state.ptr(),
                                      sizes.stateSizeInBytes, _scratch.ptr(), _scratchBytes),
                   "optixDenoiserSetup", why);
}

bool TemporalDenoiser::denoise(bool history, std::string* why)
{
    const int previous = _current;
    _current = 1 - _current;
    const int lw = layerWidth(), lh = layerHeight();
    const OptixImage2D input = image(color, lw, lh, OPTIX_PIXEL_FORMAT_FLOAT4, 4 * sizeof(float));
    if (!optixOk(optixDenoiserComputeIntensity(_denoiser, nullptr, &input, _intensity.ptr(), _scratch.ptr(),
                                               _scratchBytes),
                 "optixDenoiserComputeIntensity", why))
        return false;

    const int ow = lw * scale(), oh = lh * scale();
    OptixDenoiserGuideLayer guide{};
    guide.albedo = image(albedo, lw, lh, OPTIX_PIXEL_FORMAT_FLOAT4, 4 * sizeof(float));
    guide.normal = image(normal, lw, lh, OPTIX_PIXEL_FORMAT_FLOAT3, 3 * sizeof(float));
    guide.flow = image(flow, lw, lh, OPTIX_PIXEL_FORMAT_FLOAT2, 2 * sizeof(float));
    guide.flowTrustworthiness = image(trust, lw, lh, OPTIX_PIXEL_FORMAT_FLOAT1, sizeof(float));
    guide.previousOutputInternalGuideLayer =
        image(_guide[previous], ow, oh, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, unsigned(_guidePixelBytes));
    guide.outputInternalGuideLayer =
        image(_guide[_current], ow, oh, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, unsigned(_guidePixelBytes));
    // A sequence starts from nothing it learnt before.
    if (!history && !cudaOk(cuMemsetD8(_guide[previous].ptr(), 0, _guide[previous].bytes()), "cuMemsetD8", why))
        return false;

    OptixDenoiserLayer layer{};
    layer.input = input;
    layer.output = image(_output[_current], ow, oh, OPTIX_PIXEL_FORMAT_FLOAT4, 4 * sizeof(float));
    // Without history the first frame stands for the one before, which the upscaling model does
    // itself.
    layer.previousOutput = history || _upscale
                               ? image(_output[previous], ow, oh, OPTIX_PIXEL_FORMAT_FLOAT4, 4 * sizeof(float))
                               : input;

    OptixDenoiserParams params{};
    params.hdrIntensity = _intensity.ptr();
    params.blendFactor = 0.0f;
    params.temporalModeUsePreviousLayers = history ? 1u : 0u;
    params.flowMulX = 1.0f;
    params.flowMulY = 1.0f;
    return optixOk(optixDenoiserInvoke(_denoiser, nullptr, &params, _state.ptr(), _stateBytes, &guide, &layer, 1,
                                       0, 0, _scratch.ptr(), _scratchBytes),
                   "optixDenoiserInvoke", why);
}

}  // namespace ucr::optix
