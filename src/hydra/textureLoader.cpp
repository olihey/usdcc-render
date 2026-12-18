#include "hydra/textureLoader.h"

#include <pxr/base/gf/half.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/imaging/hio/types.h>

#include <cmath>
#include <cstring>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

float SrgbToLinear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// One component of a pixel as a float; integers as normalised values.
float Component(const uint8_t* p, HioType type)
{
    switch (type)
    {
    case HioTypeUnsignedByte:
    case HioTypeUnsignedByteSRGB: return float(*p) / 255.0f;
    case HioTypeSignedByte: return std::max(float(*reinterpret_cast<const int8_t*>(p)) / 127.0f, -1.0f);
    case HioTypeUnsignedShort: { uint16_t v; std::memcpy(&v, p, 2); return float(v) / 65535.0f; }
    case HioTypeSignedShort: { int16_t v; std::memcpy(&v, p, 2); return std::max(float(v) / 32767.0f, -1.0f); }
    case HioTypeUnsignedInt: { uint32_t v; std::memcpy(&v, p, 4); return float(double(v) / 4294967295.0); }
    case HioTypeInt: { int32_t v; std::memcpy(&v, p, 4); return float(v); }
    case HioTypeHalfFloat: { GfHalf v; std::memcpy(&v, p, 2); return float(v); }
    case HioTypeFloat: { float v; std::memcpy(&v, p, 4); return v; }
    case HioTypeDouble: { double v; std::memcpy(&v, p, 8); return float(v); }
    default: return 0.0f;
    }
}

// RGBA from the channels a file has: grey to grey, grey and alpha, RGB with opaque alpha.
void Expand(const float* in, int channels, float* out)
{
    if (channels == 1)
        out[0] = out[1] = out[2] = in[0], out[3] = 1.0f;
    else if (channels == 2)
        out[0] = out[1] = out[2] = in[0], out[3] = in[1];
    else
    {
        out[0] = in[0];
        out[1] = in[1];
        out[2] = in[2];
        out[3] = channels >= 4 ? in[3] : 1.0f;
    }
}

}  // namespace

std::shared_ptr<const ucr::TextureImage> HdUcrLoadTexture(const std::string& path,
                                                         const std::string& colorSpace,
                                                         std::string* error)
{
    HioImage::SourceColorSpace source = HioImage::Raw;
    if (colorSpace == "srgb_texture" || colorSpace == "sRGB")
        source = HioImage::SRGB;
    else if (colorSpace == "auto")
        source = HioImage::Auto;

    HioImageSharedPtr image = HioImage::OpenForReading(path, 0, 0, source, true);
    if (!image)
    {
        *error = "cannot open";
        return nullptr;
    }
    const int width = image->GetWidth();
    const int height = image->GetHeight();
    const HioFormat format = image->GetFormat();
    if (width <= 0 || height <= 0 || format == HioFormatInvalid || HioIsCompressed(format))
    {
        *error = "unsupported image format";
        return nullptr;
    }

    const int channels = HioGetComponentCount(format);
    const HioType type = HioGetHioType(format);
    const size_t componentSize = HioGetDataSizeOfType(type);
    std::vector<uint8_t> raw(size_t(width) * size_t(height) * size_t(channels) * componentSize);
    HioImage::StorageSpec spec;
    spec.width = width;
    spec.height = height;
    spec.depth = 1;
    spec.format = format;
    spec.flipped = true;  // rows bottom to top, as st counts them
    spec.data = raw.data();
    if (!image->Read(spec))
    {
        *error = "cannot read";
        return nullptr;
    }

    // A linear colour space other than the file's own needs OpenColorIO (M5); until then the
    // values are taken as they are.
    const bool srgb = image->IsColorSpaceSRGB() && source != HioImage::Raw;
    auto result = std::make_shared<ucr::TextureImage>();
    result->width = width;
    result->height = height;
    const size_t pixels = size_t(width) * size_t(height);
    const size_t stride = size_t(channels) * componentSize;

    if (type == HioTypeUnsignedByte || type == HioTypeUnsignedByteSRGB)
    {
        // 8-bit stays 8-bit; the GPU decodes sRGB when it samples.
        result->format = srgb ? ucr::TextureImage::Format::Rgba8Srgb : ucr::TextureImage::Format::Rgba8;
        result->pixels.resize(pixels * 4);
        for (size_t i = 0; i < pixels; ++i)
        {
            const uint8_t* p = raw.data() + i * stride;
            uint8_t* o = result->pixels.data() + i * 4;
            if (channels == 1)
                o[0] = o[1] = o[2] = p[0], o[3] = 255;
            else if (channels == 2)
                o[0] = o[1] = o[2] = p[0], o[3] = p[1];
            else
                o[0] = p[0], o[1] = p[1], o[2] = p[2], o[3] = channels >= 4 ? p[3] : 255;
        }
        return result;
    }

    // Everything else becomes half floats, in linear values.
    result->format = ucr::TextureImage::Format::Rgba16Float;
    result->pixels.resize(pixels * 8);
    GfHalf* out = reinterpret_cast<GfHalf*>(result->pixels.data());
    for (size_t i = 0; i < pixels; ++i)
    {
        float in[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        for (int c = 0; c < channels && c < 4; ++c)
            in[c] = Component(raw.data() + i * stride + size_t(c) * componentSize, type);
        float rgba[4];
        Expand(in, channels, rgba);
        if (srgb)
            for (int c = 0; c < 3; ++c)
                rgba[c] = SrgbToLinear(rgba[c]);
        for (int c = 0; c < 4; ++c)
            out[i * 4 + c] = GfHalf(rgba[c]);
    }
    return result;
}

PXR_NAMESPACE_CLOSE_SCOPE
