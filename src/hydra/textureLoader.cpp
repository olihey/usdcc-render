#include "hydra/textureLoader.h"

#include <pxr/base/gf/half.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/imaging/hio/types.h>

#include <algorithm>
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
    using Format = ucr::TextureImage::Format;
    std::vector<uint8_t> texels;

    if (type == HioTypeUnsignedByte || type == HioTypeUnsignedByteSRGB)
    {
        // 8-bit stays 8-bit, grey as one channel; the GPU decodes sRGB when it samples. Grey
        // and alpha in sRGB becomes RGBA, as only the grey is to be decoded.
        const int out = channels == 1 ? 1 : (channels == 2 && !srgb) ? 2 : 4;
        result->format = out == 1   ? (srgb ? Format::R8Srgb : Format::R8)
                         : out == 2 ? Format::Rg8
                                    : (srgb ? Format::Rgba8Srgb : Format::Rgba8);
        if (out == channels)
        {
            texels = std::move(raw);
        }
        else
        {
            texels.resize(pixels * size_t(out));
            for (size_t i = 0; i < pixels; ++i)
            {
                const uint8_t* p = raw.data() + i * stride;
                uint8_t* o = texels.data() + i * size_t(out);
                if (channels == 2)
                    o[0] = o[1] = o[2] = p[0], o[3] = p[1];
                else
                    o[0] = p[0], o[1] = p[1], o[2] = p[2], o[3] = channels >= 4 ? p[3] : 255;
            }
        }
    }
    else
    {
        // Everything else becomes half floats, in linear values, grey as one channel; full
        // floats, RGBA, when values pass what a half holds (the sun of an HDR environment).
        const auto texel = [&](size_t i, float* v) {
            v[0] = v[1] = v[2] = 0.0f;
            v[3] = 1.0f;
            for (int c = 0; c < channels && c < 4; ++c)
                v[c] = Component(raw.data() + i * stride + size_t(c) * componentSize, type);
            if (srgb)
                for (int c = 0; c < std::min(channels <= 2 ? 1 : 3, channels); ++c)
                    v[c] = SrgbToLinear(v[c]);
        };
        bool fitsHalf = true;
        for (size_t i = 0; i < pixels && fitsHalf; ++i)
        {
            float v[4];
            texel(i, v);
            for (int c = 0; c < 4; ++c)
                fitsHalf = fitsHalf && std::fabs(v[c]) <= 65504.0f;
        }
        if (!fitsHalf)
        {
            result->format = Format::Rgba32Float;
            texels.resize(pixels * 16);
            float* o = reinterpret_cast<float*>(texels.data());
            for (size_t i = 0; i < pixels; ++i)
            {
                texel(i, o + i * 4);
                if (channels <= 2)  // grey (and alpha) as RGBA
                {
                    const float a = channels == 2 ? o[i * 4 + 1] : 1.0f;
                    o[i * 4 + 1] = o[i * 4 + 2] = o[i * 4];
                    o[i * 4 + 3] = a;
                }
            }
        }
        else
        {
            const int out = channels <= 2 ? channels : 4;
            result->format = out == 1 ? Format::R16Float : out == 2 ? Format::Rg16Float : Format::Rgba16Float;
            texels.resize(pixels * size_t(out) * 2);
            GfHalf* o = reinterpret_cast<GfHalf*>(texels.data());
            for (size_t i = 0; i < pixels; ++i)
            {
                float v[4];
                texel(i, v);
                for (int c = 0; c < out; ++c)
                    o[i * size_t(out) + size_t(c)] = GfHalf(v[c]);
            }
        }
    }
    result->setPixels(std::move(texels));
    // Read again on demand, once a device has its own copy.
    const Format format0 = result->format;
    result->reload = [path, colorSpace, format0]() {
        std::string ignored;
        std::shared_ptr<const ucr::TextureImage> again = HdUcrLoadTexture(path, colorSpace, &ignored);
        std::shared_ptr<const std::vector<uint8_t>> texels = again ? again->pixels() : nullptr;
        return texels && again->format == format0 ? *texels : std::vector<uint8_t>();
    };
    return result;
}

GfVec4f HdUcrTexel(ucr::TextureImage const& image, const uint8_t* pixels, size_t index)
{
    using Format = ucr::TextureImage::Format;
    const auto srgb = [](float c) {
        return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    const uint8_t* p = pixels + index * image.bytesPerPixel();
    const GfHalf* h = reinterpret_cast<const GfHalf*>(p);
    const float* f = reinterpret_cast<const float*>(p);
    const auto grey = [](float g, float a) { return GfVec4f(g, g, g, a); };
    switch (image.format)
    {
    case Format::R8: return grey(p[0] / 255.0f, 1.0f);
    case Format::R8Srgb: return grey(srgb(p[0] / 255.0f), 1.0f);
    case Format::Rg8: return grey(p[0] / 255.0f, p[1] / 255.0f);
    case Format::Rgba8: return GfVec4f(p[0], p[1], p[2], p[3]) / 255.0f;
    case Format::Rgba8Srgb:
        return GfVec4f(srgb(p[0] / 255.0f), srgb(p[1] / 255.0f), srgb(p[2] / 255.0f), p[3] / 255.0f);
    case Format::R16Float: return grey(h[0], 1.0f);
    case Format::Rg16Float: return grey(h[0], h[1]);
    case Format::Rgba16Float: return GfVec4f(h[0], h[1], h[2], h[3]);
    case Format::Rgba32Float: return GfVec4f(f[0], f[1], f[2], f[3]);
    }
    return GfVec4f(0.0f);
}

PXR_NAMESPACE_CLOSE_SCOPE
