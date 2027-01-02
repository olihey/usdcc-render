#include "hydra/textureLoader.h"

#include "core/ies.h"

#include <pxr/base/gf/colorSpace.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/tf/span.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/work/loops.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/imaging/hio/types.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/resolver.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

std::string LowerAscii(const std::string& s)
{
    std::string out = s;
    for (char& c : out)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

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

// An IES profile as measured_edf reads it (Compilation::profile): 0 to 90 degrees from its axis up the image
// and all around it along the image. What is stored is the radiance of a surface with the profile's
// distribution times the cosine, over the radiance of one that sends out as much light evenly.
std::shared_ptr<const ucr::TextureImage> LoadProfile(const std::string& path, std::string* error)
{
    std::string text;
    if (std::shared_ptr<ArAsset> file = ArGetResolver().OpenAsset(ArResolvedPath(path)))
        if (std::shared_ptr<const char> bytes = file->GetBuffer())
            text.assign(bytes.get(), file->GetSize());
    ucr::IesProfile profile;
    if (text.empty())
    {
        *error = "cannot open";
        return nullptr;
    }
    if (!ucr::parseIes(text, &profile, error))
        return nullptr;
    constexpr int kAround = 256, kDown = 128;
    std::vector<double> candela(size_t(kAround) * kDown);
    double sum = 0.0, solid = 0.0;
    for (int y = 0; y < kDown; ++y)
    {
        const double theta = (double(y) + 0.5) / kDown * 90.0, part = std::sin(theta * M_PI / 180.0);
        for (int x = 0; x < kAround; ++x)
        {
            const double c = profile.sample(theta, (double(x) + 0.5) / kAround * 360.0);
            candela[size_t(y) * kAround + size_t(x)] = c;
            sum += c * part;
            solid += part;
        }
    }
    // An even one has pi of radiance 1 over the hemisphere's 2 pi.
    const double scale = sum > 0.0 ? 0.5 * solid / sum : 0.0;
    auto result = std::make_shared<ucr::TextureImage>();
    result->width = kAround;
    result->height = kDown;
    result->format = ucr::TextureImage::Format::R16Float;
    std::vector<uint8_t> texels(candela.size() * 2);
    for (size_t i = 0; i < candela.size(); ++i)
    {
        const GfHalf h(float(std::min(candela[i] * scale, 65504.0)));
        std::memcpy(texels.data() + i * 2, &h, 2);
    }
    result->setPixels(std::move(texels));
    result->reload = [path]() {
        std::string ignored;
        const std::shared_ptr<const ucr::TextureImage> again = LoadProfile(path, &ignored);
        const std::shared_ptr<const std::vector<uint8_t>> texels = again ? again->pixels() : nullptr;
        return texels ? *texels : std::vector<uint8_t>();
    };
    return result;
}

}  // namespace

TfToken HdUcrResolveColorSpace(const std::string& name)
{
    if (name.empty())
        return TfToken();
    const std::string low = LowerAscii(name);
    if (low == "raw" || low == "data" || low == "identity" || low == "none" || low == "unknown")
        return TfToken();
    if (low == "lin_rec709" || low == "lin_rec709_scene" || low == "lin_srgb" || low == "linear" ||
        low == "rec709" || low == "lin_srgb_scene")
        return GfColorSpaceNames->LinearRec709;
    if (low == "srgb_texture" || low == "srgb" || low == "srgb_rec709" || low == "srgb_rec709_scene" ||
        low == "srgb_display")
        return GfColorSpaceNames->SRGBRec709;
    if (low == "acescg" || low == "lin_ap1" || low == "lin_ap1_scene")
        return GfColorSpaceNames->LinearAP1;
    if (low == "aces2065_1" || low == "aces2065-1" || low == "lin_ap0" || low == "lin_ap0_scene")
        return GfColorSpaceNames->LinearAP0;
    if (low == "lin_displayp3" || low == "lin_p3d65" || low == "lin_p3d65_scene")
        return GfColorSpaceNames->LinearP3D65;
    if (low == "srgb_displayp3" || low == "srgb_p3d65" || low == "srgb_p3d65_scene")
        return GfColorSpaceNames->SRGBP3D65;
    if (low == "lin_rec2020" || low == "lin_rec2020_scene")
        return GfColorSpaceNames->LinearRec2020;
    if (low == "lin_adobergb" || low == "lin_adobergb_scene")
        return GfColorSpaceNames->LinearAdobeRGB;
    if (low == "g18_rec709" || low == "g18_rec709_scene")
        return GfColorSpaceNames->G18Rec709;
    if (low == "g22_rec709" || low == "g22_rec709_scene")
        return GfColorSpaceNames->G22Rec709;
    if (low == "g24_rec709" || low == "g24_rec709_scene")
        return GfColorSpaceNames->G24Rec709;
    if (low == "g22_ap1" || low == "g22_ap1_scene")
        return GfColorSpaceNames->G22AP1;
    if (low == "srgb_ap1" || low == "srgb_ap1_scene")
        return GfColorSpaceNames->SRGBAP1;
    if (low == "g22_adobergb" || low == "g22_adobergb_scene")
        return GfColorSpaceNames->G22AdobeRGB;
    if (low == "lin_ciexyzd65" || low == "lin_ciexyzd65_scene" || low == "ciexyz")
        return GfColorSpaceNames->LinearCIEXYZD65;
    const TfToken tok(name);
    if (GfColorSpace::IsValid(tok))
        return tok;
    const TfToken lowTok(low);
    if (GfColorSpace::IsValid(lowTok))
        return lowTok;
    return TfToken();
}

GfVec3f HdUcrConvertColor(GfVec3f rgb, const std::string& srcColorSpace, const std::string& dstColorSpace)
{
    const TfToken srcTok = HdUcrResolveColorSpace(srcColorSpace);
    if (srcTok.IsEmpty())
        return rgb;
    TfToken dstTok = HdUcrResolveColorSpace(dstColorSpace);
    if (dstTok.IsEmpty())
        dstTok = GfColorSpaceNames->LinearRec709;
    if (srcTok == dstTok)
        return rgb;
    float v[3] = {rgb[0], rgb[1], rgb[2]};
    GfColorSpace(srcTok).ConvertRGBSpan(GfColorSpace(dstTok), TfSpan<float>(v, 3));
    return GfVec3f(v[0], v[1], v[2]);
}

bool HdUcrConvertColors(float* values, size_t count, uint32_t width, const std::string& srcColorSpace,
                        const std::string& dstColorSpace)
{
    const TfToken srcTok = HdUcrResolveColorSpace(srcColorSpace);
    if (srcTok.IsEmpty() || count == 0 || (width != 3 && width != 4))
        return false;
    TfToken dstTok = HdUcrResolveColorSpace(dstColorSpace);
    if (dstTok.IsEmpty())
        dstTok = GfColorSpaceNames->LinearRec709;
    if (srcTok == dstTok)
        return false;
    const GfColorSpace src(srcTok), dst(dstTok);
    if (width == 3)
        src.ConvertRGBSpan(dst, TfSpan<float>(values, count * 3));
    else
        src.ConvertRGBASpan(dst, TfSpan<float>(values, count * 4));
    for (size_t i = 0; i < count; ++i)
        for (uint32_t c = 0; c < 3; ++c)
            values[i * width + c] = std::max(values[i * width + c], 0.0f);
    return true;
}

std::shared_ptr<const ucr::TextureImage> HdUcrLoadTexture(const std::string& path,
                                                         const std::string& colorSpace,
                                                         std::string* error,
                                                         const std::string& workingColorSpace)
{
    if (TfStringEndsWith(LowerAscii(path), ".ies"))
        return LoadProfile(path, error);

    HioImage::SourceColorSpace source = HioImage::Raw;
    // By any of its names: the conversion below leaves the decoding of sRGB to what reads the pixels.
    if (HdUcrResolveColorSpace(colorSpace) == GfColorSpaceNames->SRGBRec709)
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

    TfToken dstToken = HdUcrResolveColorSpace(workingColorSpace);
    if (dstToken.IsEmpty())
        dstToken = GfColorSpaceNames->LinearRec709;
    TfToken srcToken;
    if (colorSpace == "auto")
    {
        if (image->IsColorSpaceSRGB())
            srcToken = GfColorSpaceNames->SRGBRec709;
        else if (channels >= 3)
            srcToken = GfColorSpaceNames->LinearRec709;
    }
    else
    {
        srcToken = HdUcrResolveColorSpace(colorSpace);
    }

    // Fast path when working in Linear Rec.709 with raw, linear Rec.709, or sRGB inputs (the GPU
    // decodes 8-bit sRGB on sample). Any other source/working space pair runs GfColorSpace conversion.
    const bool needsColorTransform =
        !srcToken.IsEmpty() && srcToken != dstToken &&
        !(dstToken == GfColorSpaceNames->LinearRec709 && srcToken == GfColorSpaceNames->SRGBRec709);

    const bool srgb = image->IsColorSpaceSRGB() && source != HioImage::Raw;
    auto result = std::make_shared<ucr::TextureImage>();
    result->width = width;
    result->height = height;
    const size_t pixels = size_t(width) * size_t(height);
    const size_t stride = size_t(channels) * componentSize;
    using Format = ucr::TextureImage::Format;
    std::vector<uint8_t> texels;

    if (needsColorTransform)
    {
        std::vector<float> rgba(pixels * 4);
        for (size_t i = 0; i < pixels; ++i)
        {
            float v[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            for (int c = 0; c < channels && c < 4; ++c)
                v[c] = Component(raw.data() + i * stride + size_t(c) * componentSize, type);
            if (channels == 1)
                v[1] = v[2] = v[0];
            else if (channels == 2)
                v[3] = v[1], v[1] = v[2] = v[0];
            std::memcpy(rgba.data() + i * 4, v, 4 * sizeof(float));
        }
        GfColorSpace(srcToken).ConvertRGBASpan(GfColorSpace(dstToken), TfSpan<float>(rgba.data(), rgba.size()));
        bool fitsHalf = true;
        for (size_t i = 0; i < rgba.size() && fitsHalf; ++i)
            fitsHalf = std::fabs(rgba[i]) <= 65504.0f;
        if (!fitsHalf)
        {
            result->format = Format::Rgba32Float;
            texels.resize(pixels * 16);
            std::memcpy(texels.data(), rgba.data(), texels.size());
        }
        else
        {
            result->format = Format::Rgba16Float;
            texels.resize(pixels * 8);
            GfHalf* o = reinterpret_cast<GfHalf*>(texels.data());
            for (size_t i = 0; i < rgba.size(); ++i)
                o[i] = GfHalf(rgba[i]);
        }
    }
    else if (type == HioTypeUnsignedByte || type == HioTypeUnsignedByteSRGB)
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
    result->reload = [path, colorSpace, workingColorSpace, format0]() {
        std::string ignored;
        std::shared_ptr<const ucr::TextureImage> again =
            HdUcrLoadTexture(path, colorSpace, &ignored, workingColorSpace);
        std::shared_ptr<const std::vector<uint8_t>> texels = again ? again->pixels() : nullptr;
        return texels && again->format == format0 ? *texels : std::vector<uint8_t>();
    };
    return result;
}

namespace {

enum class DomeLayout
{
    LatLong,
    MirroredBall,
    Angular,
    VerticalCross,
};

DomeLayout DomeLayoutOf(ucr::TextureImage const& image, const std::string& layout)
{
    if (layout == "mirroredBall")
        return DomeLayout::MirroredBall;
    if (layout == "angular")
        return DomeLayout::Angular;
    if (layout == "cubeMapVerticalCross")
        return DomeLayout::VerticalCross;
    if (layout == "automatic" && image.width > 0 && int64_t(image.width) * 4 == int64_t(image.height) * 3)
        return DomeLayout::VerticalCross;
    return DomeLayout::LatLong;
}

// Where in an image of width by height texels the light from direction d of the dome's frame is: x
// across from the left and y up from the bottom, in texels. box is the part of the image, left,
// bottom, right and top, that the texels read for it are of: a face of the cube, or all of it.
void DomeSpot(DomeLayout layout, GfVec3d const& d, double width, double height, double* x, double* y, double box[4])
{
    box[0] = box[1] = 0.0;
    box[2] = width;
    box[3] = height;
    if (layout == DomeLayout::VerticalCross)
    {
        // The faces from the top: +Y; -X, +Z and +X; -Y; -Z, which is upside down. u goes right
        // and v up in a face, both from -1 to 1.
        const double ax = std::fabs(d[0]), ay = std::fabs(d[1]), az = std::fabs(d[2]);
        int column = 1, row = 1;
        double u = 0.0, v = 0.0;
        if (ay >= ax && ay >= az)
        {
            row = d[1] > 0.0 ? 0 : 2;
            u = d[0] / ay;
            v = (d[1] > 0.0 ? -d[2] : d[2]) / ay;
        }
        else if (ax >= az)
        {
            column = d[0] > 0.0 ? 2 : 0;
            u = (d[0] > 0.0 ? -d[2] : d[2]) / ax;
            v = d[1] / ax;
        }
        else
        {
            row = d[2] > 0.0 ? 1 : 3;
            u = d[0] / az;
            v = (d[2] > 0.0 ? d[1] : -d[1]) / az;
        }
        const double faceWidth = width / 3.0, faceHeight = height / 4.0;
        *x = (column + 0.5 * (u + 1.0)) * faceWidth;
        *y = height - (row + 0.5 * (1.0 - v)) * faceHeight;
        box[0] = column * faceWidth;
        box[2] = box[0] + faceWidth;
        box[3] = height - row * faceHeight;
        box[1] = box[3] - faceHeight;
        return;
    }
    // A disc that touches the image's edges: u goes right and v up, and the radius is 1 at its rim,
    // where every point is -Z.
    double u = 1.0, v = 0.0;
    if (layout == DomeLayout::Angular)
    {
        // The angle from +Z is the radius.
        const double across = std::sqrt(d[0] * d[0] + d[1] * d[1]);
        const double radius = std::acos(std::clamp(d[2], -1.0, 1.0)) / M_PI;
        if (across > 0.0)
        {
            u = d[0] * radius / across;
            v = d[1] * radius / across;
        }
        else
            u = radius;
    }
    else if (d[2] > -1.0)
    {
        // The ball's normal where it reflects d into the camera, which is far away on +Z.
        const double length = std::sqrt(2.0 * (1.0 + d[2]));
        u = d[0] / length;
        v = d[1] / length;
    }
    // Half a texel inside the rim at most: past it the image shows nothing.
    const double radius = std::sqrt(u * u + v * v), most = 1.0 - 1.0 / std::min(width, height);
    if (radius > most && radius > 0.0)
    {
        u *= most / radius;
        v *= most / radius;
    }
    *x = 0.5 * (u + 1.0) * width;
    *y = 0.5 * (v + 1.0) * height;
}

// The texels of the lat-long a dome's image in another layout is, rows bottom to top, as 16-bit
// floats or as 32-bit ones; empty when the image has no texels.
std::vector<uint8_t> DomeLatLongTexels(ucr::TextureImage const& source, DomeLayout layout, int width, int height,
                                       bool wide)
{
    const std::shared_ptr<const std::vector<uint8_t>> texels = source.pixels();
    if (!texels)
        return {};
    const int sourceWidth = source.width, sourceHeight = source.height;
    std::vector<GfVec4f> linear(size_t(sourceWidth) * size_t(sourceHeight));
    WorkParallelForN(size_t(sourceHeight), [&](size_t begin, size_t end) {
        for (size_t i = begin * size_t(sourceWidth); i < end * size_t(sourceWidth); ++i)
            linear[i] = HdUcrTexel(source, texels->data(), i);
    });
    const auto at = [&](int x, int y) {
        return linear[size_t(std::clamp(y, 0, sourceHeight - 1)) * size_t(sourceWidth) +
                      size_t(std::clamp(x, 0, sourceWidth - 1))];
    };
    std::vector<uint8_t> out(size_t(width) * size_t(height) * (wide ? 16 : 8));
    // Each texel is the mean of four directions in it, each read between the four texels round it.
    const int fine = 2;
    WorkParallelForN(size_t(height), [&](size_t begin, size_t end) {
        for (size_t row = begin; row < end; ++row)
            for (int column = 0; column < width; ++column)
            {
                GfVec4f sum(0.0f);
                for (int j = 0; j < fine; ++j)
                    for (int i = 0; i < fine; ++i)
                    {
                        // As the kernels have it (ucr_dome_direction).
                        const double s = (column + (i + 0.5) / fine) / width, t = (double(row) + (j + 0.5) / fine) / height;
                        const double lon = M_PI - 2.0 * M_PI * s, lat = (t - 0.5) * M_PI;
                        const GfVec3d d(std::cos(lat) * std::sin(lon), std::sin(lat), std::cos(lat) * std::cos(lon));
                        double x = 0.0, y = 0.0, box[4];
                        DomeSpot(layout, d, sourceWidth, sourceHeight, &x, &y, box);
                        // Texel centres are at halves; none is read from outside the box.
                        x = std::clamp(x, box[0] + 0.5, std::max(box[2] - 0.5, box[0] + 0.5)) - 0.5;
                        y = std::clamp(y, box[1] + 0.5, std::max(box[3] - 0.5, box[1] + 0.5)) - 0.5;
                        const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
                        const float fx = float(x - x0), fy = float(y - y0);
                        sum += (at(x0, y0) * (1.0f - fx) + at(x0 + 1, y0) * fx) * (1.0f - fy) +
                               (at(x0, y0 + 1) * (1.0f - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
                    }
                sum /= float(fine * fine);
                const size_t index = row * size_t(width) + size_t(column);
                if (wide)
                    std::memcpy(out.data() + index * 16, sum.data(), 16);
                else
                {
                    GfHalf* half = reinterpret_cast<GfHalf*>(out.data() + index * 8);
                    for (int c = 0; c < 4; ++c)
                        half[c] = GfHalf(std::clamp(sum[c], -65504.0f, 65504.0f));
                }
            }
    });
    return out;
}

}  // namespace

std::shared_ptr<const ucr::TextureImage> HdUcrDomeAsLatLong(std::shared_ptr<const ucr::TextureImage> const& image,
                                                            const std::string& layout)
{
    if (!image || image->width <= 0 || image->height <= 0)
        return image;
    const DomeLayout kind = DomeLayoutOf(*image, layout);
    if (kind == DomeLayout::LatLong)
        return image;
    // As many texels along the equator as the image has there: four faces of the cube, or about the
    // rim of the disc, which is twice its width in a lat-long of that many rows.
    const int rows = kind == DomeLayout::VerticalCross ? 2 * std::max(image->width / 3, 1)
                                                       : std::max(std::min(image->width, image->height), 1);
    const int height = std::min(rows, 4096), width = 2 * height;
    const bool wide = image->format == ucr::TextureImage::Format::Rgba32Float;
    std::vector<uint8_t> texels = DomeLatLongTexels(*image, kind, width, height, wide);
    if (texels.empty())
        return image;
    auto result = std::make_shared<ucr::TextureImage>();
    result->width = width;
    result->height = height;
    result->format = wide ? ucr::TextureImage::Format::Rgba32Float : ucr::TextureImage::Format::Rgba16Float;
    result->setPixels(std::move(texels));
    // Made again on demand from the image it is of, whose own texels are read again for it.
    result->reload = [image, kind, width, height, wide]() {
        std::vector<uint8_t> again = DomeLatLongTexels(*image, kind, width, height, wide);
        image->releasePixels();
        return again;
    };
    image->releasePixels();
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
