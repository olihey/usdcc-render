#include "hydra/backPlate.h"

#include "hydra/textureLoader.h"

#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/work/loops.h>
#include <pxr/imaging/hd/backPlateSchema.h>
#include <pxr/imaging/hd/cameraSchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/usd/sdf/assetPath.h>

#include <algorithm>
#include <cmath>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

template <typename Handle, typename T>
T Value(Handle const& source, T const& fallback)
{
    return source ? T(source->GetTypedValue(0.0f)) : fallback;
}

std::string AssetPath(HdAssetPathDataSourceHandle const& source)
{
    const SdfAssetPath asset = Value(source, SdfAssetPath());
    return asset.GetResolvedPath().empty() ? asset.GetAssetPath() : asset.GetResolvedPath();
}

void ReadPlates(HdContainerDataSourceHandle const& prim, bool own, std::vector<HdUcrBackPlate>* plates)
{
    const HdCameraSchema camera = HdCameraSchema::GetFromParent(prim);
    if (!camera)
        return;
    const HdBackPlateContainerSchema container = camera.GetBackPlate();
    if (!container)
        return;
    const TfTokenVector names = container.GetNames();
    if (names.empty())
        return;
    // Apertures and the focal length are in one unit, the focus distance in the scene's.
    const bool orthographic =
        Value(camera.GetProjection(), HdCameraSchemaTokens->perspective) == HdCameraSchemaTokens->orthographic;
    const GfVec2f aperture(Value(camera.GetHorizontalAperture(), 0.0f), Value(camera.GetVerticalAperture(), 0.0f));
    const float focalLength = Value(camera.GetFocalLength(), 0.0f);
    const float focusDistance = Value(camera.GetFocusDistance(), 0.0f);
    const float view = orthographic ? 1.0f : focalLength > 0.0f ? focusDistance / focalLength : 0.0f;
    GfMatrix4d toWorld(1.0);
    if (!own)
        if (const HdMatrixDataSourceHandle matrix = HdXformSchema::GetFromParent(prim).GetMatrix())
            toWorld = matrix->GetTypedValue(0.0f);

    for (TfToken const& name : names)
    {
        const HdBackPlateSchema plate = container.Get(name);
        if (!plate)
            continue;
        // UsdGeom's word for a plate no camera sees is mute, Hydra's none.
        static const TfToken mute("mute");
        const TfToken visibility = Value(plate.GetPlateVisibility(), HdBackPlateSchemaTokens->solo);
        if (visibility == mute || visibility == HdBackPlateSchemaTokens->none ||
            (!own && visibility != HdBackPlateSchemaTokens->all))
            continue;
        HdUcrBackPlate read;
        read.own = own;
        const GfVec2f scale = Value(plate.GetScaleTweak(), GfVec2f(1.0f));
        read.size = GfVec2f(aperture[0] * scale[0] * view, aperture[1] * scale[1] * view);
        if (!std::isfinite(read.size[0]) || !std::isfinite(read.size[1]) || read.size[0] == 0.0f || read.size[1] == 0.0f)
            continue;
        // The camera looks down -z.
        const GfVec3f turn = Value(plate.GetRotateXYZTweak(), GfVec3f(0.0f));
        GfVec3d move(Value(plate.GetTranslateTweak(), GfVec3f(0.0f)));
        move[2] -= double(focusDistance);
        GfMatrix4d local;
        local.SetTransform(GfRotation(GfVec3d(0, 0, 1), turn[2]) * GfRotation(GfVec3d(0, 1, 0), turn[1]) *
                               GfRotation(GfVec3d(1, 0, 0), turn[0]),
                           move);
        read.place = local * toWorld;
        read.image = AssetPath(plate.GetImage());
        read.alphaImage = AssetPath(plate.GetAlphaImage());
        read.slope = Value(plate.GetLumaSlope(), GfVec3f(1.0f));
        read.offset = Value(plate.GetLumaOffset(), GfVec3f(0.0f));
        read.power = Value(plate.GetLumaPower(), GfVec3f(1.0f));
        plates->push_back(std::move(read));
    }
}

// A texel between four, the image's edge repeated past it.
GfVec4f Texel(int width, int height, std::vector<float> const& texels, float u, float v)
{
    const float x = u * float(width) - 0.5f, y = v * float(height) - 0.5f;
    const float fx = std::floor(x), fy = std::floor(y);
    const int x0 = std::clamp(int(fx), 0, width - 1), x1 = std::clamp(int(fx) + 1, 0, width - 1);
    const int y0 = std::clamp(int(fy), 0, height - 1), y1 = std::clamp(int(fy) + 1, 0, height - 1);
    const float tx = x - fx, ty = y - fy;
    const auto at = [&](int col, int row) {
        const float* p = &texels[(size_t(row) * size_t(width) + size_t(col)) * 4u];
        return GfVec4f(p[0], p[1], p[2], p[3]);
    };
    return (at(x0, y0) * (1.0f - tx) + at(x1, y0) * tx) * (1.0f - ty) + (at(x0, y1) * (1.0f - tx) + at(x1, y1) * tx) * ty;
}

// How many samples a pixel takes of the plates, along each axis.
const int kFine = 4;

}  // namespace

std::vector<HdUcrBackPlate> HdUcrReadBackPlates(HdSceneIndexBaseRefPtr const& sceneIndex, SdfPath const& camera,
                                                SdfPathVector const& cameras)
{
    std::vector<HdUcrBackPlate> plates;
    if (!sceneIndex)
        return plates;
    if (!camera.IsEmpty())
        ReadPlates(sceneIndex->GetPrim(camera).dataSource, true, &plates);
    for (SdfPath const& other : cameras)
        if (other != camera)
            ReadPlates(sceneIndex->GetPrim(other).dataSource, false, &plates);
    return plates;
}

std::shared_ptr<const HdUcrBackdrop::Picture> HdUcrBackdrop::_Picture(std::string const& path, bool color)
{
    if (path.empty())
        return nullptr;
    const auto key = std::make_pair(path, color);
    if (const auto found = _pictures.find(key); found != _pictures.end())
        return found->second;
    std::shared_ptr<const Picture> result;
    std::string error;
    // An image of 8 bits is sRGB, as a texture's is. An alpha is a value as it is.
    const std::shared_ptr<const ucr::TextureImage> image =
        HdUcrLoadTexture(path, color ? "auto" : "raw", &error, _workingColorSpace);
    const std::shared_ptr<const std::vector<uint8_t>> pixels = image ? image->pixels() : nullptr;
    if (!pixels || image->width <= 0 || image->height <= 0)
        TF_WARN("usdcc Render: back plate image %s: %s", path.c_str(), error.empty() ? "cannot read" : error.c_str());
    else
    {
        auto picture = std::make_shared<Picture>();
        using Format = ucr::TextureImage::Format;
        picture->grey = image->format == Format::R8 || image->format == Format::R8Srgb || image->format == Format::R16Float;
        Level level;
        level.width = image->width;
        level.height = image->height;
        level.texels.resize(size_t(level.width) * size_t(level.height) * 4u);
        WorkParallelForN(size_t(level.height), [&](size_t begin, size_t end) {
            for (size_t i = begin * size_t(level.width); i < end * size_t(level.width); ++i)
            {
                const GfVec4f texel = HdUcrTexel(*image, pixels->data(), i);
                std::copy(texel.data(), texel.data() + 4, &level.texels[i * 4u]);
            }
        });
        // Each level the mean of the one before, two texels by two.
        while (level.width > 1 || level.height > 1)
        {
            Level half;
            half.width = std::max(1, level.width / 2);
            half.height = std::max(1, level.height / 2);
            half.texels.resize(size_t(half.width) * size_t(half.height) * 4u);
            for (int y = 0; y < half.height; ++y)
                for (int x = 0; x < half.width; ++x)
                    for (size_t c = 0; c < 4; ++c)
                    {
                        const int x1 = std::min(2 * x + 1, level.width - 1), y1 = std::min(2 * y + 1, level.height - 1);
                        const auto at = [&](int col, int row) {
                            return level.texels[(size_t(row) * size_t(level.width) + size_t(col)) * 4u + c];
                        };
                        half.texels[(size_t(y) * size_t(half.width) + size_t(x)) * 4u + c] =
                            0.25f * (at(2 * x, 2 * y) + at(x1, 2 * y) + at(2 * x, y1) + at(x1, y1));
                    }
            picture->levels.push_back(std::move(level));
            level = std::move(half);
        }
        picture->levels.push_back(std::move(level));
        result = std::move(picture);
    }
    _pictures[key] = result;
    return result;
}

std::shared_ptr<const std::vector<float>> HdUcrBackdrop::Get(std::vector<HdUcrBackPlate> const& plates,
                                                             GfMatrix4d const& worldToView,
                                                             GfMatrix4d const& projection, const float ndc[4],
                                                             int width, int height,
                                                             std::string const& workingColorSpace)
{
    if (plates.empty() || width <= 0 || height <= 0)
    {
        _plates.clear();
        _pictures.clear();
        _image = nullptr;
        return nullptr;
    }
    // A camera's own plate is where it is in the camera's view, wherever the camera goes.
    std::vector<GfMatrix4d> toClip;
    for (HdUcrBackPlate const& plate : plates)
        toClip.push_back(plate.own ? plate.place * projection : plate.place * worldToView * projection);
    if (_image && plates == _plates && toClip == _toClip && std::equal(ndc, ndc + 4, _ndc) && width == _width &&
        height == _height && workingColorSpace == _workingColorSpace)
        return _image;
    if (workingColorSpace != _workingColorSpace)
        _pictures.clear();
    _workingColorSpace = workingColorSpace;
    _plates = plates;
    _toClip = toClip;
    std::copy(ndc, ndc + 4, _ndc);
    _width = width;
    _height = height;

    // Each plate as what takes a place of the projection to its card, and what it shows there.
    struct Card
    {
        GfMatrix3d fromNdc;  // (x, y, 1) of the projection to (u, v, 1) of the card, times one over w
        double distance = 0.0;
        std::shared_ptr<const Picture> image, alpha;
        bool black = false;
        GfVec3f slope, offset, power;
        bool graded = false;
    };
    std::vector<Card> cards;
    // The files of plates that are gone go too. One that could not be read is not tried again while a plate
    // has it.
    for (auto it = _pictures.begin(); it != _pictures.end();)
    {
        const bool used = std::any_of(plates.begin(), plates.end(), [&](HdUcrBackPlate const& plate) {
            return it->first.first == (it->first.second ? plate.image : plate.alphaImage);
        });
        it = used ? std::next(it) : _pictures.erase(it);
    }
    for (size_t i = 0; i < plates.size(); ++i)
    {
        HdUcrBackPlate const& plate = plates[i];
        GfMatrix4d const& m = toClip[i];
        // The card is the plane z = 0 of its space: x, y and 1 to the projection's x, y and w.
        const GfMatrix3d toNdc(m[0][0], m[0][1], m[0][3], m[1][0], m[1][1], m[1][3], m[3][0], m[3][1], m[3][3]);
        if (std::fabs(toNdc.GetDeterminant()) < 1e-30)
            continue;  // seen edge on
        Card card;
        // And x and y to the image's u and v.
        const GfMatrix3d toImage(1.0 / double(plate.size[0]), 0.0, 0.0, 0.0, 1.0 / double(plate.size[1]), 0.0, 0.5, 0.5, 1.0);
        card.fromNdc = toNdc.GetInverse() * toImage;
        card.distance = m[3][3];  // of its middle
        card.image = _Picture(plate.image, true);
        card.alpha = _Picture(plate.alphaImage, false);
        // UsdGeom: a plate whose image cannot be read is black.
        card.black = !card.image;
        card.slope = plate.slope;
        card.offset = plate.offset;
        card.power = plate.power;
        card.graded = plate.slope != GfVec3f(1.0f) || plate.offset != GfVec3f(0.0f) || plate.power != GfVec3f(1.0f);
        cards.push_back(std::move(card));
    }
    if (cards.empty())
    {
        _image = nullptr;
        return nullptr;
    }
    // The furthest first: the nearer ones go over it.
    std::stable_sort(cards.begin(), cards.end(), [](Card const& a, Card const& b) { return a.distance > b.distance; });

    auto image = std::make_shared<std::vector<float>>(size_t(width) * size_t(height) * 4u, 0.0f);
    const auto level = [](Picture const& picture, double texelsAcross) {
        const int last = int(picture.levels.size()) - 1;
        return std::clamp(int(std::floor(std::log2(std::max(texelsAcross, 1.0)))), 0, last);
    };
    WorkParallelForN(size_t(height), [&](size_t begin, size_t end) {
        for (size_t row = begin; row < end; ++row)
            for (int col = 0; col < width; ++col)
            {
                float* pixel = &(*image)[(row * size_t(width) + size_t(col)) * 4u];
                for (Card const& card : cards)
                {
                    const auto uvAt = [&](double x, double y, double* u, double* v) {
                        const GfVec3d at = GfVec3d(x * double(ndc[0]) + double(ndc[2]), y * double(ndc[1]) + double(ndc[3]), 1.0) *
                                           card.fromNdc;
                        // One over w: behind the camera it is below 0.
                        if (!(at[2] > 0.0))
                            return false;
                        *u = at[0] / at[2];
                        *v = at[1] / at[2];
                        return true;
                    };
                    // How much of the image a sample of the pixel spans, for the level to read it at.
                    double u0, v0, u1, v1, u2, v2, across = 1.0;
                    const double x = double(col) + 0.5, y = double(row) + 0.5;
                    if (uvAt(x, y, &u0, &v0) && uvAt(x + 1.0, y, &u1, &v1) && uvAt(x, y + 1.0, &u2, &v2))
                        across = std::max(std::hypot(u1 - u0, v1 - v0), std::hypot(u2 - u0, v2 - v0)) / double(kFine);
                    GfVec4f sum(0.0f);
                    for (int j = 0; j < kFine; ++j)
                        for (int i = 0; i < kFine; ++i)
                        {
                            double u, v;
                            if (!uvAt(double(col) + (i + 0.5) / kFine, double(row) + (j + 0.5) / kFine, &u, &v) || u < 0.0 ||
                                u > 1.0 || v < 0.0 || v > 1.0)
                                continue;
                            GfVec3f color(0.0f);
                            if (card.image)
                            {
                                Level const& from =
                                    card.image->levels[size_t(level(*card.image, across * card.image->levels[0].width))];
                                const GfVec4f texel = Texel(from.width, from.height, from.texels, float(u), float(v));
                                color = GfVec3f(texel[0], texel[1], texel[2]);
                            }
                            if (card.graded)
                                for (size_t c = 0; c < 3; ++c)
                                    color[c] = std::pow(std::max(color[c] * card.slope[c] + card.offset[c], 0.0f), card.power[c]);
                            float alpha = 1.0f;
                            if (card.alpha)
                            {
                                Level const& from =
                                    card.alpha->levels[size_t(level(*card.alpha, across * card.alpha->levels[0].width))];
                                const GfVec4f texel = Texel(from.width, from.height, from.texels, float(u), float(v));
                                // Its one channel, the second of two, the fourth of four; three have none.
                                alpha = std::clamp(card.alpha->grey ? texel[0] : texel[3], 0.0f, 1.0f);
                            }
                            sum += GfVec4f(color[0] * alpha, color[1] * alpha, color[2] * alpha, alpha);
                        }
                    sum /= float(kFine * kFine);
                    for (size_t c = 0; c < 4; ++c)
                        pixel[c] = sum[c] + (1.0f - sum[3]) * pixel[c];
                }
            }
    });
    _image = std::move(image);
    return _image;
}

PXR_NAMESPACE_CLOSE_SCOPE
