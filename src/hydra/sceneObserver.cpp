#include "hydra/sceneObserver.h"

#include "core/aov.h"

#include "hydra/subdivision.h"
#include "hydra/textureLoader.h"
#include "core/ies.h"
#include "core/light_tree.h"
#include "material/compiler.h"

#include <unordered_map>

#include <pxr/base/arch/hash.h>
#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec2h.h>
#include <pxr/base/gf/vec2i.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3h.h>
#include <pxr/base/gf/vec3i.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/gf/vec4h.h>
#include <pxr/base/gf/vec4i.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/fileUtils.h>
#include <pxr/base/work/loops.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/resolvedPath.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/categoriesSchema.h>
#include <pxr/imaging/hd/dataSourceMaterialNetworkInterface.h>
#include <pxr/imaging/hd/instancedBySchema.h>
#include <pxr/imaging/hd/legacyDisplayStyleSchema.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/usd/usdLux/blackbody.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/primOriginSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/meshSchema.h>
#include <pxr/imaging/hd/meshTopology.h>
#include <pxr/imaging/hd/meshUtil.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/purposeSchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderSettingsSchema.h>
#include <pxr/imaging/hd/sceneGlobalsSchema.h>
#include <pxr/imaging/hd/rprim.h>
#include <pxr/imaging/hd/sceneIndexPrimView.h>
#include <pxr/imaging/hd/subdivisionTagsSchema.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/imaging/hdMtlx/hdMtlx.h>
#include <pxr/usd/sdf/assetPath.h>

#include <MaterialXFormat/XmlIo.h>
#include <pxr/imaging/pxOsd/subdivTags.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

PXR_NAMESPACE_OPEN_SCOPE

namespace mx = MaterialX;

namespace {

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         (displayColor)
                         (mtlx)
                         (guide)
                         (proxy)
                         (file)
                         (sourceColorSpace)
                         (sRGB)
                         (raw)
                         (automatic)
                         (latlong));

// Nested instancers deeper than this are cut off; it guards against cycles.
constexpr int kMaxInstancingDepth = 16;

// Scene-linear radiance of the dome that lights a scene without lights, as Storm's default
// lighting does. Camera rays do not see it (SceneDesc::domeIsDefault).
constexpr float kDefaultDomeRadiance = 1.0f;

template <typename T>
T TypedValue(typename HdTypedSampledDataSource<T>::Handle const& ds, T fallback)
{
    return ds ? ds->GetTypedValue(0.0f) : fallback;
}

VtValue SampledValue(HdDataSourceBaseHandle const& ds)
{
    if (HdSampledDataSourceHandle sampled = HdSampledDataSource::Cast(ds))
        return sampled->GetValue(0.0f);
    return VtValue();
}

GfMatrix4d PrimTransform(HdContainerDataSourceHandle const& prim)
{
    HdXformSchema xform = HdXformSchema::GetFromParent(prim);
    if (HdMatrixDataSourceHandle matrix = xform.GetMatrix())
        return matrix->GetTypedValue(0.0f);
    return GfMatrix4d(1.0);
}

bool PrimVisible(HdContainerDataSourceHandle const& prim)
{
    return TypedValue<bool>(HdVisibilitySchema::GetFromParent(prim).GetVisibility(), true);
}

bool PrimRenderable(HdContainerDataSourceHandle const& prim)
{
    if (!PrimVisible(prim))
        return false;
    const TfToken purpose =
        TypedValue<TfToken>(HdPurposeSchema::GetFromParent(prim).GetPurpose(), TfToken());
    return purpose != _tokens->guide && purpose != _tokens->proxy;
}

VtValue PrimvarValue(HdContainerDataSourceHandle const& prim, TfToken const& name,
                     TfToken* interpolation = nullptr)
{
    HdPrimvarSchema primvar = HdPrimvarsSchema::GetFromParent(prim).GetPrimvar(name);
    if (!primvar)
        return VtValue();
    if (interpolation)
        *interpolation = TypedValue<TfToken>(primvar.GetInterpolation(), TfToken());
    if (HdSampledDataSourceHandle value = primvar.GetFlattenedPrimvarValue())
        return value->GetValue(0.0f);
    return VtValue();
}

VtVec3fArray ToVec3fArray(VtValue const& value)
{
    if (value.IsHolding<VtVec3fArray>())
        return value.UncheckedGet<VtVec3fArray>();
    if (value.IsHolding<VtVec3dArray>())
    {
        const VtVec3dArray& in = value.UncheckedGet<VtVec3dArray>();
        VtVec3fArray out(in.size());
        for (size_t i = 0; i < in.size(); ++i)
            out[i] = GfVec3f(in[i]);
        return out;
    }
    if (value.IsHolding<VtVec3hArray>())
    {
        const VtVec3hArray& in = value.UncheckedGet<VtVec3hArray>();
        VtVec3fArray out(in.size());
        for (size_t i = 0; i < in.size(); ++i)
            out[i] = GfVec3f(in[i]);
        return out;
    }
    return VtVec3fArray();
}

std::vector<GfQuatd> ToQuatArray(VtValue const& value)
{
    std::vector<GfQuatd> out;
    if (value.IsHolding<VtQuathArray>())
        for (const GfQuath& q : value.UncheckedGet<VtQuathArray>())
            out.emplace_back(q);
    else if (value.IsHolding<VtQuatfArray>())
        for (const GfQuatf& q : value.UncheckedGet<VtQuatfArray>())
            out.emplace_back(q);
    else if (value.IsHolding<VtQuatdArray>())
        for (const GfQuatd& q : value.UncheckedGet<VtQuatdArray>())
            out.push_back(q);
    return out;
}

bool ToColor(VtValue const& value, GfVec3f* color)
{
    if (value.IsHolding<GfVec3f>())
        *color = value.UncheckedGet<GfVec3f>();
    else if (value.IsHolding<GfVec3d>())
        *color = GfVec3f(value.UncheckedGet<GfVec3d>());
    else if (value.IsHolding<GfVec4f>())
    {
        const GfVec4f& c = value.UncheckedGet<GfVec4f>();
        *color = GfVec3f(c[0], c[1], c[2]);
    }
    else if (value.IsHolding<VtVec3fArray>() && !value.UncheckedGet<VtVec3fArray>().empty())
        *color = value.UncheckedGet<VtVec3fArray>()[0];
    else
        return false;
    return true;
}

bool ToFloat(VtValue const& value, float* result)
{
    if (value.IsHolding<float>())
        *result = value.UncheckedGet<float>();
    else if (value.IsHolding<double>())
        *result = float(value.UncheckedGet<double>());
    else if (value.IsHolding<int>())
        *result = float(value.UncheckedGet<int>());
    else if (value.IsHolding<bool>())
        *result = value.UncheckedGet<bool>() ? 1.0f : 0.0f;
    else
        return false;
    return true;
}

// A light's emitted colour: intensity * 2^exposure * colour, tinted by its colour temperature
// when that is on (UsdLux's blackbody, normalised to unit luminance).
GfVec3f LightEmission(HdContainerDataSourceHandle const& light)
{
    float intensity = 1.0f, exposure = 0.0f, enableTemperature = 0.0f, temperature = 6500.0f;
    GfVec3f color(1.0f);
    ToFloat(SampledValue(light->Get(HdLightTokens->intensity)), &intensity);
    ToFloat(SampledValue(light->Get(HdLightTokens->exposure)), &exposure);
    ToColor(SampledValue(light->Get(HdLightTokens->color)), &color);
    ToFloat(SampledValue(light->Get(HdLightTokens->enableColorTemperature)), &enableTemperature);
    ToFloat(SampledValue(light->Get(HdLightTokens->colorTemperature)), &temperature);
    GfVec3f emission = color * (intensity * std::exp2(exposure));
    if (enableTemperature != 0.0f)
        emission = GfCompMult(emission, UsdLuxBlackbodyTemperatureAsRgb(temperature));
    return emission;
}

float Luminance(GfVec3f const& c)
{
    return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

// A texel as linear RGB, any of TextureImage's formats.
GfVec3f TexelRgb(ucr::TextureImage const& image, const uint8_t* pixels, size_t index)
{
    using Format = ucr::TextureImage::Format;
    const auto srgb = [](float c) {
        return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    const uint8_t* p = pixels + index * image.bytesPerPixel();
    switch (image.format)
    {
    case Format::R8: return GfVec3f(p[0] / 255.0f);
    case Format::R8Srgb: return GfVec3f(srgb(p[0] / 255.0f));
    case Format::Rg8: return GfVec3f(p[0] / 255.0f);
    case Format::Rgba8: return GfVec3f(p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f);
    case Format::Rgba8Srgb: return GfVec3f(srgb(p[0] / 255.0f), srgb(p[1] / 255.0f), srgb(p[2] / 255.0f));
    case Format::R16Float:
    case Format::Rg16Float: return GfVec3f(float(reinterpret_cast<const GfHalf*>(p)[0]));
    case Format::Rgba16Float:
    {
        const GfHalf* h = reinterpret_cast<const GfHalf*>(p);
        return GfVec3f(float(h[0]), float(h[1]), float(h[2]));
    }
    case Format::Rgba32Float:
    {
        const float* f = reinterpret_cast<const float*>(p);
        return GfVec3f(f[0], f[1], f[2]);
    }
    }
    return GfVec3f(0.0f);
}

// The cells of a w x h grid along a generalised Hilbert curve (Cerveny's gilbert2d): each step
// moves to a neighbouring cell, for any w and h.
void Gilbert(int x, int y, int ax, int ay, int bx, int by, std::vector<uint32_t>* order, int gridWidth)
{
    const auto sgn = [](int v) { return (v > 0) - (v < 0); };
    const auto half = [](int v) { return v >= 0 ? v / 2 : -((-v + 1) / 2); };  // floor(v / 2)
    const int w = std::abs(ax + ay), h = std::abs(bx + by);
    const int dax = sgn(ax), day = sgn(ay), dbx = sgn(bx), dby = sgn(by);
    if (h == 1)
    {
        for (int i = 0; i < w; ++i, x += dax, y += day)
            order->push_back(uint32_t(y * gridWidth + x));
        return;
    }
    if (w == 1)
    {
        for (int i = 0; i < h; ++i, x += dbx, y += dby)
            order->push_back(uint32_t(y * gridWidth + x));
        return;
    }
    int ax2 = half(ax), ay2 = half(ay), bx2 = half(bx), by2 = half(by);
    const int w2 = std::abs(ax2 + ay2), h2 = std::abs(bx2 + by2);
    if (2 * w > 3 * h)
    {
        if ((w2 % 2) != 0 && w > 2)
        {
            ax2 += dax;
            ay2 += day;
        }
        Gilbert(x, y, ax2, ay2, bx, by, order, gridWidth);
        Gilbert(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by, order, gridWidth);
        return;
    }
    if ((h2 % 2) != 0 && h > 2)
    {
        bx2 += dbx;
        by2 += dby;
    }
    Gilbert(x, y, bx2, by2, ax2, ay2, order, gridWidth);
    Gilbert(x + bx2, y + by2, ax, ay, bx - bx2, by - by2, order, gridWidth);
    Gilbert(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2),
            order, gridWidth);
}

std::vector<uint32_t> HilbertOrder(int w, int h)
{
    std::vector<uint32_t> order;
    order.reserve(size_t(w) * h);
    if (w >= h)
        Gilbert(0, 0, w, 0, 0, h, &order, w);
    else
        Gilbert(0, 0, 0, h, w, 0, &order, w);
    return order;
}

// A distant, rect, disk, sphere or cylinder light as the kernel samples it (kernel/light/light.h).
// Sizes take the transform's scale; a sphere scaled unevenly stays a sphere of the mean radius.
bool MakeLight(TfToken const& type, HdContainerDataSourceHandle const& light, GfMatrix4d const& xf,
               UcrLightGpu* gpu, std::vector<float>* lightData)
{
    const auto param = [&](TfToken const& name, float fallback) {
        float v = fallback;
        ToFloat(SampledValue(light->Get(name)), &v);
        return v;
    };
    const auto put = [](float* out, GfVec3d const& v) {
        for (int c = 0; c < 3; ++c)
            out[c] = float(v[c]);
    };
    const GfVec3f emission = LightEmission(light);
    const bool normalize = param(HdLightTokens->normalize, 0.0f) != 0.0f;

    GfVec3d axisX = xf.TransformDir(GfVec3d(1.0, 0.0, 0.0));
    GfVec3d axisY = xf.TransformDir(GfVec3d(0.0, 1.0, 0.0));
    GfVec3d axisZ = xf.TransformDir(GfVec3d(0.0, 0.0, 1.0));
    const double scaleX = axisX.Normalize(), scaleY = axisY.Normalize(), scaleZ = axisZ.Normalize();
    if (scaleX <= 0.0 || scaleY <= 0.0 || scaleZ <= 0.0)
        return false;
    put(gpu->position, xf.Transform(GfVec3d(0.0)));
    put(gpu->axisU, axisX);
    put(gpu->axisV, axisY);
    put(gpu->normal, -axisZ);  // UsdLux lights emit along -Z
    gpu->coneAngle = float(M_PI);
    gpu->cosHalfAngle = 1.0f;

    float area = 0.0f;
    if (type == HdPrimTypeTokens->distantLight)
    {
        // Radiance from a disc of the given angle; with normalize on, the irradiance of a
        // surface facing it is intensity itself.
        gpu->type = UCR_LIGHT_DISTANT;
        put(gpu->normal, axisZ);  // towards the light
        const float angle = std::max(param(HdLightTokens->angle, 0.53f), 0.0f);
        gpu->cosHalfAngle = std::cos(0.5f * angle * float(M_PI) / 180.0f);
        const float solidAngle = 2.0f * float(M_PI) * (1.0f - gpu->cosHalfAngle);
        GfVec3f radiance = emission;
        if (solidAngle <= 1e-9f)
            gpu->cosHalfAngle = 1.0f;  // a delta direction: radiance stands for irradiance
        else if (normalize)
            radiance /= solidAngle;
        put(gpu->radiance, GfVec3d(radiance));
        gpu->power = Luminance(solidAngle <= 1e-9f ? radiance : radiance * solidAngle);
        return gpu->power > 0.0f;
    }
    if (type == HdPrimTypeTokens->rectLight)
    {
        gpu->type = UCR_LIGHT_RECT;
        gpu->halfU = 0.5f * param(HdLightTokens->width, 1.0f) * float(scaleX);
        gpu->halfV = 0.5f * param(HdLightTokens->height, 1.0f) * float(scaleY);
        area = 4.0f * gpu->halfU * gpu->halfV;
    }
    else if (type == HdPrimTypeTokens->diskLight)
    {
        gpu->type = UCR_LIGHT_DISK;
        const float r = param(HdLightTokens->radius, 0.5f);
        gpu->halfU = r * float(scaleX);
        gpu->halfV = r * float(scaleY);
        area = float(M_PI) * gpu->halfU * gpu->halfV;
    }
    else if (type == HdPrimTypeTokens->sphereLight)
    {
        gpu->type = UCR_LIGHT_SPHERE;
        gpu->halfU = gpu->halfV = param(HdLightTokens->radius, 0.5f) * float(scaleX + scaleY + scaleZ) / 3.0f;
        area = 4.0f * float(M_PI) * gpu->halfU * gpu->halfU;
    }
    else
    {
        // Along local X, emitting from its side.
        gpu->type = UCR_LIGHT_CYLINDER;
        gpu->halfU = 0.5f * param(HdLightTokens->length, 1.0f) * float(scaleX);
        gpu->halfV = param(HdLightTokens->radius, 0.5f) * float(scaleY);
        area = 2.0f * float(M_PI) * gpu->halfV * 2.0f * gpu->halfU;
    }
    if (gpu->halfU < 0.0f || gpu->halfV < 0.0f)
        return false;
    gpu->area = area;
    // A sphere of radius 0 is a point light whose intensity is radiant intensity.
    const GfVec3f radiance = normalize && area > 0.0f ? emission / area : emission;
    put(gpu->radiance, GfVec3d(radiance));
    // Emitted power: radiance * area * pi for each emitting side, 4 pi intensity for a point.
    gpu->power = Luminance(radiance) * (area > 0.0f ? area * float(M_PI) : 4.0f * float(M_PI));

    // Shaping (UsdLuxShapingAPI): focus, and a cone that 90 degrees or more leaves off, as
    // other renderers do.
    gpu->focus = std::max(param(HdLightTokens->shapingFocus, 0.0f), 0.0f);
    GfVec3f tint(0.0f);
    ToColor(SampledValue(light->Get(HdLightTokens->shapingFocusTint)), &tint);
    put(gpu->focusTint, GfVec3d(tint));
    const float cone = param(HdLightTokens->shapingConeAngle, 180.0f);
    if (cone < 90.0f)
    {
        gpu->coneAngle = std::max(cone, 0.0f) * float(M_PI) / 180.0f;
        const float softness = std::clamp(param(HdLightTokens->shapingConeSoftness, 0.0f), 0.0f, 1.0f);
        gpu->coneSmoothStart = gpu->coneAngle * (1.0f - softness);
    }
    if (gpu->focus > 0.0f || gpu->coneAngle < float(M_PI))
        gpu->flags |= UCR_LIGHT_SHAPED;
    // The power the shaping lets through, for picking among lights: what focus keeps of the
    // light leaving each side (|cos|^focus averaged over a cosine-weighted hemisphere for rect
    // and disk lights, over all directions for the others, lerped towards the tint), and what
    // the cone keeps (its share of those directions).
    const bool oneSided = gpu->type == UCR_LIGHT_RECT || gpu->type == UCR_LIGHT_DISK;
    if (gpu->focus > 0.0f)
    {
        const float kept = oneSided ? 2.0f / (gpu->focus + 2.0f) : 1.0f / (gpu->focus + 1.0f);
        const float tintLum = std::clamp(Luminance(tint), 0.0f, 1.0f);
        gpu->power *= tintLum + (1.0f - tintLum) * kept;
    }
    if (gpu->coneAngle < float(M_PI))
    {
        const float s = std::sin(gpu->coneAngle);
        gpu->power *= oneSided ? s * s : 0.5f * (1.0f - std::cos(gpu->coneAngle));
    }

    // An IES profile: candela scale the radiance, divided by their mean over the sphere with
    // normalize on (core/ies.h).
    const VtValue iesFile = SampledValue(light->Get(HdLightTokens->shapingIesFile));
    if (iesFile.IsHolding<SdfAssetPath>())
    {
        const SdfAssetPath& asset = iesFile.UncheckedGet<SdfAssetPath>();
        const std::string path = asset.GetResolvedPath().empty() ? asset.GetAssetPath() : asset.GetResolvedPath();
        if (!path.empty())
        {
            std::string text, error;
            if (std::shared_ptr<ArAsset> file = ArGetResolver().OpenAsset(ArResolvedPath(path)))
                if (std::shared_ptr<const char> bytes = file->GetBuffer())
                    text.assign(bytes.get(), file->GetSize());
            ucr::IesProfile profile;
            if (text.empty())
                TF_WARN("usdcc Render: cannot read IES profile %s", path.c_str());
            else if (!ucr::parseIes(text, &profile, &error))
                TF_WARN("usdcc Render: IES profile %s: %s", path.c_str(), error.c_str());
            else
            {
                if (profile.photometricType != 1)
                    TF_WARN("usdcc Render: IES profile %s is not type C photometry; read as type C", path.c_str());
                const ucr::IesGrid grid = ucr::bakeIes(profile, param(HdLightTokens->shapingIesNormalize, 0.0f) != 0.0f);
                gpu->flags |= UCR_LIGHT_SHAPED | UCR_LIGHT_IES;
                gpu->dataOffset = uint32_t(lightData->size());
                gpu->mapWidth = uint32_t(grid.width);
                gpu->mapHeight = uint32_t(grid.height);
                gpu->iesAngleScale = param(HdLightTokens->shapingIesAngleScale, 0.0f);
                lightData->insert(lightData->end(), grid.values.begin(), grid.values.end());
                gpu->power *= float(grid.mean);
            }
        }
    }
    return gpu->power > 0.0f;
}

// Numbers of a VtValue, flattened: a scalar or vector, or an array of them. False for other
// types (strings, matrices).
template <typename V>
bool AppendVec(VtValue const& value, uint32_t* width, std::vector<float>* out)
{
    if (value.IsHolding<V>())
    {
        const V& v = value.UncheckedGet<V>();
        *width = uint32_t(V::dimension);
        for (size_t c = 0; c < V::dimension; ++c)
            out->push_back(float(v[c]));
        return true;
    }
    if (value.IsHolding<VtArray<V>>())
    {
        *width = uint32_t(V::dimension);
        for (const V& v : value.UncheckedGet<VtArray<V>>())
            for (size_t c = 0; c < V::dimension; ++c)
                out->push_back(float(v[c]));
        return true;
    }
    return false;
}

template <typename T>
bool AppendScalar(VtValue const& value, uint32_t* width, std::vector<float>* out)
{
    if (value.IsHolding<T>())
    {
        *width = 1;
        out->push_back(float(value.UncheckedGet<T>()));
        return true;
    }
    if (value.IsHolding<VtArray<T>>())
    {
        *width = 1;
        for (const T& v : value.UncheckedGet<VtArray<T>>())
            out->push_back(float(v));
        return true;
    }
    return false;
}

bool ToFloats(VtValue const& value, uint32_t* width, std::vector<float>* out)
{
    out->clear();
    return AppendScalar<float>(value, width, out) || AppendScalar<double>(value, width, out) ||
           AppendScalar<int>(value, width, out) || AppendScalar<GfHalf>(value, width, out) ||
           AppendScalar<bool>(value, width, out) ||
           AppendVec<GfVec2f>(value, width, out) || AppendVec<GfVec2d>(value, width, out) ||
           AppendVec<GfVec2h>(value, width, out) || AppendVec<GfVec2i>(value, width, out) ||
           AppendVec<GfVec3f>(value, width, out) || AppendVec<GfVec3d>(value, width, out) ||
           AppendVec<GfVec3h>(value, width, out) || AppendVec<GfVec3i>(value, width, out) ||
           AppendVec<GfVec4f>(value, width, out) || AppendVec<GfVec4d>(value, width, out) ||
           AppendVec<GfVec4h>(value, width, out) || AppendVec<GfVec4i>(value, width, out);
}

// 128 bits over everything added, in order: equal hashes are taken for equal data.
struct DataHash
{
    uint64_t a = 0x9ae16a3b2f90404full, b = 0xc3a5c85c97cb3127ull;

    void Add(const void* data, size_t bytes)
    {
        const uint64_t size = bytes;
        for (uint64_t* h : {&a, &b})
        {
            *h = ArchHash64(reinterpret_cast<const char*>(&size), sizeof(size), *h);
            if (bytes > 0)
                *h = ArchHash64(static_cast<const char*>(data), bytes, *h);
        }
    }
    void Add(TfToken const& token) { Add(token.GetText(), token.size()); }
    void Add(VtIntArray const& array) { Add(array.cdata(), array.size() * sizeof(int)); }
    void Add(int value) { Add(&value, sizeof(value)); }

    template <class T>
    bool AddAs(VtValue const& value, int tag)
    {
        if (value.IsHolding<T>())
        {
            Add(tag);
            Add(&value.UncheckedGet<T>(), sizeof(T));
            return true;
        }
        if (value.IsHolding<VtArray<T>>())
        {
            const VtArray<T>& array = value.UncheckedGet<VtArray<T>>();
            Add(-tag);
            Add(array.cdata(), array.size() * sizeof(T));
            return true;
        }
        return false;
    }
    template <class... T>
    bool AddAny(VtValue const& value)
    {
        int tag = 0;
        return (AddAs<T>(value, ++tag) || ...);
    }
    // A primvar's value; false, and nothing added, for types ToFloats does not read.
    bool Add(VtValue const& value)
    {
        return AddAny<float, double, int, GfHalf, bool, GfVec2f, GfVec2d, GfVec2h, GfVec2i, GfVec3f, GfVec3d,
                      GfVec3h, GfVec3i, GfVec4f, GfVec4d, GfVec4h, GfVec4i>(value);
    }
};

// How often a mesh is to be refined: the display style's level (an application's complexity), for
// the schemes that round it. Bilinear refinement changes nothing a render shows.
int RefineLevel(HdContainerDataSourceHandle const& prim)
{
    const TfToken scheme =
        TypedValue<TfToken>(HdMeshSchema::GetFromParent(prim).GetSubdivisionScheme(), PxOsdOpenSubdivTokens->none);
    if (scheme != PxOsdOpenSubdivTokens->catmullClark && scheme != PxOsdOpenSubdivTokens->loop)
        return 0;
    return std::max(TypedValue<int>(HdLegacyDisplayStyleSchema::GetFromParent(prim).GetRefineLevel(), 0), 0);
}

// The creases, corners and rules of a subdivision surface, which HdMeshTopology does not read.
PxOsdSubdivTags SubdivisionTags(HdMeshSchema const& mesh)
{
    PxOsdSubdivTags tags;
    if (HdSubdivisionTagsSchema schema = HdMeshSchema(mesh).GetSubdivisionTags())
    {
        tags.SetVertexInterpolationRule(TypedValue<TfToken>(schema.GetInterpolateBoundary(), TfToken()));
        tags.SetFaceVaryingInterpolationRule(TypedValue<TfToken>(schema.GetFaceVaryingLinearInterpolation(), TfToken()));
        tags.SetTriangleSubdivision(TypedValue<TfToken>(schema.GetTriangleSubdivisionRule(), TfToken()));
        tags.SetCreaseIndices(TypedValue<VtIntArray>(schema.GetCreaseIndices(), VtIntArray()));
        tags.SetCreaseLengths(TypedValue<VtIntArray>(schema.GetCreaseLengths(), VtIntArray()));
        tags.SetCreaseWeights(TypedValue<VtFloatArray>(schema.GetCreaseSharpnesses(), VtFloatArray()));
        tags.SetCornerIndices(TypedValue<VtIntArray>(schema.GetCornerIndices(), VtIntArray()));
        tags.SetCornerWeights(TypedValue<VtFloatArray>(schema.GetCornerSharpnesses(), VtFloatArray()));
    }
    return tags;
}

// The authored indices of a face-varying primvar, which say where its seams are; empty without.
VtIntArray PrimvarIndices(HdContainerDataSourceHandle const& prim, TfToken const& name)
{
    HdPrimvarSchema primvar = HdPrimvarsSchema::GetFromParent(prim).GetPrimvar(name);
    return primvar ? TypedValue<VtIntArray>(primvar.GetIndices(), VtIntArray()) : VtIntArray();
}

// Indices for a value a face corner: corners of one point with equal values share theirs.
VtIntArray WeldCorners(VtIntArray const& points, std::vector<float>* values, uint32_t width)
{
    struct Entry
    {
        int index;  // of the value
        int next;   // another value of the same point, or -1
    };
    std::vector<Entry> entries;
    std::unordered_map<int, int> first;  // entry of a point
    std::vector<float> kept;
    VtIntArray indices(points.size());
    for (size_t c = 0; c < points.size(); ++c)
    {
        const float* value = values->data() + c * width;
        const auto [at, added] = first.emplace(points[c], -1);
        int found = at->second;
        while (found >= 0 && !std::equal(value, value + width, kept.data() + size_t(entries[size_t(found)].index) * width))
            found = entries[size_t(found)].next;
        if (found < 0)
        {
            found = int(entries.size());
            entries.push_back({int(kept.size() / width), at->second});
            at->second = found;
            kept.insert(kept.end(), value, value + width);
        }
        indices[c] = entries[size_t(found)].index;
    }
    *values = std::move(kept);
    return indices;
}

// Of everything a mesh is made from (HdUcrSceneObserver::_Mesh).
DataHash HashGeometry(HdContainerDataSourceHandle const& prim)
{
    DataHash hash;
    HdMeshSchema meshSchema = HdMeshSchema::GetFromParent(prim);
    if (!meshSchema)
        return hash;
    bool doubleSided = false;
    if (HdBoolDataSourceHandle source = meshSchema.GetDoubleSided())
        doubleSided = source->GetTypedValue(0.0f);
    const HdMeshTopology topology(meshSchema);
    hash.Add(int(doubleSided));
    hash.Add(topology.GetScheme());
    hash.Add(topology.GetOrientation());
    hash.Add(topology.GetFaceVertexCounts());
    hash.Add(topology.GetFaceVertexIndices());
    hash.Add(topology.GetHoleIndices());
    const int level = RefineLevel(prim);
    if (level > 0)
    {
        const PxOsdSubdivTags tags = SubdivisionTags(meshSchema);
        hash.Add(level);
        for (const TfToken& rule : {tags.GetVertexInterpolationRule(), tags.GetFaceVaryingInterpolationRule(),
                                    tags.GetTriangleSubdivision()})
            hash.Add(rule);
        for (const VtIntArray& array : {tags.GetCreaseIndices(), tags.GetCreaseLengths(), tags.GetCornerIndices()})
            hash.Add(array);
        for (const VtFloatArray& array : {tags.GetCreaseWeights(), tags.GetCornerWeights()})
            hash.Add(array.cdata(), array.size() * sizeof(float));
    }
    for (const TfToken& name : HdPrimvarsSchema::GetFromParent(prim).GetPrimvarNames())
    {
        TfToken interpolation;
        if (!hash.Add(PrimvarValue(prim, name, &interpolation)))
            continue;
        hash.Add(name);
        hash.Add(interpolation);
        if (level > 0)
            hash.Add(PrimvarIndices(prim, name));
    }
    return hash;
}

ucr::ParamValue ToParam(VtValue const& value)
{
    ucr::ParamValue param;
    uint32_t width = 0;
    if (value.IsHolding<SdfAssetPath>())
    {
        const SdfAssetPath& asset = value.UncheckedGet<SdfAssetPath>();
        param.kind = ucr::ParamValue::Kind::String;
        param.string = asset.GetResolvedPath().empty() ? asset.GetAssetPath() : asset.GetResolvedPath();
    }
    else if (value.IsHolding<TfToken>())
    {
        param.kind = ucr::ParamValue::Kind::String;
        param.string = value.UncheckedGet<TfToken>().GetString();
    }
    else if (value.IsHolding<std::string>())
    {
        param.kind = ucr::ParamValue::Kind::String;
        param.string = value.UncheckedGet<std::string>();
    }
    else if (!value.IsArrayValued() && ToFloats(value, &width, &param.floats))
        param.kind = ucr::ParamValue::Kind::Floats;
    return param;
}

// The network of a material, as the compiler takes it. Hydra's node types are MaterialX
// nodedef names, or the ids of UsdPreviewSurface's shaders.
bool ReadNetwork(HdMaterialNetworkInterface const& network, ucr::NetworkDesc* desc)
{
    const HdMaterialNetworkInterface::InputConnectionResult terminal =
        network.GetTerminalConnection(HdMaterialTerminalTokens->surface);
    if (!terminal.first)
        return false;
    desc->surfaceNode = terminal.second.upstreamNodeName.GetString();
    for (const TfToken& name : network.GetNodeNames())
    {
        ucr::NetworkNode& node = desc->nodes[name.GetString()];
        const TfToken type = network.GetNodeType(name);
        node.nodeDef = ucr::MaterialCompiler::nodeDefForShaderId(type.GetString());
        // UsdUVTexture names the colour space of its file in an input of its own; UsdImaging
        // usually moves it onto the file parameter already.
        std::string sourceColorSpace;
        if (type.GetString() == "UsdUVTexture")
        {
            const VtValue cs = network.GetNodeParameterValue(name, _tokens->sourceColorSpace);
            if (cs.IsHolding<TfToken>())
                sourceColorSpace = cs.UncheckedGet<TfToken>().GetString();
            else if (cs.IsHolding<std::string>())
                sourceColorSpace = cs.UncheckedGet<std::string>();
        }
        for (const TfToken& param : network.GetAuthoredNodeParameterNames(name))
        {
            const HdMaterialNetworkInterface::NodeParamData data =
                network.GetNodeParameterData(name, param);
            ucr::NetworkInput& input = node.inputs[param.GetString()];
            input.value = ToParam(data.value);
            input.value.colorSpace = data.colorSpace.GetString();
            if (param == _tokens->file && !sourceColorSpace.empty())
                input.value.colorSpace = sourceColorSpace;
            // USD's names for the two colour spaces UsdUVTexture knows.
            if (input.value.colorSpace == _tokens->sRGB)
                input.value.colorSpace = "srgb_texture";
            // UsdUVTexture's default is auto; a MaterialX file without a colour space is in
            // the working space and needs no conversion.
            if (param == _tokens->file && input.value.colorSpace.empty())
                input.value.colorSpace = type.GetString() == "UsdUVTexture" ? "auto" : "raw";
        }
        for (const TfToken& inputName : network.GetNodeInputConnectionNames(name))
        {
            const HdMaterialNetworkInterface::InputConnectionVector connections =
                network.GetNodeInputConnection(name, inputName);
            if (connections.empty())
                continue;
            ucr::NetworkInput& input = node.inputs[inputName.GetString()];
            input.upstreamNode = connections[0].upstreamNodeName.GetString();
            input.upstreamOutput = connections[0].upstreamOutputName.GetString();
        }
    }
    return desc->nodes.count(desc->surfaceNode) > 0;
}

// The standard libraries, loaded once, with the translation graphs Hydra's do not include.
const ucr::MaterialCompiler& Compiler()
{
    static const ucr::MaterialCompiler compiler([] {
        mx::DocumentPtr library = mx::createDocument();
        library->importLibrary(HdMtlxStdLibraries());
        if (library->getNodeDef("ND_standard_surface_to_open_pbr_surface"))
            return mx::ConstDocumentPtr(library);
        const mx::FileSearchPath& paths = HdMtlxSearchPaths();
        for (const char* file : {"bxdf/translation/standard_surface_to_open_pbr.mtlx",
                                 "libraries/bxdf/translation/standard_surface_to_open_pbr.mtlx"})
        {
            const mx::FilePath found = paths.find(file);
            if (found.exists())
            {
                try
                {
                    mx::DocumentPtr translation = mx::createDocument();
                    mx::readFromXmlFile(translation, found, paths);
                    library->importLibrary(translation);
                }
                catch (const std::exception& e)
                {
                    TF_WARN("usdcc Render: cannot read %s: %s", found.asString().c_str(), e.what());
                }
                break;
            }
        }
        return mx::ConstDocumentPtr(library);
    }());
    return compiler;
}

// Smooth vertex normals, weighted by triangle area.
std::vector<float> SmoothNormals(std::vector<float> const& positions,
                                 std::vector<uint32_t> const& triangles)
{
    std::vector<GfVec3f> sums(positions.size() / 3, GfVec3f(0.0f));
    auto point = [&](uint32_t i) {
        return GfVec3f(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    };
    for (size_t t = 0; t + 2 < triangles.size(); t += 3)
    {
        const uint32_t a = triangles[t], b = triangles[t + 1], c = triangles[t + 2];
        const GfVec3f n = GfCross(point(b) - point(a), point(c) - point(a));
        sums[a] += n;
        sums[b] += n;
        sums[c] += n;
    }
    std::vector<float> normals(positions.size());
    for (size_t i = 0; i < sums.size(); ++i)
    {
        GfVec3f n = sums[i];
        const float length = n.GetLength();
        n = length > 0.0f ? n / length : GfVec3f(0.0f, 0.0f, 1.0f);
        normals[i * 3] = n[0];
        normals[i * 3 + 1] = n[1];
        normals[i * 3 + 2] = n[2];
    }
    return normals;
}

// A subdivision surface refined to level, mesh holding the cage's points. Authored normals are the
// cage's and say nothing of the surface, so it has its own. False when it stays a cage.
bool BuildSubdivided(SdfPath const& path, HdContainerDataSourceHandle const& prim, HdMeshSchema const& schema,
                     HdMeshTopology const& topology, int level, ucr::MeshArrays* mesh)
{
    if (level < 1)
        return false;
    using Kind = HdUcrCagePrimvar::Kind;
    const size_t pointCount = mesh->positions.size() / 3;
    const size_t cornerCount = topology.GetFaceVertexIndices().size();
    std::vector<HdUcrCagePrimvar> cage;           // what the refinement interpolates
    std::vector<ucr::MeshArrays::Primvar> follow;  // and the same, for mesh
    std::vector<ucr::MeshArrays::Primvar> constants, uniforms;
    for (const TfToken& name : HdPrimvarsSchema::GetFromParent(prim).GetPrimvarNames())
    {
        if (name == HdTokens->points || name == HdTokens->normals)
            continue;
        TfToken interpolation;
        ucr::MeshArrays::Primvar pv;
        std::vector<float> values;
        if (!ToFloats(PrimvarValue(prim, name, &interpolation), &pv.width, &values) || pv.width == 0 || pv.width > 4 ||
            values.empty())
            continue;
        pv.name = ucr::primvarNameId(name.GetString());
        const size_t count = values.size() / pv.width;
        HdUcrCagePrimvar source;
        source.width = pv.width;
        if (interpolation == HdPrimvarSchemaTokens->constant || count == 1)
        {
            pv.interpolation = UCR_PRIMVAR_CONSTANT;
            values.resize(pv.width);
            pv.data = std::move(values);
            constants.push_back(std::move(pv));
            continue;
        }
        if (interpolation == HdPrimvarSchemaTokens->uniform)
        {
            pv.interpolation = UCR_PRIMVAR_UNIFORM;
            pv.data = std::move(values);
            uniforms.push_back(std::move(pv));
            continue;
        }
        if ((interpolation == HdPrimvarSchemaTokens->vertex || interpolation == HdPrimvarSchemaTokens->varying) &&
            count == pointCount)
        {
            source.kind = interpolation == HdPrimvarSchemaTokens->vertex ? Kind::Vertex : Kind::Varying;
            pv.interpolation = UCR_PRIMVAR_VERTEX;
        }
        else if (interpolation == HdPrimvarSchemaTokens->faceVarying && count == cornerCount)
        {
            source.kind = Kind::FaceVarying;
            pv.interpolation = UCR_PRIMVAR_CORNER;
            source.indices = PrimvarIndices(prim, name);
            if (source.indices.size() == cornerCount &&
                std::all_of(source.indices.cbegin(), source.indices.cend(),
                            [&](int i) { return i >= 0 && size_t(i) < cornerCount; }))
            {
                // The values the indices were flattened from, read back.
                const int last = *std::max_element(source.indices.cbegin(), source.indices.cend());
                source.values.resize((size_t(last) + 1) * pv.width);
                for (size_t c = 0; c < cornerCount; ++c)
                    std::copy_n(values.data() + c * pv.width, pv.width,
                                source.values.data() + size_t(source.indices[c]) * pv.width);
                values.clear();
            }
            else
                source.indices = WeldCorners(topology.GetFaceVertexIndices(), &values, pv.width);
        }
        else
            continue;
        if (source.values.empty())
            source.values = std::move(values);
        cage.push_back(std::move(source));
        follow.push_back(std::move(pv));
    }

    PxOsdMeshTopology surface(topology.GetScheme(), topology.GetOrientation(), topology.GetFaceVertexCounts(),
                              topology.GetFaceVertexIndices(), topology.GetHoleIndices(), SubdivisionTags(schema));
    if (!HdUcrSubdivide(path, surface, level, &cage, mesh))
        return false;

    mesh->primvars = std::move(constants);
    for (size_t i = 0; i < follow.size(); ++i)
    {
        follow[i].data = std::move(cage[i].values);
        mesh->primvars.push_back(std::move(follow[i]));
    }
    for (ucr::MeshArrays::Primvar& pv : uniforms)
    {
        const std::vector<float> faces = std::move(pv.data);
        pv.data.clear();
        pv.data.reserve(mesh->faceIds.size() * pv.width);
        for (const int32_t face : mesh->faceIds)
            for (uint32_t c = 0; c < pv.width; ++c)
            {
                const size_t at = size_t(face) * pv.width + c;
                pv.data.push_back(at < faces.size() ? faces[at] : 0.0f);
            }
        mesh->primvars.push_back(std::move(pv));
    }
    return true;
}

// A mesh prim as triangles. It reads nothing but the prim, so many are built at once.
std::shared_ptr<const ucr::MeshDesc> BuildMesh(SdfPath const& path, HdContainerDataSourceHandle const& prim)
{
    HdMeshSchema meshSchema = HdMeshSchema::GetFromParent(prim);
    const VtVec3fArray points = ToVec3fArray(PrimvarValue(prim, HdTokens->points));
    if (!meshSchema || points.empty())
        return nullptr;

    HdMeshTopology topology(meshSchema);
    HdMeshUtil util(&topology, path);
    VtVec3iArray triangles;
    VtIntArray primitiveParams;
    util.ComputeTriangleIndices(&triangles, &primitiveParams);

    ucr::MeshArrays arrays;
    ucr::MeshArrays* mesh = &arrays;
    if (HdBoolDataSourceHandle doubleSided = meshSchema.GetDoubleSided())
        mesh->doubleSided = doubleSided->GetTypedValue(0.0f);
    mesh->positions.resize(points.size() * 3);
    for (size_t i = 0; i < points.size(); ++i)
        for (int c = 0; c < 3; ++c)
            mesh->positions[i * 3 + c] = points[i][c];

    if (BuildSubdivided(path, prim, meshSchema, topology, RefineLevel(prim), mesh))
    {
        std::shared_ptr<const ucr::MeshDesc> refined = ucr::makeMesh(arrays);
        if (!refined)
            TF_WARN("usdcc Render: no memory for %s refined", path.GetText());
        return refined;
    }

    // Triangles that index past the points are dropped; kept[t] is the source triangle of
    // output triangle t, for the face-varying normals below.
    std::vector<size_t> kept;
    kept.reserve(triangles.size());
    mesh->triangles.reserve(triangles.size() * 3);
    mesh->faceIds.reserve(triangles.size());
    const int pointCount = int(points.size());
    for (size_t t = 0; t < triangles.size(); ++t)
    {
        const GfVec3i& tri = triangles[t];
        if (tri[0] < 0 || tri[1] < 0 || tri[2] < 0 || tri[0] >= pointCount ||
            tri[1] >= pointCount || tri[2] >= pointCount)
            continue;
        kept.push_back(t);
        mesh->triangles.push_back(uint32_t(tri[0]));
        mesh->triangles.push_back(uint32_t(tri[1]));
        mesh->triangles.push_back(uint32_t(tri[2]));
        const int param = t < primitiveParams.size() ? primitiveParams[t] : 0;
        mesh->faceIds.push_back(HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(param));
    }
    if (kept.size() != triangles.size())
        TF_WARN("usdcc Render: %s has %zu triangles with invalid point indices",
                path.GetText(), triangles.size() - kept.size());

    // Normals: authored per vertex, per face or per face corner; otherwise smooth for
    // subdivision surfaces and flat for polygonal meshes.
    TfToken interpolation;
    const VtVec3fArray normals = ToVec3fArray(PrimvarValue(prim, HdTokens->normals, &interpolation));
    if (!normals.empty() &&
        (interpolation == HdPrimvarSchemaTokens->vertex ||
         interpolation == HdPrimvarSchemaTokens->varying) &&
        normals.size() == points.size())
    {
        mesh->normals.resize(normals.size() * 3);
        for (size_t i = 0; i < normals.size(); ++i)
            for (int c = 0; c < 3; ++c)
                mesh->normals[i * 3 + c] = normals[i][c];
    }
    else if (!normals.empty() && interpolation == HdPrimvarSchemaTokens->faceVarying)
    {
        // "Unchanged" means every face is a triangle already: the input is the result.
        VtValue triangulated;
        const HdMeshComputationResult result = util.ComputeTriangulatedFaceVaryingPrimvar(
            normals.cdata(), int(normals.size()), HdTypeFloatVec3, &triangulated);
        if (result == HdMeshComputationResult::Unchanged)
            triangulated = VtValue(normals);
        if (result != HdMeshComputationResult::Error && triangulated.IsHolding<VtVec3fArray>())
        {
            const VtVec3fArray& corners = triangulated.UncheckedGet<VtVec3fArray>();
            if (corners.size() == triangles.size() * 3)
            {
                mesh->normalsPerCorner = true;
                mesh->normals.reserve(kept.size() * 9);
                for (size_t t : kept)
                    for (int k = 0; k < 3; ++k)
                        for (int c = 0; c < 3; ++c)
                            mesh->normals.push_back(corners[t * 3 + k][c]);
            }
        }
    }
    else if (!normals.empty() && interpolation == HdPrimvarSchemaTokens->uniform)
    {
        mesh->normalsPerCorner = true;
        mesh->normals.reserve(kept.size() * 9);
        for (size_t i = 0; i < kept.size(); ++i)
        {
            const int face = mesh->faceIds[i];
            const GfVec3f n = face >= 0 && size_t(face) < normals.size() ? normals[face]
                                                                        : GfVec3f(0.0f);
            for (int k = 0; k < 3; ++k)
                for (int c = 0; c < 3; ++c)
                    mesh->normals.push_back(n[c]);
        }
    }
    else
    {
        const TfToken scheme = topology.GetScheme();
        if (scheme != PxOsdOpenSubdivTokens->none && scheme != PxOsdOpenSubdivTokens->bilinear)
            mesh->normals = SmoothNormals(mesh->positions, mesh->triangles);
    }

    // Every other numeric primvar, for the materials' primvar readers.
    HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(prim);
    for (const TfToken& name : primvars.GetPrimvarNames())
    {
        if (name == HdTokens->points || name == HdTokens->normals)
            continue;
        TfToken interp;
        const VtValue value = PrimvarValue(prim, name, &interp);
        ucr::MeshArrays::Primvar pv;
        std::vector<float> values;
        if (!ToFloats(value, &pv.width, &values) || pv.width == 0 || pv.width > 4 || values.empty())
            continue;
        pv.name = ucr::primvarNameId(name.GetString());
        const size_t count = values.size() / pv.width;
        if (interp == HdPrimvarSchemaTokens->constant || count == 1)
        {
            pv.interpolation = UCR_PRIMVAR_CONSTANT;
            values.resize(pv.width);
            pv.data = std::move(values);
        }
        else if (interp == HdPrimvarSchemaTokens->uniform)
        {
            pv.interpolation = UCR_PRIMVAR_UNIFORM;
            pv.data.reserve(kept.size() * pv.width);
            for (size_t i = 0; i < kept.size(); ++i)
            {
                const int face = mesh->faceIds[i];
                for (uint32_t c = 0; c < pv.width; ++c)
                    pv.data.push_back(face >= 0 && size_t(face) < count ? values[face * pv.width + c] : 0.0f);
            }
        }
        else if ((interp == HdPrimvarSchemaTokens->vertex || interp == HdPrimvarSchemaTokens->varying) &&
                 count == points.size())
        {
            pv.interpolation = UCR_PRIMVAR_VERTEX;
            pv.data = std::move(values);
        }
        else if (interp == HdPrimvarSchemaTokens->faceVarying)
        {
            static const HdType types[] = {HdTypeFloat, HdTypeFloatVec2, HdTypeFloatVec3,
                                           HdTypeFloatVec4};
            VtValue triangulated;
            const HdMeshComputationResult result = util.ComputeTriangulatedFaceVaryingPrimvar(
                values.data(), int(count), types[pv.width - 1], &triangulated);
            if (result == HdMeshComputationResult::Error)
                continue;
            std::vector<float> corners;
            uint32_t width = pv.width;
            if (result == HdMeshComputationResult::Unchanged)
                corners = values;  // every face is a triangle already
            else if (!ToFloats(triangulated, &width, &corners))
                continue;
            if (width != pv.width || corners.size() != triangles.size() * 3 * width)
                continue;
            pv.interpolation = UCR_PRIMVAR_CORNER;
            pv.data.reserve(kept.size() * 3 * width);
            for (size_t t : kept)
                pv.data.insert(pv.data.end(), corners.begin() + t * 3 * width,
                               corners.begin() + (t + 1) * 3 * width);
        }
        else
            continue;
        mesh->primvars.push_back(std::move(pv));
    }

    std::shared_ptr<const ucr::MeshDesc> result = ucr::makeMesh(arrays);
    if (!result)
        TF_WARN("usdcc Render: no memory for %s", path.GetText());
    return result;
}

}  // namespace

namespace {

// Texture and primvar ids for the materials of the scene being built.
// How many constants a material's place in the scene holds: up to the next one's, or to end.
size_t ConstantCount(ucr::SceneDesc const& scene, UcrMaterialGpu const& material, size_t end)
{
    for (const UcrMaterialGpu& m : scene.materials)
        if (m.constOffset > material.constOffset)
            end = std::min(end, size_t(m.constOffset));
    return end - material.constOffset;
}

class SceneResources final : public ucr::MaterialResources
{
public:
    explicit SceneResources(ucr::SceneDesc* scene)
        : _scene(scene)
    {
    }
    uint32_t textureId(const std::string& path, const std::string& colorSpace) override
    {
        const std::string key = colorSpace + "|" + path;
        for (size_t i = 0; i < _scene->textures.size(); ++i)
            if (_scene->textures[i].colorSpace + "|" + _scene->textures[i].path == key)
                return uint32_t(i);
        _scene->textures.push_back({path, colorSpace});
        return uint32_t(_scene->textures.size() - 1);
    }
    uint32_t primvarId(const std::string& name) override { return ucr::primvarNameId(name); }

private:
    ucr::SceneDesc* _scene;
};

}  // namespace

HdUcrSceneObserver::HdUcrSceneObserver() = default;

HdUcrSceneObserver::~HdUcrSceneObserver()
{
    SetSceneIndex(nullptr);
}

void HdUcrSceneObserver::SetSceneIndex(HdSceneIndexBaseRefPtr const& sceneIndex)
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (_sceneIndex == sceneIndex)
        return;
    if (_sceneIndex)
        _sceneIndex->RemoveObserver(HdSceneIndexObserverPtr(this));
    _sceneIndex = sceneIndex;
    if (_sceneIndex)
        _sceneIndex->AddObserver(HdSceneIndexObserverPtr(this));
    _meshCache.clear();
    _dirty = true;
}

void HdUcrSceneObserver::_ClearPending()
{
    _dirty = false;
    _movedMeshes.clear();
    _movedInstancers.clear();
    _editedMaterials.clear();
    _lightsEdited = false;
}

void HdUcrSceneObserver::PrimsAdded(const HdSceneIndexBase&, const AddedPrimEntries& entries)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const AddedPrimEntry& entry : entries)
        _meshCache.erase(entry.primPath);
    _dirty = true;
}

void HdUcrSceneObserver::PrimsRemoved(const HdSceneIndexBase&, const RemovedPrimEntries& entries)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const RemovedPrimEntry& entry : entries)
        for (auto it = _meshCache.begin(); it != _meshCache.end();)
            it = it->first.HasPrefix(entry.primPath) ? _meshCache.erase(it) : std::next(it);
    _dirty = true;
}

void HdUcrSceneObserver::PrimsDirtied(const HdSceneIndexBase&, const DirtiedPrimEntries& entries)
{
    static const HdDataSourceLocatorSet geometryLocators = {
        HdMeshSchema::GetDefaultLocator(), HdPrimvarsSchema::GetDefaultLocator()};
    static const HdDataSourceLocatorSet refineLocators = {HdLegacyDisplayStyleSchema::GetRefineLevelLocator()};
    // Everything else a mesh prim is read for, but its place.
    static const HdDataSourceLocatorSet otherMeshLocators = {
        HdVisibilitySchema::GetDefaultLocator(), HdPurposeSchema::GetDefaultLocator(),
        HdMaterialBindingsSchema::GetDefaultLocator(), HdCategoriesSchema::GetDefaultLocator(),
        HdInstancedBySchema::GetDefaultLocator()};
    static const HdDataSourceLocatorSet instancerLocators = {
        HdInstancerTopologySchema::GetDefaultLocator(), HdVisibilitySchema::GetDefaultLocator(),
        HdInstancedBySchema::GetDefaultLocator()};
    static const HdDataSourceLocatorSet xformLocators = {HdXformSchema::GetDefaultLocator()};

    std::lock_guard<std::mutex> lock(_mutex);
    for (const DirtiedPrimEntry& entry : entries)
    {
        const bool geometry = entry.dirtyLocators.Intersects(geometryLocators);
        // Every prim's display style changes with the application's complexity.
        const bool refined = entry.dirtyLocators.Intersects(refineLocators);
        if (geometry || refined)
            _meshCache.erase(entry.primPath);
        if (_dirty)
            continue;
        // Prims the scene was not read from change nothing in it: cameras, render buffers,
        // selections, materials nothing is bound to.
        if (auto mesh = _meshPrims.find(entry.primPath); mesh != _meshPrims.end())
        {
            if (geometry || refined || entry.dirtyLocators.Intersects(otherMeshLocators))
                _dirty = true;
            else if (entry.dirtyLocators.Intersects(xformLocators))
            {
                if (mesh->second.instanced)
                    _dirty = true;
                else
                    _movedMeshes.insert(entry.primPath);
            }
        }
        else if (_materialPrims.count(entry.primPath))
            _editedMaterials.insert(entry.primPath);
        else if (_instancerPrims.count(entry.primPath))
        {
            // Its instances' places are primvars; which ones there are is its topology.
            if (entry.dirtyLocators.Intersects(instancerLocators))
                _dirty = true;
            else if (geometry || entry.dirtyLocators.Intersects(xformLocators))
                _movedInstancers.insert(entry.primPath);
        }
        else if (std::find(_lightPrims.begin(), _lightPrims.end(), entry.primPath) != _lightPrims.end())
            _lightsEdited = true;
    }
}

void HdUcrSceneObserver::PrimsRenamed(const HdSceneIndexBase&, const RenamedPrimEntries&)
{
    std::lock_guard<std::mutex> lock(_mutex);
    _meshCache.clear();
    _dirty = true;
}

VtDictionary HdUcrSceneObserver::GetActiveRenderSettings()
{
    std::lock_guard<std::mutex> lock(_mutex);
    VtDictionary settings;
    if (!_sceneIndex)
        return settings;
    HdPathDataSourceHandle active =
        HdSceneGlobalsSchema::GetFromSceneIndex(_sceneIndex).GetActiveRenderSettingsPrim();
    if (!active)
        return settings;
    const SdfPath path = active->GetTypedValue(0.0f);
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
    HdContainerDataSourceHandle container =
        HdRenderSettingsSchema::GetFromParent(prim.dataSource).GetNamespacedSettings().GetContainer();
    if (!container)
        return settings;
    for (const TfToken& name : container->GetNames())
        settings[name] = SampledValue(container->Get(name));
    return settings;
}

std::shared_ptr<const ucr::SceneDesc> HdUcrSceneObserver::GetScene(HdRenderIndex* renderIndex, bool named)
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (named != _named)
    {
        _named = named;
        _dirty = _dirty || named;  // names nobody asks for any more stay
    }
    const bool edited = !_movedMeshes.empty() || !_movedInstancers.empty() || !_editedMaterials.empty() || _lightsEdited;
    if (_dirty || !_scene || (edited && !_Patch()))
        _Rebuild(renderIndex);
    _ClearPending();
    return _scene;
}

bool HdUcrSceneObserver::_InstancerMoved(SdfPath const& path, int depth) const
{
    const auto found = _instancedBy.find(path);
    if (found == _instancedBy.end() || depth >= kMaxInstancingDepth)
        return false;
    for (const SdfPath& instancer : found->second)
        if (_movedInstancers.count(instancer) || _InstancerMoved(instancer, depth + 1))
            return true;
    return false;
}

bool HdUcrSceneObserver::_Patch()
{
    // Devices keep the scene they were given, so edits go to a copy.
    _building = std::make_shared<ucr::SceneDesc>(*_scene);
    const size_t textures = _building->textures.size();
    const size_t categories = _linkBits.size();
    const auto emissive = [](UcrMaterialGpu const& m) { return (m.flags & UCR_MATERIAL_EMISSIVE) != 0u; };
    bool emittersChanged = false;

    for (const SdfPath& path : _movedMeshes)
    {
        const MeshPrim& mesh = _meshPrims.at(path);
        const GfMatrix4d xform = PrimTransform(_sceneIndex->GetPrim(path).dataSource);
        for (uint32_t i = mesh.firstInstance; i < mesh.firstInstance + mesh.instanceCount; ++i)
        {
            ucr::InstanceDesc& inst = _building->instances[i];
            std::copy(xform.data(), xform.data() + 16, inst.objectToWorld);
            emittersChanged = emittersChanged || emissive(_building->materials[inst.material]);
        }
    }

    if (!_movedInstancers.empty())
    {
        _placements.clear();
        _instancers.clear();
        for (const auto& [path, mesh] : _meshPrims)
        {
            if (mesh.instanceCount == 0 || !_InstancerMoved(path, 0))
                continue;
            const std::vector<Placement>& placements = _Placements(path, 0);
            if (placements.size() != mesh.instanceCount)
                return false;
            for (uint32_t i = 0; i < mesh.instanceCount; ++i)
            {
                ucr::InstanceDesc& inst = _building->instances[mesh.firstInstance + i];
                const double* m = placements[i].first.data();
                std::copy(m, m + 16, inst.objectToWorld);
                inst.instanceId = placements[i].second;
                emittersChanged = emittersChanged || emissive(_building->materials[inst.material]);
            }
        }
        _placements.clear();
        _instancers.clear();
    }

    for (const SdfPath& path : _editedMaterials)
    {
        const auto found = _materialIndices.find(path.GetString());
        UcrMaterialGpu material = ucr::defaultMaterial();
        // One that had no network the compiler reads: its prims have materials of their own.
        if (found == _materialIndices.end() || !_CompileMaterial(path, &material))
            return false;
        UcrMaterialGpu& old = _building->materials[found->second];
        emittersChanged = emittersChanged || emissive(old) || emissive(material);
        // The new program goes where the old one was if it fits, else stays at the end.
        if (material.codeCount <= old.codeCount &&
            _building->materialConstants.size() - material.constOffset <= ConstantCount(*_building, old, material.constOffset))
        {
            auto& code = _building->materialCode;
            auto& constants = _building->materialConstants;
            std::copy(code.begin() + material.codeOffset, code.end(), code.begin() + old.codeOffset);
            std::copy(constants.begin() + material.constOffset, constants.end(), constants.begin() + old.constOffset);
            code.resize(material.codeOffset);
            constants.resize(material.constOffset);
            material.codeOffset = old.codeOffset;
            material.constOffset = old.constOffset;
        }
        old = material;
    }

    if (_lightsEdited)
    {
        _building->lights.clear();
        _building->lightData.clear();
        _building->lightGroups.clear();
        std::fill(_building->domeRadiance, _building->domeRadiance + 3, 0.0f);
        for (const SdfPath& path : _lightPrims)
            _ReadLight(path, _sceneIndex->GetPrim(path));
    }
    // New textures have to be read, new categories change the instances' masks, and programs
    // that outgrew their place pile up.
    if (_building->textures.size() != textures || _linkBits.size() != categories ||
        _building->materialCode.size() > 2 * _rebuiltCodeSize + 4096)
        return false;
    if (_lightsEdited)
        _FinishLights();
    else if (emittersChanged)
        _BuildLightTree(_building.get());

    _building->version = ++_version;
    if (_lightsEdited || !_editedMaterials.empty())
        _building->shadingVersion = ++_shadingVersion;
    _scene = std::move(_building);
    return true;
}

SdfPath HdUcrSceneObserver::_OriginPath(SdfPath const& path, HdContainerDataSourceHandle const& prim,
                                        SdfPath const& instance) const
{
    // As HdxPrimOriginInfo puts paths together: inside a prototype they are relative.
    const SdfPath origin =
        HdPrimOriginSchema::GetFromParent(prim).GetOriginPath(HdPrimOriginSchemaTokens->scenePath);
    if (origin.IsEmpty())
        return instance.IsEmpty() ? path : instance;
    if (origin.IsAbsolutePath() || instance.IsEmpty())
        return origin;
    return instance.AppendPath(origin);
}

const std::string& HdUcrSceneObserver::_AssetName(SdfPath const& path)
{
    const auto found = _assetNames.find(path);
    if (found != _assetNames.end())
        return found->second;
    // usdImaging's model schema (UsdImagingModelSchema), without linking usdImaging.
    static const HdDataSourceLocator nameLocator(TfToken("model"), TfToken("assetName"));
    std::string name;
    if (!path.IsEmpty() && !path.IsAbsoluteRootPath())
    {
        const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
        const VtValue value = SampledValue(HdContainerDataSource::Get(prim.dataSource, nameLocator));
        if (value.IsHolding<std::string>())
            name = value.UncheckedGet<std::string>();
        if (name.empty())
            name = _AssetName(path.GetParentPath());
    }
    return _assetNames.emplace(path, std::move(name)).first->second;
}

uint32_t HdUcrSceneObserver::_CryptoId(uint32_t layer, std::string const& name)
{
    if (name.empty())
        return 0u;
    const uint32_t id = ucr::cryptoHash(name);
    _building->cryptoNames[layer].emplace(id, name);
    return id;
}

uint32_t HdUcrSceneObserver::_LightGroup(HdContainerDataSourceHandle const& light)
{
    // Ours, or RenderMan's name for the same. A light gives parameters UsdLux does not know by
    // their attribute's name.
    static const TfToken names[] = {TfToken("inputs:ucr:lightGroup"), TfToken("inputs:ri:light:lightGroup")};
    std::string group;
    for (const TfToken& name : names)
    {
        const VtValue value = SampledValue(light->Get(name));
        if (value.IsHolding<std::string>())
            group = value.UncheckedGet<std::string>();
        else if (value.IsHolding<TfToken>())
            group = value.UncheckedGet<TfToken>().GetString();
        if (!group.empty())
            break;
    }
    if (group.empty())
        return 0u;
    std::vector<std::string>& groups = _building->lightGroups;
    const auto found = std::find(groups.begin(), groups.end(), group);
    if (found != groups.end())
        return uint32_t(found - groups.begin()) + 1u;
    if (groups.size() + 1 >= UCR_LPE_LIGHT_GROUPS)
    {
        TF_WARN("usdcc Render: more than %u light groups; lights of %s are in none",
                UCR_LPE_LIGHT_GROUPS - 1u, group.c_str());
        return 0u;
    }
    groups.push_back(group);
    return uint32_t(groups.size());
}

uint32_t HdUcrSceneObserver::_LinkMask(HdContainerDataSourceHandle const& light, TfToken const& name)
{
    // hydra/lightLinkingSceneIndexPlugin.h: the category a light's light or shadow link names.
    TfToken category;
    const VtValue value = SampledValue(light->Get(name));
    if (value.IsHolding<TfToken>())
        category = value.UncheckedGet<TfToken>();
    if (category.IsEmpty())
        return UCR_LINK_ALL;
    auto found = _linkBits.find(category);
    if (found == _linkBits.end())
    {
        if (_linkBits.size() >= 31)
        {
            _linkOverflow = true;
            return UCR_LINK_ALL;
        }
        found = _linkBits.emplace(category, 1u << uint32_t(_linkBits.size() + 1)).first;
    }
    return found->second;
}

bool HdUcrSceneObserver::_ReadLight(SdfPath const& path, HdSceneIndexPrim const& prim)
{
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    if (verbose && HdPrimTypeIsLight(prim.primType))
        TF_STATUS("usdcc Render: light %s (%s)%s", path.GetText(), prim.primType.GetText(),
                  PrimVisible(prim.dataSource) ? "" : ", invisible");
    if (prim.primType == HdPrimTypeTokens->domeLight)
    {
            if (!PrimVisible(prim.dataSource))
            return true;
        HdContainerDataSourceHandle light =
            HdContainerDataSource::Cast(prim.dataSource->Get(HdLightSchemaTokens->light));
        if (!light)
            return true;
        const GfVec3f emission = LightEmission(light);
        // The dome's frame: its rotation, without scale. Lat-long maps only, +Y up.
        const GfMatrix4d xf = PrimTransform(prim.dataSource);
        GfVec3d axisX = xf.TransformDir(GfVec3d(1.0, 0.0, 0.0));
        GfVec3d axisY = xf.TransformDir(GfVec3d(0.0, 1.0, 0.0));
        GfVec3d axisZ = xf.TransformDir(GfVec3d(0.0, 0.0, 1.0));
        if (axisX.Normalize() <= 0.0 || axisY.Normalize() <= 0.0 || axisZ.Normalize() <= 0.0)
            return true;
        UcrLightGpu gpu{};
        gpu.type = UCR_LIGHT_DOME;
        gpu.texture = UCR_LIGHT_NO_TEXTURE;
        for (int c = 0; c < 3; ++c)
        {
            gpu.axisU[c] = float(axisX[c]);
            gpu.axisV[c] = float(axisY[c]);
            gpu.normal[c] = float(axisZ[c]);
            gpu.radiance[c] = emission[c];
        }
        gpu.coneAngle = float(M_PI);
        gpu.power = Luminance(emission) * 4.0f * float(M_PI);
        const VtValue file = SampledValue(light->Get(HdLightTokens->textureFile));
        std::string path;
        if (file.IsHolding<SdfAssetPath>())
        {
            const SdfAssetPath& asset = file.UncheckedGet<SdfAssetPath>();
            path = asset.GetResolvedPath().empty() ? asset.GetAssetPath() : asset.GetResolvedPath();
        }
        if (!path.empty())
        {
            TfToken format;
            const VtValue formatValue = SampledValue(light->Get(HdLightTokens->textureFormat));
            if (formatValue.IsHolding<TfToken>())
                format = formatValue.UncheckedGet<TfToken>();
            if (!format.IsEmpty() && format != _tokens->automatic && format != _tokens->latlong)
                TF_WARN("usdcc Render: dome %s: texture format %s is not supported, read as latlong",
                        path.c_str(), format.GetText());
            gpu.texture = SceneResources(_building.get()).textureId(path, "auto");
        }
        else
            for (int c = 0; c < 3; ++c)
                _building->domeRadiance[c] += emission[c];
        gpu.lightLinkMask = _LinkMask(light, HdTokens->lightLink);
        gpu.shadowLinkMask = _LinkMask(light, HdTokens->shadowLink);
        gpu.group = _LightGroup(light);
        _building->lights.push_back(gpu);
        return true;
    }
    if (prim.primType == HdPrimTypeTokens->distantLight ||
        prim.primType == HdPrimTypeTokens->rectLight ||
        prim.primType == HdPrimTypeTokens->diskLight ||
        prim.primType == HdPrimTypeTokens->sphereLight ||
        prim.primType == HdPrimTypeTokens->cylinderLight)
    {
            if (!PrimVisible(prim.dataSource))
            return true;
        HdContainerDataSourceHandle light =
            HdContainerDataSource::Cast(prim.dataSource->Get(HdLightSchemaTokens->light));
        if (!light)
            return true;
        UcrLightGpu gpu{};
        if (MakeLight(prim.primType, light, PrimTransform(prim.dataSource), &gpu, &_building->lightData))
        {
            gpu.lightLinkMask = _LinkMask(light, HdTokens->lightLink);
            gpu.shadowLinkMask = _LinkMask(light, HdTokens->shadowLink);
            gpu.group = _LightGroup(light);
            _building->lights.push_back(gpu);
        }
        return true;
    }
    return false;
}

void HdUcrSceneObserver::_FinishLights()
{
    // Importance maps of the domes' textures; a dome whose texture cannot be read is its colour.
    for (UcrLightGpu& light : _building->lights)
    {
        if (light.type != UCR_LIGHT_DOME || light.texture == UCR_LIGHT_NO_TEXTURE)
            continue;
        const ucr::TextureDesc& texture = _building->textures[light.texture];
        if (!texture.image)
        {
            light.texture = UCR_LIGHT_NO_TEXTURE;
            continue;
        }
        const DomeMap& map = _DomeMap(texture.colorSpace + "|" + texture.path, texture.image);
        light.mapWidth = map.width;
        light.mapHeight = map.height;
        // Its importance against other lights: the irradiance of its mean radiance.
        light.power = float(M_PI) * map.meanLuminance *
                      Luminance(GfVec3f(light.radiance[0], light.radiance[1], light.radiance[2]));
        light.dataOffset = uint32_t(_building->lightData.size());
        _building->lightData.insert(_building->lightData.end(), map.data.begin(), map.data.end());
    }
    if (_lightPrims.empty())
    {
        // The default lighting: a constant dome, also sampled as a light.
        UcrLightGpu gpu{};
        gpu.type = UCR_LIGHT_DOME;
        gpu.texture = UCR_LIGHT_NO_TEXTURE;
        gpu.axisU[0] = gpu.axisV[1] = gpu.normal[2] = 1.0f;
        gpu.coneAngle = float(M_PI);
        for (int c = 0; c < 3; ++c)
            gpu.radiance[c] = kDefaultDomeRadiance;
        gpu.power = kDefaultDomeRadiance * 4.0f * float(M_PI);
        gpu.lightLinkMask = gpu.shadowLinkMask = UCR_LINK_ALL;
        _building->lights.push_back(gpu);
    }

    _BuildLightTree(_building.get());

    _building->domeIsDefault = _lightPrims.empty();
    if (_building->domeIsDefault)
        std::fill(_building->domeRadiance, _building->domeRadiance + 3, kDefaultDomeRadiance);
}

void HdUcrSceneObserver::_Rebuild(HdRenderIndex* renderIndex)
{
    _building = std::make_shared<ucr::SceneDesc>();
    _placements.clear();
    _instancers.clear();
    _assetNames.clear();
    _materialIndices.clear();
    _meshIndices.clear();
    _building->version = ++_version;
    _building->shadingVersion = ++_shadingVersion;
    _meshPrims.clear();
    _instancerPrims.clear();
    _instancedBy.clear();
    _materialPrims.clear();
    _lightPrims.clear();
    _linkBits.clear();
    _linkOverflow = false;

    if (!_sceneIndex)
    {
        _scene = std::move(_building);
        return;
    }

    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    // Light linking: instances get the bits of their categories once the lights are all read.
    std::vector<VtArray<TfToken>> instanceCategories;  // of each of _building->instances

    // The hashes of the meshes to read, in parallel: reading the arrays is most of the work, and
    // copies of a mesh already read need no more than that.
    std::vector<std::pair<SdfPath, HdSceneIndexPrim>> prims;
    std::vector<size_t> toHash;
    for (const SdfPath& path : HdSceneIndexPrimView(_sceneIndex))
    {
        HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
        if (!prim.dataSource)
            continue;
        if (prim.primType == HdPrimTypeTokens->mesh && !_meshCache.count(path) && PrimRenderable(prim.dataSource))
            toHash.push_back(prims.size());
        prims.emplace_back(path, std::move(prim));
    }
    std::vector<GeometryKey> keys(toHash.size());
    WorkParallelForN(toHash.size(), [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k)
        {
            const DataHash hash = HashGeometry(prims[toHash[k]].second.dataSource);
            keys[k] = {hash.a, hash.b};
        }
    });
    for (size_t k = 0; k < toHash.size(); ++k)
        _geometryKeys.emplace(prims[toHash[k]].first, keys[k]);

    // The meshes nobody has yet, each once, in parallel too; _Mesh() finds them.
    std::vector<size_t> toBuild;  // of toHash
    std::unordered_set<GeometryKey, GeometryKey::Hash> building;
    for (size_t k = 0; k < toHash.size(); ++k)
    {
        const auto shared = _sharedMeshes.find(keys[k]);
        if ((shared == _sharedMeshes.end() || shared->second.expired()) && building.insert(keys[k]).second)
            toBuild.push_back(k);
    }
    std::vector<std::shared_ptr<const ucr::MeshDesc>> built(toBuild.size());
    WorkParallelForN(toBuild.size(), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
        {
            const auto& [path, prim] = prims[toHash[toBuild[i]]];
            built[i] = BuildMesh(path, prim.dataSource);
        }
    }, 1);
    for (size_t i = 0; i < toBuild.size(); ++i)
        _sharedMeshes[keys[toBuild[i]]] = built[i];

    for (const auto& [path, prim] : prims)
    {
        if (_ReadLight(path, prim))
        {
            _lightPrims.push_back(path);
            continue;
        }
        if (prim.primType != HdPrimTypeTokens->mesh)
            continue;
        MeshPrim& meshPrim = _meshPrims[path];
        if (!PrimRenderable(prim.dataSource))
            continue;

        std::shared_ptr<const ucr::MeshDesc> mesh = _Mesh(path, prim.dataSource);
        if (!mesh || mesh->triangleCount() == 0)
            continue;

        const std::vector<Placement>& placements = _Placements(path, 0);
        if (placements.empty())
            continue;

        uint32_t meshIndex;
        auto found = _meshIndices.find(mesh.get());
        if (found != _meshIndices.end())
            meshIndex = found->second;
        else
        {
            meshIndex = uint32_t(_building->meshes.size());
            _building->meshes.push_back(mesh);
            _meshIndices.emplace(mesh.get(), meshIndex);
        }

        SdfPath materialPath;
        HdMaterialBindingsSchema bindings = HdMaterialBindingsSchema::GetFromParent(prim.dataSource);
        for (const TfToken& purpose : {HdMaterialBindingsSchemaTokens->allPurpose, TfToken("full"),
                                       TfToken("preview")})
        {
            if (HdPathDataSourceHandle bound = bindings.GetMaterialBinding(purpose).GetPath())
            {
                materialPath = bound->GetTypedValue(0.0f);
                if (!materialPath.IsEmpty())
                    break;
            }
        }
        const uint32_t material = _Material(materialPath, prim.dataSource);

        int32_t primId = -1;
        if (renderIndex)
            if (HdRprim const* rprim = renderIndex->GetRprim(path))
                primId = rprim->GetPrimId();
        VtArray<TfToken> categories;
        if (HdCategoriesSchema schema = HdCategoriesSchema::GetFromParent(prim.dataSource))
            categories = schema.GetIncludedCategoryNames();

        meshPrim.firstInstance = uint32_t(_building->instances.size());
        meshPrim.instanceCount = uint32_t(placements.size());
        meshPrim.instanced = placements.size() != 1 || placements[0].second != -1;
        // A material the compiler cannot read still names its prims.
        const uint32_t materialId =
            _named && !materialPath.IsEmpty()
                ? _CryptoId(1, _OriginPath(materialPath, _sceneIndex->GetPrim(materialPath).dataSource, SdfPath())
                                   .GetString())
                : 0u;
        const std::string asset = _named ? _AssetName(path) : std::string();
        for (const Placement& placement : placements)
        {
            ucr::InstanceDesc inst;
            if (_named)
            {
                const std::string object = _OriginPath(path, prim.dataSource, placement.origin).GetString();
                inst.cryptoIds[0] = _CryptoId(0, object);
                inst.cryptoIds[1] = materialId;
                inst.cryptoIds[2] = _CryptoId(2, asset.empty() ? placement.asset : asset);
            }
            inst.mesh = meshIndex;
            inst.material = material;
            inst.primId = primId;
            inst.instanceId = placement.second;
            const double* m = placement.first.data();
            std::copy(m, m + 16, inst.objectToWorld);
            _building->instances.push_back(inst);
            instanceCategories.push_back(categories);
        }
    }

    if (_linkOverflow)
        TF_WARN("usdcc Render: more than 31 light linking collections; the rest light everything");
    if (!_linkBits.empty())
        for (size_t i = 0; i < _building->instances.size(); ++i)
            for (const TfToken& category : instanceCategories[i])
            {
                const auto found = _linkBits.find(category);
                if (found != _linkBits.end())
                    _building->instances[i].linkMask |= found->second;
            }

    // Texture files the materials read, new ones read in parallel. A UDIM set (<UDIM> in its
    // path) is the tiles 1001-1100 that exist.
    struct FileToLoad
    {
        size_t texture;
        int tile;  // -1: the texture itself
        std::string path;
        std::shared_ptr<const ucr::TextureImage> image;
        std::string error;
    };
    std::vector<FileToLoad> files;
    for (size_t i = 0; i < _building->textures.size(); ++i)
    {
        const ucr::TextureDesc& texture = _building->textures[i];
        const size_t udim = texture.path.find("<UDIM>");
        if (udim == std::string::npos)
        {
            files.push_back({i, -1, texture.path, nullptr, {}});
            continue;
        }
        for (int tile = 0; tile < 100; ++tile)
        {
            std::string path = texture.path;
            path.replace(udim, 6, std::to_string(1001 + tile));
            if (TfIsFile(path))
                files.push_back({i, tile, path, nullptr, {}});
        }
    }
    std::vector<size_t> toLoad;
    for (size_t k = 0; k < files.size(); ++k)
    {
        auto cached = _textureCache.find(_building->textures[files[k].texture].colorSpace + "|" + files[k].path);
        if (cached != _textureCache.end())
            files[k].image = cached->second;
        else
            toLoad.push_back(k);
    }
    WorkParallelForN(toLoad.size(), [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k)
        {
            FileToLoad& file = files[toLoad[k]];
            file.image = HdUcrLoadTexture(file.path, _building->textures[file.texture].colorSpace, &file.error);
        }
    });
    for (size_t k : toLoad)
    {
        const FileToLoad& file = files[k];
        const std::string& colorSpace = _building->textures[file.texture].colorSpace;
        _textureCache[colorSpace + "|" + file.path] = file.image;
        if (!file.image)
            TF_WARN("usdcc Render: texture %s: %s", file.path.c_str(), file.error.c_str());
        else if (verbose)
            TF_STATUS("usdcc Render: texture %s (%s): %dx%d", file.path.c_str(), colorSpace.c_str(),
                      file.image->width, file.image->height);
    }
    for (const FileToLoad& file : files)
    {
        ucr::TextureDesc& texture = _building->textures[file.texture];
        if (file.tile < 0)
            texture.image = file.image;
        else if (file.image)
            texture.tiles.push_back({file.tile, file.image});
    }
    for (const ucr::TextureDesc& texture : _building->textures)
        if (texture.path.find("<UDIM>") != std::string::npos && texture.tiles.empty())
            TF_WARN("usdcc Render: texture %s: no UDIM tiles found", texture.path.c_str());

    _FinishLights();
    if (_building->materials.empty())
        _building->materials.push_back(ucr::defaultMaterial());
    _geometryKeys.clear();
    for (auto it = _sharedMeshes.begin(); it != _sharedMeshes.end();)
        it = it->second.expired() ? _sharedMeshes.erase(it) : std::next(it);

    if (verbose)
        TF_STATUS("usdcc Render: scene %llu: %zu meshes, %zu instances, %zu materials, "
                  "%zu lights, %zu emitters in the light tree, dome (%g, %g, %g)",
                  (unsigned long long)_building->version, _building->meshes.size(),
                  _building->instances.size(), _building->materials.size(),
                  _building->lights.size(), _building->emitters.size(), _building->domeRadiance[0],
                  _building->domeRadiance[1], _building->domeRadiance[2]);
    _placements.clear();
    _instancers.clear();
    _rebuiltCodeSize = _building->materialCode.size();
    _scene = std::move(_building);
}

// Orders the lights (distant lights and textured domes, then local lights, then constant domes)
// and builds the light tree over the local lights and the triangles of emissive meshes whose
// emission next event estimation can sample: a constant one, not under a coat or fuzz, on a
// surface that is not volumetric. The others are found by BSDF rays alone.
void HdUcrSceneObserver::_BuildLightTree(ucr::SceneDesc* scene)
{
    auto& lights = scene->lights;
    const auto infinite = [](UcrLightGpu const& l) {
        return l.type == UCR_LIGHT_DISTANT || (l.type == UCR_LIGHT_DOME && l.texture != UCR_LIGHT_NO_TEXTURE);
    };
    const auto local = std::stable_partition(lights.begin(), lights.end(), infinite);
    const auto constant = std::stable_partition(local, lights.end(),
                                                [](UcrLightGpu const& l) { return l.type != UCR_LIGHT_DOME; });
    scene->infiniteLightCount = uint32_t(local - lights.begin());
    scene->sampledLightCount = uint32_t(constant - lights.begin());

    std::vector<ucr::LightBounds> bounds;
    scene->emitters.clear();
    const auto vec = [](const float* v) { return GfVec3f(v[0], v[1], v[2]); };
    for (uint32_t i = scene->infiniteLightCount; i < scene->sampledLightCount; ++i)
    {
        UcrLightGpu& light = lights[i];
        ucr::LightBounds b{};
        const GfVec3f c = vec(light.position), u = vec(light.axisU) * light.halfU, v = vec(light.axisV) * light.halfV;
        GfVec3f lo = c, hi = c;
        const auto grow = [&](GfVec3f const& p) {
            for (int k = 0; k < 3; ++k)
            {
                lo[k] = std::min(lo[k], p[k]);
                hi[k] = std::max(hi[k], p[k]);
            }
        };
        if (light.type == UCR_LIGHT_RECT || light.type == UCR_LIGHT_DISK)
        {
            for (float su : {-1.0f, 1.0f})
                for (float sv : {-1.0f, 1.0f})
                    grow(c + u * su + v * sv);
        }
        else if (light.type == UCR_LIGHT_CYLINDER)
        {
            const GfVec3f r(light.halfV);
            for (float su : {-1.0f, 1.0f})
            {
                grow(c + u * su + r);
                grow(c + u * su - r);
            }
        }
        else  // a sphere or point
        {
            grow(c + GfVec3f(light.halfU));
            grow(c - GfVec3f(light.halfU));
        }
        for (int k = 0; k < 3; ++k)
        {
            b.bboxMin[k] = lo[k];
            b.bboxMax[k] = hi[k];
            b.axis[k] = light.normal[k];
        }
        const bool oneSided = light.type == UCR_LIGHT_RECT || light.type == UCR_LIGHT_DISK;
        const bool cone = (light.flags & UCR_LIGHT_SHAPED) != 0u && light.coneAngle < float(M_PI);
        // A shaping cone bounds the directions light leaves in, round the axis, wherever on
        // the light it leaves from.
        b.thetaO = oneSided || cone ? 0.0f : float(M_PI);
        b.thetaE = cone ? std::min(light.coneAngle, oneSided ? float(M_PI) / 2.0f : float(M_PI))
                        : float(M_PI) / 2.0f;
        b.energy = light.power;
        light.emitter = uint32_t(scene->emitters.size());
        UcrEmitterGpu e{};
        e.light = i;
        e.instance = e.primitive = UCR_NO_EMITTER;
        scene->emitters.push_back(e);
        bounds.push_back(b);
    }
    for (UcrLightGpu& light : lights)
        if (light.type == UCR_LIGHT_DISTANT || light.type == UCR_LIGHT_DOME)
            light.emitter = UCR_NO_EMITTER;

    // Emissive triangles: from the front only unless the mesh is double-sided. A closed one-sided
    // mesh shows only its front from outside, so no samples go to its back faces.
    for (size_t index = 0; index < scene->instances.size(); ++index)
    {
        ucr::InstanceDesc& inst = scene->instances[index];
        inst.emitterOffset = UCR_NO_EMITTER;
        if (inst.material >= scene->materials.size() || inst.mesh >= scene->meshes.size())
            continue;
        const UcrMaterialGpu& m = scene->materials[inst.material];
        const uint32_t features = m.flags >> UCR_MATERIAL_FEATURE_SHIFT;
        if ((m.flags & UCR_MATERIAL_EMISSIVE) == 0u || (m.flags & UCR_MATERIAL_VARYING_EMISSION) != 0u ||
            (features & (UCR_FEATURE_COAT_FUZZ | UCR_FEATURE_TRANSLUCENCY)) != 0u)
            continue;
        const GfVec3f radiance = vec(m.slots + UCR_SLOT_EMISSION_COLOR) * m.slots[UCR_SLOT_EMISSION_LUMINANCE];
        if (!(Luminance(radiance) > 0.0f))
            continue;
        const ucr::MeshDesc& mesh = *scene->meshes[inst.mesh];
        const double* x = inst.objectToWorld;
        const auto world = [&](uint32_t vertex) {
            const float* p = mesh.positions.data() + size_t(vertex) * 3;
            return GfVec3f(float(p[0] * x[0] + p[1] * x[4] + p[2] * x[8] + x[12]),
                           float(p[0] * x[1] + p[1] * x[5] + p[2] * x[9] + x[13]),
                           float(p[0] * x[2] + p[1] * x[6] + p[2] * x[10] + x[14]));
        };
        inst.emitterOffset = uint32_t(scene->emitters.size());
        for (size_t t = 0; t < mesh.triangleCount(); ++t)
        {
            const GfVec3f p0 = world(mesh.triangles[t * 3]), p1 = world(mesh.triangles[t * 3 + 1]),
                          p2 = world(mesh.triangles[t * 3 + 2]);
            GfVec3f n = GfCross(p1 - p0, p2 - p0);
            const float area = 0.5f * n.Normalize();
            ucr::LightBounds b{};
            for (int k = 0; k < 3; ++k)
            {
                b.bboxMin[k] = std::min({p0[k], p1[k], p2[k]});
                b.bboxMax[k] = std::max({p0[k], p1[k], p2[k]});
                b.axis[k] = area > 0.0f ? n[k] : (k == 2 ? 1.0f : 0.0f);
            }
            b.thetaO = mesh.doubleSided ? float(M_PI) : 0.0f;
            b.thetaE = float(M_PI) / 2.0f;
            b.energy = (mesh.doubleSided ? 2.0f : 1.0f) * float(M_PI) * Luminance(radiance) * area;
            UcrEmitterGpu e{};
            e.light = UCR_NO_EMITTER;
            e.instance = uint32_t(index);
            e.primitive = uint32_t(t);
            for (int k = 0; k < 3; ++k)
                e.radiance[k] = radiance[k];
            scene->emitters.push_back(e);
            bounds.push_back(b);
        }
    }

    const ucr::LightTree tree = ucr::buildLightTree(bounds);
    scene->lightTree = tree.nodes;
    for (size_t i = 0; i < scene->emitters.size(); ++i)
        scene->emitters[i].trail = tree.trails[i];
}

const HdUcrSceneObserver::DomeMap& HdUcrSceneObserver::_DomeMap(
    std::string const& key, std::shared_ptr<const ucr::TextureImage> const& image)
{
    DomeMap& map = _domeMaps[key];
    if (map.image == image && !map.data.empty())
        return map;
    map = DomeMap();
    map.image = image;
    const auto pixels = image->pixels();
    if (!pixels || image->width <= 0 || image->height <= 0)
        return map;

    // At most 1024 x 512 texels, each the mean luminance of the texels it covers, weighted by
    // the solid angle of its row.
    const int W = image->width, H = image->height;
    const int w = std::min(W, 1024), h = std::min(H, 512);
    std::vector<double> weight(size_t(w) * h, 0.0);
    WorkParallelForN(size_t(h), [&](size_t begin, size_t end) {
        for (size_t y = begin; y < end; ++y)
        {
            const int y0 = int(y * H / h), y1 = std::max(int((y + 1) * H / h), y0 + 1);
            const double lat = ((double(y) + 0.5) / h - 0.5) * M_PI;
            for (int x = 0; x < w; ++x)
            {
                const int x0 = x * W / w, x1 = std::max((x + 1) * W / w, x0 + 1);
                double sum = 0.0;
                for (int sy = y0; sy < y1; ++sy)
                    for (int sx = x0; sx < x1; ++sx)
                        sum += std::max(0.0f, Luminance(TexelRgb(*image, pixels->data(), size_t(sy) * W + sx)));
                weight[y * w + x] = sum / double((y1 - y0) * (x1 - x0)) * std::cos(lat);
            }
        }
    });
    const std::vector<uint32_t> order = HilbertOrder(w, h);
    const size_t count = size_t(w) * h;
    double total = 0.0;
    for (double v : weight)
        total += v;
    if (!(total > 0.0))
        return map;
    map.width = uint32_t(w);
    map.height = uint32_t(h);
    map.data.resize(3 * count + 1);
    double running = 0.0;
    map.data[0] = 0.0f;
    for (size_t i = 0; i < count; ++i)
    {
        running += weight[order[i]];
        map.data[i + 1] = float(running / total);
        map.data[2 * count + 1 + i] = float(order[i]);
    }
    map.data[count] = 1.0f;
    for (size_t i = 0; i < count; ++i)
        map.data[count + 1 + i] = float(weight[i] / total);
    double rowWeights = 0.0;
    for (int y = 0; y < h; ++y)
        rowWeights += std::cos(((double(y) + 0.5) / h - 0.5) * M_PI) * w;
    map.meanLuminance = float(total / rowWeights);
    return map;
}

const std::vector<HdUcrSceneObserver::Placement>&
HdUcrSceneObserver::_Placements(SdfPath const& path, int depth)
{
    auto found = _placements.find(path);
    if (found != _placements.end())
        return found->second;

    std::vector<Placement> result;
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
    const GfMatrix4d xform = PrimTransform(prim.dataSource);

    HdInstancedBySchema instancedBy = HdInstancedBySchema::GetFromParent(prim.dataSource);
    const VtArray<SdfPath> instancers = TypedValue<VtArray<SdfPath>>(instancedBy.GetPaths(), {});
    const VtArray<SdfPath> roots =
        TypedValue<VtArray<SdfPath>>(instancedBy.GetPrototypeRoots(), {});

    if (!instancers.empty())
        _instancedBy[path].assign(instancers.begin(), instancers.end());
    if (instancers.empty())
        result.push_back({xform, -1, {}, {}});
    else if (depth < kMaxInstancingDepth)
    {
        for (size_t k = 0; k < instancers.size(); ++k)
        {
            const InstancerData& instancer = _Instancer(instancers[k], depth + 1);
            if (!instancer.visible)
                continue;
            // The prototype this prim belongs to: the matching root, else the one it is under.
            size_t proto = instancer.prototypes.size();
            for (size_t p = 0; p < instancer.prototypes.size(); ++p)
            {
                const bool match = k < roots.size() ? instancer.prototypes[p] == roots[k]
                                                    : path.HasPrefix(instancer.prototypes[p]);
                if (match)
                {
                    proto = p;
                    break;
                }
            }
            if (proto >= instancer.instanceIndices.size())
                continue;
            for (int index : instancer.instanceIndices[proto])
            {
                if (index < 0 || size_t(index) >= instancer.instanceTransforms.size())
                    continue;
                if (!instancer.mask.empty() && size_t(index) < instancer.mask.size() &&
                    !instancer.mask[index])
                    continue;
                const GfMatrix4d local = xform * instancer.instanceTransforms[index];
                SdfPath location;
                HdContainerDataSourceHandle instance;
                if (_named && size_t(index) < instancer.locations.size())
                {
                    location = instancer.locations[index];
                    instance = _sceneIndex->GetPrim(location).dataSource;
                }
                for (const Placement& outer : instancer.placements)
                {
                    Placement placement{local * outer.first, index, outer.origin, outer.asset};
                    if (instance)
                    {
                        placement.origin = _OriginPath(location, instance, outer.origin);
                        if (const std::string& asset = _AssetName(location); !asset.empty())
                            placement.asset = asset;
                    }
                    result.push_back(std::move(placement));
                }
            }
        }
    }
    return _placements.emplace(path, std::move(result)).first->second;
}

const HdUcrSceneObserver::InstancerData& HdUcrSceneObserver::_Instancer(SdfPath const& path,
                                                                        int depth)
{
    auto found = _instancers.find(path);
    if (found != _instancers.end())
        return found->second;

    InstancerData data;
    _instancerPrims.insert(path);
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
    if (prim.dataSource)
    {
        data.visible = PrimVisible(prim.dataSource);
        data.placements = _Placements(path, depth);

        HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(prim.dataSource);
        const VtArray<SdfPath> prototypes =
            TypedValue<VtArray<SdfPath>>(topology.GetPrototypes(), {});
        data.prototypes.assign(prototypes.begin(), prototypes.end());
        HdIntArrayVectorSchema indices = topology.GetInstanceIndices();
        size_t instanceCount = 0;
        for (size_t p = 0; p < indices.GetNumElements(); ++p)
        {
            const VtIntArray idx = TypedValue<VtIntArray>(indices.GetElement(p), {});
            data.instanceIndices.emplace_back(idx.begin(), idx.end());
            for (int i : idx)
                instanceCount = std::max(instanceCount, size_t(std::max(i, 0)) + 1);
        }
        const VtBoolArray mask = TypedValue<VtBoolArray>(topology.GetMask(), {});
        data.mask.assign(mask.begin(), mask.end());
        const VtArray<SdfPath> locations = TypedValue<VtArray<SdfPath>>(topology.GetInstanceLocations(), {});
        data.locations.assign(locations.begin(), locations.end());

        // Instance transforms, in Hydra's order: transform * scale * rotate * translate.
        const VtValue transformsValue =
            PrimvarValue(prim.dataSource, HdInstancerTokens->instanceTransforms);
        const VtMatrix4dArray transforms = transformsValue.IsHolding<VtMatrix4dArray>()
                                               ? transformsValue.UncheckedGet<VtMatrix4dArray>()
                                               : VtMatrix4dArray();
        const VtVec3fArray scales =
            ToVec3fArray(PrimvarValue(prim.dataSource, HdInstancerTokens->instanceScales));
        const std::vector<GfQuatd> rotations =
            ToQuatArray(PrimvarValue(prim.dataSource, HdInstancerTokens->instanceRotations));
        const VtVec3fArray translations =
            ToVec3fArray(PrimvarValue(prim.dataSource, HdInstancerTokens->instanceTranslations));

        data.instanceTransforms.resize(instanceCount, GfMatrix4d(1.0));
        for (size_t i = 0; i < instanceCount; ++i)
        {
            GfMatrix4d m(1.0);
            if (i < transforms.size())
                m = transforms[i];
            if (i < scales.size())
                m = m * GfMatrix4d(1.0).SetScale(GfVec3d(scales[i]));
            if (i < rotations.size())
                m = m * GfMatrix4d(1.0).SetRotate(rotations[i]);
            if (i < translations.size())
                m = m * GfMatrix4d(1.0).SetTranslate(GfVec3d(translations[i]));
            data.instanceTransforms[i] = m;
        }
    }
    return _instancers.emplace(path, std::move(data)).first->second;
}

std::shared_ptr<const ucr::MeshDesc> HdUcrSceneObserver::_Mesh(
    SdfPath const& path, HdContainerDataSourceHandle const& prim)
{
    auto cached = _meshCache.find(path);
    if (cached != _meshCache.end())
        return cached->second;

    GeometryKey key;
    if (const auto found = _geometryKeys.find(path); found != _geometryKeys.end())
        key = found->second;
    else
    {
        const DataHash hash = HashGeometry(prim);
        key = {hash.a, hash.b};
    }
    std::weak_ptr<const ucr::MeshDesc>& shared = _sharedMeshes[key];
    if (std::shared_ptr<const ucr::MeshDesc> same = shared.lock())
    {
        _meshCache[path] = same;
        return same;
    }

    std::shared_ptr<const ucr::MeshDesc> mesh = BuildMesh(path, prim);
    shared = mesh;
    _meshCache[path] = mesh;
    return mesh;
}

bool HdUcrSceneObserver::_CompileMaterial(SdfPath const& materialPath, UcrMaterialGpu* material)
{
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(materialPath);
    if (!prim.dataSource)
        return false;
    HdMaterialSchema schema = HdMaterialSchema::GetFromParent(prim.dataSource);
    HdMaterialNetworkSchema network = schema.GetMaterialNetwork(TfTokenVector{_tokens->mtlx});
    HdContainerDataSourceHandle container = network.GetContainer();
    if (!container)
        return false;
    ucr::NetworkDesc desc;
    HdDataSourceMaterialNetworkInterface interface(materialPath, container, prim.dataSource);
    if (!ReadNetwork(interface, &desc))
        return false;

    SceneResources resources(_building.get());
    ucr::CompiledMaterial compiled;
    const bool ok = Compiler().compile(desc, resources, &compiled);
    for (const std::string& warning : compiled.warnings)
        TF_WARN("usdcc Render: %s: %s", materialPath.GetText(), warning.c_str());
    if (!ok)
        return false;
    std::copy(compiled.slots, compiled.slots + UCR_SLOT_STORAGE, material->slots);
    material->flags = compiled.flags;
    material->codeOffset = uint32_t(_building->materialCode.size());
    material->codeCount = uint32_t(compiled.code.size());
    material->constOffset = uint32_t(_building->materialConstants.size());
    _building->materialCode.insert(_building->materialCode.end(), compiled.code.begin(), compiled.code.end());
    _building->materialConstants.insert(_building->materialConstants.end(), compiled.constants.begin(),
                                        compiled.constants.end());
    if (verbose)
        TF_STATUS("usdcc Render: material %s: %zu instructions, %zu constants", materialPath.GetText(),
                  compiled.code.size(), compiled.constants.size());
    static const bool dump = TfGetenvBool("UCR_DUMP_MATERIALS", false);
    if (dump)
        std::printf("%s:\n%s", materialPath.GetText(), ucr::disassemble(compiled).c_str());
    return true;
}

uint32_t HdUcrSceneObserver::_Material(SdfPath const& materialPath,
                                       HdContainerDataSourceHandle const& prim)
{
    UcrMaterialGpu material = ucr::defaultMaterial();
    std::string key;

    bool fromNetwork = false;
    if (!materialPath.IsEmpty())
    {
        key = materialPath.GetString();
        auto found = _materialIndices.find(key);
        if (found != _materialIndices.end())
            return found->second;
        _materialPrims.insert(materialPath);
        fromNetwork = _CompileMaterial(materialPath, &material);
        if (!fromNetwork)
            key.clear();
    }

    if (!fromNetwork)
    {
        // No material the compiler can read: the prim's display colour on the default surface.
        GfVec3f color(0.18f);
        ToColor(PrimvarValue(prim, _tokens->displayColor), &color);
        for (int c = 0; c < 3; ++c)
            material.slots[UCR_SLOT_BASE_COLOR + c] = color[c];
        char buffer[96];
        std::snprintf(buffer, sizeof(buffer), "displayColor %.9g %.9g %.9g", color[0], color[1],
                      color[2]);
        key = buffer;
        auto found = _materialIndices.find(key);
        if (found != _materialIndices.end())
            return found->second;
    }

    const uint32_t index = uint32_t(_building->materials.size());
    _building->materials.push_back(material);
    _materialIndices.emplace(key, index);
    return index;
}

PXR_NAMESPACE_CLOSE_SCOPE
