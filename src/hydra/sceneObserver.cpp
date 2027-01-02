#include "hydra/sceneObserver.h"

#include "core/aov.h"

#include "hydra/curves.h"
#include "hydra/renderPassSceneIndexPlugin.h"
#include "hydra/textureLoader.h"
#include "hydra/volume.h"
#include "core/ies.h"
#include "core/light_tree.h"
#include "material/compiler.h"

#include <limits>
#include <unordered_map>

#include <pxr/base/arch/hash.h>
#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/gf/range3d.h>
#include <pxr/base/gf/range3f.h>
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
#include <pxr/imaging/hd/basisCurvesSchema.h>
#include <pxr/imaging/hd/basisCurvesTopologySchema.h>
#include <pxr/imaging/hd/categoriesSchema.h>
#include <pxr/imaging/hd/dataSourceMaterialNetworkInterface.h>
#include <pxr/imaging/hd/geomSubsetSchema.h>
#include <pxr/imaging/hd/instanceCategoriesSchema.h>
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
#include <pxr/imaging/hd/retainedDataSource.h>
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
#include <pxr/imaging/hd/volumeFieldBindingSchema.h>
#include <pxr/imaging/hd/volumeFieldSchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/imaging/hdMtlx/hdMtlx.h>
#include <pxr/usd/sdf/assetPath.h>

#include <MaterialXFormat/XmlIo.h>
#include <pxr/imaging/pxOsd/subdivTags.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <map>

PXR_NAMESPACE_OPEN_SCOPE

namespace mx = MaterialX;

namespace {

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         (displayColor)
                         (displayOpacity)
                         (isLight)
                         (materialSyncMode)
                         (independent)
                         (noMaterialResponse)
                         (mtlx)
                         (guide)
                         (proxy)
                         (file)
                         (sourceColorSpace)
                         (sRGB)
                         (raw)
                         (automatic)
                         (latlong)
                         (mirroredBall)
                         (angular)
                         (cubeMapVerticalCross));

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

GfMatrix4d PrimTransform(HdContainerDataSourceHandle const& prim, float time = 0.0f)
{
    HdXformSchema xform = HdXformSchema::GetFromParent(prim);
    if (HdMatrixDataSourceHandle matrix = xform.GetMatrix())
        return matrix->GetTypedValue(time);
    return GfMatrix4d(1.0);
}

// Adds the times at which a value that changes while the shutter is open has samples. blurScale: that of
// the prim the value is of (BlurScale). Its samples are looked for in a time that many times as long, and
// the times added are the shutter's.
void AddSampleTimes(HdSampledDataSourceHandle const& source, HdUcrShutter const& shutter, std::vector<float>* times,
                    float blurScale = 1.0f)
{
    std::vector<HdSampledDataSource::Time> samples;
    if (source && blurScale > 0.0f &&
        source->GetContributingSampleTimesForInterval(shutter.open * blurScale, shutter.close * blurScale, &samples) &&
        samples.size() > 1)
        for (HdSampledDataSource::Time sample : samples)
            times->push_back(sample / blurScale);
}

// How many even keys show what changes at times: every sample within the shutter is on one, or as
// good as. 1 when nothing changes.
constexpr int kMostShapeKeys = 9;
int KeyCount(std::vector<float> const& times, HdUcrShutter const& shutter)
{
    constexpr int kMostKeys = kMostShapeKeys;
    if (times.empty())
        return 1;
    for (int intervals = 1; intervals + 1 < kMostKeys; ++intervals)
        if (std::all_of(times.begin(), times.end(), [&](float time) {
                const float at = (time - shutter.open) / (shutter.close - shutter.open) * float(intervals);
                return at <= 0.0f || at >= float(intervals) || std::abs(at - std::round(at)) < 0.02f * float(intervals);
            }))
            return intervals + 1;
    return kMostKeys;
}

// Whether a step from one transform to the next turns so far that the straight way between them,
// which is what the ray tracer takes, would be seen: 5 degrees leave a thousandth of the radius.
bool TurnsFar(GfMatrix4d const& a, GfMatrix4d const& b)
{
    constexpr double kCosine = 0.9962;
    for (int axis = 0; axis < 3; ++axis)
    {
        const GfVec3d u = a.GetRow3(axis), v = b.GetRow3(axis);
        if (GfDot(u, v) < kCosine * u.GetLength() * v.GetLength())
            return true;
    }
    return false;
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

// The categories of light linking: a collection each, of those of the scene's lights, that has the prim in it.
VtArray<TfToken> CategoryNames(HdCategoriesSchema schema)
{
    return schema ? schema.GetIncludedCategoryNames() : VtArray<TfToken>();
}

VtValue PrimvarValue(HdContainerDataSourceHandle const& prim, TfToken const& name,
                     TfToken* interpolation = nullptr, float time = 0.0f)
{
    HdPrimvarSchema primvar = HdPrimvarsSchema::GetFromParent(prim).GetPrimvar(name);
    if (!primvar)
        return VtValue();
    if (interpolation)
        *interpolation = TypedValue<TfToken>(primvar.GetInterpolation(), TfToken());
    if (HdSampledDataSourceHandle value = primvar.GetFlattenedPrimvarValue())
        return value->GetValue(time);
    return VtValue();
}

// Whether a primvar is one of colours, and the colour space they are in: the primvar's own, its
// prim's or that of the nearest prim above that says one (UsdColorSpaceAPI), and linear Rec.709
// where none does.
bool PrimvarColorSpace(HdContainerDataSourceHandle const& prim, TfToken const& name, std::string* space)
{
    HdPrimvarSchema primvar = HdPrimvarsSchema::GetFromParent(prim).GetPrimvar(name);
    if (!primvar || TypedValue<TfToken>(primvar.GetRole(), TfToken()) != HdPrimvarRoleTokens->color)
        return false;
    *space = TypedValue<TfToken>(primvar.GetColorSpace(), TfToken()).GetString();
    if (space->empty())
        *space = "lin_rec709_scene";
    return true;
}

// A prim's display colours in the rendering colour space.
void DisplayColorsToWorking(HdContainerDataSourceHandle const& prim, std::string const& working, GfVec3f* colors,
                            size_t count)
{
    std::string space;
    if (count > 0 && PrimvarColorSpace(prim, _tokens->displayColor, &space))
        HdUcrConvertColors(colors->data(), count, 3, space, working);
}

// A geometry's primvars of colours, in the rendering colour space. Done to what the geometry was made with:
// where a mesh was refined, the colours between its points are of values not converted yet, which is the
// same for a linear colour space and close for an encoded one.
void PrimvarsToWorking(HdContainerDataSourceHandle const& prim, std::string const& working, ucr::MeshArrays* mesh)
{
    for (const TfToken& name : HdPrimvarsSchema::GetFromParent(prim).GetPrimvarNames())
    {
        std::string space;
        if (!PrimvarColorSpace(prim, name, &space))
            continue;
        const uint32_t id = ucr::primvarNameId(name.GetString());
        for (ucr::MeshArrays::Primvar& primvar : mesh->primvars)
            if (primvar.name == id && primvar.width >= 3)
                HdUcrConvertColors(primvar.data.data(), primvar.data.size() / primvar.width, primvar.width, space,
                                   working);
    }
}

// MotionAPI's blur scale of a prim, its own or that of the nearest prim above it that has one, which
// UsdImaging gives as a constant primvar; 1 where there is none. The prim moves as if the shutter were
// open that many times as long round the frame: its value at a time of the shutter is the one it has at
// blurScale times that time. 0 keeps it still.
float BlurScale(HdContainerDataSourceHandle const& prim)
{
    const VtValue value = PrimvarValue(prim, HdTokens->blurScale);
    const float scale = value.IsHolding<float>()    ? value.UncheckedGet<float>()
                        : value.IsHolding<double>() ? float(value.UncheckedGet<double>())
                                                    : 1.0f;
    return std::isfinite(scale) ? std::max(scale, 0.0f) : 1.0f;
}

// The blur scales of a native instancer's instances, where they have their own: UsdImaging gives what
// is said on an instance, or above it, as a value for each instance. Empty where there are none.
std::vector<float> InstanceBlurScales(HdContainerDataSourceHandle const& prim)
{
    const VtValue value = PrimvarValue(prim, HdTokens->blurScale);
    if (!value.IsHolding<VtFloatArray>())
        return {};
    const VtFloatArray& scales = value.UncheckedGet<VtFloatArray>();
    std::vector<float> result(scales.begin(), scales.end());
    for (float& scale : result)
        scale = std::isfinite(scale) ? std::max(scale, 0.0f) : 1.0f;
    return result;
}

// The shutter for what is read of a prim alone, its shape: as long as the prim's blur scale makes it. Even
// keys within it are at even keys of the shutter itself.
HdUcrShutter PrimShutter(HdContainerDataSourceHandle const& prim, HdUcrShutter const& shutter)
{
    const float scale = shutter.Moves() ? BlurScale(prim) : 1.0f;
    if (scale == 1.0f)
        return shutter;
    return scale > 0.0f ? HdUcrShutter{shutter.open * scale, shutter.close * scale} : HdUcrShutter();
}

// The primvars that give geometry its shape, which moves with the shutter open. The others are
// those of the frame.
const TfTokenVector& ShapePrimvars()
{
    static const TfTokenVector names = {HdTokens->points, HdTokens->normals, HdTokens->widths};
    return names;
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

// Whether the points halfway from one key to the next are so far from the straight way between them,
// which is what the ray tracer takes, that it would be seen: a thousandth of the size of it all, as for
// a transform that turns (TurnsFar).
bool BendsFar(VtVec3fArray const& a, VtVec3fArray const& middle, VtVec3fArray const& b)
{
    GfRange3f bounds;
    float farthest = 0.0f;
    for (size_t i = 0; i < middle.size(); ++i)
    {
        bounds.UnionWith(middle[i]);
        farthest = std::max(farthest, (middle[i] - (a[i] + b[i]) * 0.5f).GetLengthSq());
    }
    return farthest > 1e-6f * bounds.GetSize().GetLengthSq();
}

// The shapes a prim has while the shutter is open: at how many even keys, and its points at each, empty
// for one that keeps its shape.
struct ShapeMotion
{
    int keys = 1;
    std::vector<VtValue> points;
};

// Every sample is on a key, and there are more keys where the points take a curve from one sample to the
// next, as those a skeleton turns do. What moves by velocities has the keys it asks for (MotionAPI's
// nonlinearSampleCount).
ShapeMotion ReadShapeMotion(HdContainerDataSourceHandle const& prim, HdUcrShutter const& shutter)
{
    ShapeMotion motion;
    if (!shutter.Moves())
        return motion;
    std::vector<float> times;
    HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(prim);
    for (const TfToken& name : ShapePrimvars())
        if (HdPrimvarSchema primvar = primvars.GetPrimvar(name))
            AddSampleTimes(primvar.GetFlattenedPrimvarValue(), shutter, &times);
    motion.keys = KeyCount(times, shutter);
    if (motion.keys < 2)
        return motion;
    const auto at = [&](int k, int keys) {
        return PrimvarValue(prim, HdTokens->points, nullptr, shutter.At(k, keys));
    };
    for (int k = 0; k < motion.keys; ++k)
        motion.points.push_back(at(k, motion.keys));
    if (primvars.GetPrimvar(HdTokens->velocities) || primvars.GetPrimvar(HdTokens->accelerations))
        return motion;

    while (2 * motion.keys - 1 <= kMostShapeKeys)
    {
        const int keys = 2 * motion.keys - 1;
        std::vector<VtValue> points(static_cast<size_t>(keys));
        bool bends = false;
        for (int k = 0; k < keys; k += 2)
            points[size_t(k)] = motion.points[size_t(k / 2)];
        for (int k = 1; k < keys; k += 2)
        {
            points[size_t(k)] = at(k, keys);
            const VtVec3fArray a = ToVec3fArray(points[size_t(k) - 1]), middle = ToVec3fArray(points[size_t(k)]),
                               b = ToVec3fArray(points[size_t(k) + 1]);
            if (a.size() != middle.size() || b.size() != middle.size())
                return motion;
            bends = bends || BendsFar(a, middle, b);
        }
        if (!bends)
            break;
        motion.keys = keys;
        motion.points = std::move(points);
    }
    return motion;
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
// The colour spaces of a light's colour and of its texture, and the one the scene is rendered in.
// Empty for a colour or a texture that says none.
struct LightColors
{
    std::string color, texture, shadow, working;
};

// Hydra has no colour space in a light's data source. It has one for each parameter of the network
// that ends in a light, which UsdImaging gives light prims and mesh lights and where the colour space
// is the attribute's, the prim's or that of the nearest prim above that has one (UsdColorSpaceAPI).
LightColors ReadLightColors(SdfPath const& path, HdContainerDataSourceHandle const& prim, std::string const& working)
{
    LightColors colors;
    colors.working = working;
    if (HdContainerDataSourceHandle network = HdMaterialSchema::GetFromParent(prim).GetMaterialNetwork().GetContainer())
    {
        HdDataSourceMaterialNetworkInterface interface(path, network, prim);
        const auto terminal = interface.GetTerminalConnection(HdMaterialTerminalTokens->light);
        if (terminal.first)
        {
            const TfToken& node = terminal.second.upstreamNodeName;
            colors.color = interface.GetNodeParameterData(node, HdLightTokens->color).colorSpace.GetString();
            colors.texture = interface.GetNodeParameterData(node, HdLightTokens->textureFile).colorSpace.GetString();
            colors.shadow = interface.GetNodeParameterData(node, HdLightTokens->shadowColor).colorSpace.GetString();
        }
    }
    return colors;
}

// A light's colour in the rendering colour space. One that says no colour space is of linear Rec.709,
// as UsdColorSpaceAPI has it. What a smaller gamut cannot hold is cut at 0.
GfVec3f LightColor(GfVec3f const& color, std::string const& space, std::string const& working)
{
    const GfVec3f converted = HdUcrConvertColor(color, space.empty() ? std::string("lin_rec709_scene") : space, working);
    if (converted == color)
        return color;
    return GfVec3f(std::max(converted[0], 0.0f), std::max(converted[1], 0.0f), std::max(converted[2], 0.0f));
}

GfVec3f LightEmission(HdContainerDataSourceHandle const& light, LightColors const& colors)
{
    float intensity = 1.0f, exposure = 0.0f, enableTemperature = 0.0f, temperature = 6500.0f;
    GfVec3f color(1.0f);
    ToFloat(SampledValue(light->Get(HdLightTokens->intensity)), &intensity);
    ToFloat(SampledValue(light->Get(HdLightTokens->exposure)), &exposure);
    ToColor(SampledValue(light->Get(HdLightTokens->color)), &color);
    ToFloat(SampledValue(light->Get(HdLightTokens->enableColorTemperature)), &enableTemperature);
    ToFloat(SampledValue(light->Get(HdLightTokens->colorTemperature)), &temperature);
    GfVec3f emission = LightColor(color, colors.color, colors.working) * (intensity * std::exp2(exposure));
    // The colour of a temperature is one of linear Rec.709 whatever the light's colour is in (UsdLux), and
    // the two are multiplied in the rendering colour space.
    if (enableTemperature != 0.0f)
        emission = GfCompMult(emission,
                              LightColor(UsdLuxBlackbodyTemperatureAsRgb(temperature), std::string(), colors.working));
    return emission;
}

// The colour space a light's texture is read in: the file's own guess where the light says none.
std::string LightTextureSpace(LightColors const& colors)
{
    return colors.texture.empty() ? std::string("auto") : colors.texture;
}

// UsdLux's multipliers of what surfaces reflect of a light, by diffuse lobes and by the others.
void SetLightMultipliers(HdContainerDataSourceHandle const& light, UcrLightGpu* gpu)
{
    gpu->diffuse = gpu->specular = 1.0f;
    ToFloat(SampledValue(light->Get(HdLightTokens->diffuse)), &gpu->diffuse);
    ToFloat(SampledValue(light->Get(HdLightTokens->specular)), &gpu->specular);
    gpu->diffuse = std::max(gpu->diffuse, 0.0f);
    gpu->specular = std::max(gpu->specular, 0.0f);
}

// UsdLux's shadow controls (ShadowAPI), which are not physical: whether a light has shadows at all,
// how far from a surface something shadows it, a falloff over the last part of that distance, and the
// colour of its shadows, which is the share of the light that still arrives where it is shadowed. A
// light that says none of them is left as it is (UCR_LIGHT_SHADOW_CONTROLS).
void SetLightShadows(HdContainerDataSourceHandle const& light, LightColors const& colors, UcrLightGpu* gpu)
{
    float enable = 1.0f, distance = -1.0f, falloff = -1.0f, gamma = 1.0f;
    GfVec3f color(0.0f);
    ToFloat(SampledValue(light->Get(HdLightTokens->shadowEnable)), &enable);
    ToFloat(SampledValue(light->Get(HdLightTokens->shadowDistance)), &distance);
    ToFloat(SampledValue(light->Get(HdLightTokens->shadowFalloff)), &falloff);
    ToFloat(SampledValue(light->Get(HdLightTokens->shadowFalloffGamma)), &gamma);
    ToColor(SampledValue(light->Get(HdLightTokens->shadowColor)), &color);
    color = LightColor(color, colors.shadow, colors.working);
    for (int c = 0; c < 3; ++c)
        color[c] = std::isfinite(color[c]) ? std::max(color[c], 0.0f) : 0.0f;
    // A distance below 0 is no limit.
    const bool limited = std::isfinite(distance) && distance >= 0.0f;
    gpu->shadowDistance = 1e30f;
    gpu->shadowFalloffGamma = 1.0f;
    if (enable != 0.0f && !limited && color == GfVec3f(0.0f))
        return;
    gpu->flags |= UCR_LIGHT_SHADOW_CONTROLS;
    for (int c = 0; c < 3; ++c)
        gpu->shadowColor[c] = color[c];
    if (enable == 0.0f)
    {
        gpu->shadowDistance = 0.0f;
        return;
    }
    if (!limited)
        return;
    gpu->shadowDistance = distance;
    // The falloff is part of the distance, and there is none without one.
    if (std::isfinite(falloff) && falloff > 0.0f)
        gpu->shadowFalloff = std::min(falloff, distance);
    if (std::isfinite(gamma) && gamma > 0.0f)
        gpu->shadowFalloffGamma = gamma;
}

float Luminance(GfVec3f const& c)
{
    return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

GfVec3f TexelRgb(ucr::TextureImage const& image, const uint8_t* pixels, size_t index)
{
    const GfVec4f texel = HdUcrTexel(image, pixels, index);
    return GfVec3f(texel[0], texel[1], texel[2]);
}

// The file of a light's texture (texture:file); empty for none.
std::string LightTexturePath(HdContainerDataSourceHandle const& light)
{
    const VtValue file = SampledValue(light->Get(HdLightTokens->textureFile));
    if (!file.IsHolding<SdfAssetPath>())
        return std::string();
    const SdfAssetPath& asset = file.UncheckedGet<SdfAssetPath>();
    return asset.GetResolvedPath().empty() ? asset.GetAssetPath() : asset.GetResolvedPath();
}

// A light's IES profile as the kernel reads it (core/ies.h): where its candela are in the lights'
// data, and their mean. Read once for a light prim, whose instances share it.
struct IesShape
{
    bool valid = false;
    uint32_t dataOffset = 0, width = 0, height = 0;
    float angleScale = 0.0f, mean = 1.0f;
};

IesShape ReadIes(HdContainerDataSourceHandle const& light, std::vector<float>* lightData)
{
    IesShape shape;
    const auto param = [&](TfToken const& name) {
        float v = 0.0f;
        ToFloat(SampledValue(light->Get(name)), &v);
        return v;
    };
    const VtValue iesFile = SampledValue(light->Get(HdLightTokens->shapingIesFile));
    if (!iesFile.IsHolding<SdfAssetPath>())
        return shape;
    const SdfAssetPath& asset = iesFile.UncheckedGet<SdfAssetPath>();
    const std::string path = asset.GetResolvedPath().empty() ? asset.GetAssetPath() : asset.GetResolvedPath();
    if (path.empty())
        return shape;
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
        const ucr::IesGrid grid = ucr::bakeIes(profile, param(HdLightTokens->shapingIesNormalize) != 0.0f);
        shape.valid = true;
        shape.dataOffset = uint32_t(lightData->size());
        shape.width = uint32_t(grid.width);
        shape.height = uint32_t(grid.height);
        shape.angleScale = param(HdLightTokens->shapingIesAngleScale);
        shape.mean = float(grid.mean);
        lightData->insert(lightData->end(), grid.values.begin(), grid.values.end());
    }
    return shape;
}

// A distant, rect, disk, sphere or cylinder light as the kernel samples it (kernel/light/light.h).
// Sizes take the transform's scale; a sphere scaled unevenly stays a sphere of the mean radius.
bool MakeLight(TfToken const& type, HdContainerDataSourceHandle const& light, LightColors const& colors,
               GfMatrix4d const& xf, IesShape const& ies, UcrLightGpu* gpu)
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
    const GfVec3f emission = LightEmission(light, colors);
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
    gpu->coneAngle = gpu->coneSmoothStart = float(M_PI);
    SetLightMultipliers(light, gpu);
    SetLightShadows(light, colors, gpu);
    gpu->oneMinusCosHalfAngle = 0.0f;

    float area = 0.0f;
    if (type == HdPrimTypeTokens->distantLight)
    {
        // Radiance from a disc of the given angle; with normalize on, the irradiance of a
        // surface facing it is intensity itself.
        gpu->type = UCR_LIGHT_DISTANT;
        put(gpu->normal, axisZ);  // towards the light
        const float angle = std::clamp(param(HdLightTokens->angle, 0.53f), 0.0f, 360.0f);
        // 1 - cos of the half angle, by the sine of half of that: small discs keep their digits.
        const float sinQuarter = std::sin(0.25f * angle * float(M_PI) / 180.0f);
        const float oneMinusCos = 2.0f * sinQuarter * sinQuarter;
        const float solidAngle = 2.0f * float(M_PI) * oneMinusCos;
        // Too small to tell from a delta direction, whose radiance stands for irradiance. An angle of 0
        // has the intensity as that, as with normalize on.
        const bool delta = solidAngle <= 1e-9f;
        GfVec3f radiance = emission;
        if (delta)
            radiance *= normalize || angle <= 0.0f ? 1.0f : solidAngle;
        else if (normalize)
        {
            // UsdLux's size factor: the irradiance of a surface facing the disc, pi sin^2 of the half
            // angle, and past a hemisphere pi (2 - sin^2).
            const float sin2 = oneMinusCos * (2.0f - oneMinusCos);
            radiance /= float(M_PI) * (oneMinusCos <= 1.0f ? sin2 : 2.0f - sin2);
        }
        gpu->oneMinusCosHalfAngle = delta ? 0.0f : oneMinusCos;
        put(gpu->radiance, GfVec3d(radiance));
        gpu->power = Luminance(delta ? radiance : radiance * solidAngle);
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

    // Shaping (UsdLuxShapingAPI): focus, and a cone. One that cuts nothing off is left out: it is hard
    // and as wide as the directions the light emits in, 90 degrees from its axis for rect and disk
    // lights and 180 for the others.
    const bool oneSided = gpu->type == UCR_LIGHT_RECT || gpu->type == UCR_LIGHT_DISK;
    gpu->focus = std::max(param(HdLightTokens->shapingFocus, 0.0f), 0.0f);
    GfVec3f tint(0.0f);
    ToColor(SampledValue(light->Get(HdLightTokens->shapingFocusTint)), &tint);
    put(gpu->focusTint, GfVec3d(tint));
    const float cone = param(HdLightTokens->shapingConeAngle, 180.0f);
    const float softness = std::clamp(param(HdLightTokens->shapingConeSoftness, 0.0f), 0.0f, 1.0f);
    const bool hasCone = cone < (oneSided ? 90.0f : 180.0f) || softness > 0.0f;
    if (hasCone)
    {
        gpu->coneAngle = std::max(cone, 0.0f) * float(M_PI) / 180.0f;
        gpu->coneSmoothStart = gpu->coneAngle * (1.0f - softness);
    }
    if (gpu->focus > 0.0f || hasCone)
        gpu->flags |= UCR_LIGHT_SHAPED;
    // The power the shaping lets through, for picking among lights: what focus keeps of the
    // light leaving each side (|cos|^focus averaged over a cosine-weighted hemisphere for rect
    // and disk lights, over all directions for the others, lerped towards the tint), and what
    // the cone keeps (its share of those directions).
    if (gpu->focus > 0.0f)
    {
        const float kept = oneSided ? 2.0f / (gpu->focus + 2.0f) : 1.0f / (gpu->focus + 1.0f);
        const float tintLum = std::clamp(Luminance(tint), 0.0f, 1.0f);
        gpu->power *= tintLum + (1.0f - tintLum) * kept;
    }
    if (hasCone)
    {
        const float widest = std::min(gpu->coneAngle, oneSided ? 0.5f * float(M_PI) : float(M_PI));
        const float s = std::sin(widest);
        gpu->power *= oneSided ? s * s : 0.5f * (1.0f - std::cos(widest));
    }

    // An IES profile: candela scale the radiance, divided by their mean over the directions
    // the profile covers with normalize on (core/ies.h).
    if (ies.valid)
    {
        gpu->flags |= UCR_LIGHT_SHAPED | UCR_LIGHT_IES;
        gpu->dataOffset = ies.dataOffset;
        gpu->mapWidth = ies.width;
        gpu->mapHeight = ies.height;
        gpu->iesAngleScale = ies.angleScale;
        gpu->power *= ies.mean;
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

// A priority among dielectrics that overlap (docs/ARCHITECTURE.md §7.2), more for what wins. No standard
// says where that is written, MaterialX's and OpenPBR's surfaces have no input for it. So it is read from
// where renderers have theirs, by the names below: an input of a material's MaterialX surface, as Karma
// has it, or a primvar of the prim, as RenderMan and Karma have it, and one of ours in either place.
// Karma's count the other way, down from 0 for what wins over all. Each returns false for a value that
// is none.
struct PriorityName
{
    TfToken name;
    float sign;
};

bool ToPriority(VtValue const& value, float sign, int32_t* priority)
{
    uint32_t width = 0;
    std::vector<float> values;
    if (!ToFloats(value, &width, &values) || width != 1 || values.empty() || !std::isfinite(values[0]))
        return false;
    *priority = int32_t(std::lround(sign * std::clamp(values[0], -32767.0f, 32767.0f)));
    return true;
}

// What the prim says, which goes before what its material does, as Karma has it.
bool PrimPriority(HdContainerDataSourceHandle const& prim, int32_t* priority)
{
    static const PriorityName names[] = {{TfToken("ucr:dielectricPriority"), 1.0f},
                                         {TfToken("ri:attributes:trace:intersectpriority"), 1.0f},
                                         {TfToken("karma:object:dielectricpriority"), -1.0f}};
    for (const PriorityName& n : names)
        if (ToPriority(PrimvarValue(prim, n.name), n.sign, priority))
            return true;
    return false;
}

// What the surface of a material's network says: the node its surface is, or the nearest one upstream
// that says one, as the surfaces a mix is of do.
bool SurfacePriority(HdMaterialNetworkInterface const& network, int32_t* priority)
{
    static const PriorityName names[] = {{TfToken("ucr:dielectricPriority"), 1.0f},
                                         {TfToken("karma:dielectricpriority"), -1.0f}};
    const HdMaterialNetworkInterface::InputConnectionResult terminal =
        network.GetTerminalConnection(HdMaterialTerminalTokens->surface);
    if (!terminal.first)
        return false;
    std::vector<TfToken> nodes{terminal.second.upstreamNodeName};
    std::set<TfToken> seen{nodes.front()};
    for (size_t i = 0; i < nodes.size(); ++i)
    {
        for (const PriorityName& n : names)
            if (ToPriority(network.GetNodeParameterValue(nodes[i], n.name), n.sign, priority))
                return true;
        for (const TfToken& input : network.GetNodeInputConnectionNames(nodes[i]))
            for (const auto& connection : network.GetNodeInputConnection(nodes[i], input))
                if (seen.insert(connection.upstreamNodeName).second)
                    nodes.push_back(connection.upstreamNodeName);
    }
    return false;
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

// What a prim says of its own display colour and opacity. Where there is one for each face, point or
// corner they are read from its primvars where it is hit, and the first stands in where it has none.
HdUcrDisplayStyle ReadDisplayStyle(HdContainerDataSourceHandle const& prim, std::string const& working)
{
    HdUcrDisplayStyle style;
    TfToken interpolation;
    VtValue value = PrimvarValue(prim, _tokens->displayColor, &interpolation);
    if (ToColor(value, &style.color))
    {
        DisplayColorsToWorking(prim, working, &style.color, 1);
        style.hasColor = true;
        style.colorVaries = interpolation != HdPrimvarSchemaTokens->constant && value.GetArraySize() > 1;
    }
    value = PrimvarValue(prim, _tokens->displayOpacity, &interpolation);
    uint32_t width = 0;
    std::vector<float> opacities;
    if (ToFloats(value, &width, &opacities) && width == 1 && !opacities.empty())
    {
        style.opacity = std::clamp(opacities[0], 0.0f, 1.0f);
        style.hasOpacity = true;
        style.opacityVaries = interpolation != HdPrimvarSchemaTokens->constant && opacities.size() > 1;
    }
    return style;
}

// The same of an instancer: one for each of its instances, or one for all.
void ReadInstanceDisplay(HdContainerDataSourceHandle const& prim, std::string const& working, VtVec3fArray* colors,
                         std::vector<float>* opacities)
{
    *colors = ToVec3fArray(PrimvarValue(prim, _tokens->displayColor));
    if (!colors->empty())
        DisplayColorsToWorking(prim, working, colors->data(), colors->size());
    uint32_t width = 0;
    if (!ToFloats(PrimvarValue(prim, _tokens->displayOpacity), &width, opacities) || width != 1)
        opacities->clear();
}

std::pair<uint64_t, uint64_t> InstanceDisplayHash(VtVec3fArray const& colors, std::vector<float> const& opacities)
{
    DataHash hash;
    hash.Add(colors.cdata(), colors.size() * sizeof(GfVec3f));
    hash.Add(opacities.data(), opacities.size() * sizeof(float));
    return {hash.a, hash.b};
}

// An instance's value, of values that are one for each instance or one for all; null without.
template <class Array>
auto InstanceValue(Array const& values, int index) -> decltype(&values[0])
{
    return size_t(index) < values.size() ? &values[size_t(index)] : values.size() == 1 ? &values[0] : nullptr;
}

// Inputs of a network made here.
ucr::NetworkInput FloatsInput(std::vector<float> values)
{
    ucr::NetworkInput input;
    input.value.kind = ucr::ParamValue::Kind::Floats;
    input.value.floats = std::move(values);
    return input;
}

ucr::NetworkInput StringInput(std::string value)
{
    ucr::NetworkInput input;
    input.value.kind = ucr::ParamValue::Kind::String;
    input.value.string = std::move(value);
    return input;
}

ucr::NetworkInput NodeInput(const char* node)
{
    ucr::NetworkInput input;
    input.upstreamNode = node;
    input.upstreamOutput = "out";
    return input;
}

// A mesh that is a light as well (UsdLux's MeshLightAPI). Its radiance is the light's colour, intensity
// and exposure, over the mesh's area in the scene where it is normalized.
struct MeshLight
{
    HdUcrSurfaceLight light;
    bool normalize = false;
};

MeshLight ReadMeshLight(SdfPath const& path, HdContainerDataSourceHandle const& prim, std::string const& working)
{
    MeshLight result;
    HdContainerDataSourceHandle light = HdContainerDataSource::Cast(prim->Get(HdLightSchemaTokens->light));
    float isLight = 0.0f;
    if (!light || !ToFloat(SampledValue(light->Get(_tokens->isLight)), &isLight) || isLight == 0.0f)
        return result;
    // Hydra has the inputs of such a light as a network of the prim's own that ends in a light, where
    // a light prim has them in its light data source: here they are made that.
    std::vector<TfToken> names;
    std::vector<HdDataSourceBaseHandle> values;
    if (HdContainerDataSourceHandle network = HdMaterialSchema::GetFromParent(prim).GetMaterialNetwork().GetContainer())
    {
        HdDataSourceMaterialNetworkInterface interface(path, network, prim);
        const auto terminal = interface.GetTerminalConnection(HdMaterialTerminalTokens->light);
        if (terminal.first)
            for (const TfToken& name : interface.GetAuthoredNodeParameterNames(terminal.second.upstreamNodeName))
            {
                names.push_back(name);
                values.push_back(HdRetainedSampledDataSource::New(
                    interface.GetNodeParameterValue(terminal.second.upstreamNodeName, name)));
            }
    }
    const HdContainerDataSourceHandle inputs =
        HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
    result.light.on = true;
    result.light.radiance = LightEmission(inputs, ReadLightColors(path, prim, working));
    for (int c = 0; c < 3; ++c)
        result.light.radiance[c] = std::max(result.light.radiance[c], 0.0f);
    float normalize = 0.0f;
    ToFloat(SampledValue(inputs->Get(HdLightTokens->normalize)), &normalize);
    result.normalize = normalize != 0.0f;
    const VtValue sync = SampledValue(light->Get(_tokens->materialSyncMode));
    const TfToken mode = sync.IsHolding<TfToken>() ? sync.UncheckedGet<TfToken>() : TfToken();
    result.light.sync = mode == _tokens->independent          ? HdUcrSurfaceLight::Sync::Add
                        : mode == _tokens->noMaterialResponse ? HdUcrSurfaceLight::Sync::Alone
                                                              : HdUcrSurfaceLight::Sync::Tint;
    return result;
}

// The area of a mesh's triangles where xform places it; 0 for curves and points.
double MeshArea(ucr::MeshDesc const& mesh, GfMatrix4d const& xform)
{
    if (mesh.isCurves())
        return 0.0;
    const size_t vertices = mesh.vertexCount();
    const auto at = [&](uint32_t vertex) {
        const float* p = mesh.positions.data() + size_t(vertex) * 3;
        return xform.Transform(GfVec3d(p[0], p[1], p[2]));
    };
    double area = 0.0;
    for (size_t t = 0; t < mesh.triangleCount(); ++t)
    {
        const uint32_t* v = mesh.triangles.data() + t * 3;
        if (v[0] >= vertices || v[1] >= vertices || v[2] >= vertices)
            continue;
        const GfVec3d p0 = at(v[0]);
        area += 0.5 * GfCross(at(v[1]) - p0, at(v[2]) - p0).GetLength();
    }
    return area;
}

// How a transform stretches what it places: the products of its axes, which say what it does to areas.
std::array<double, 6> Stretch(GfMatrix4d const& m)
{
    const GfVec3d x(m[0][0], m[0][1], m[0][2]), y(m[1][0], m[1][1], m[1][2]), z(m[2][0], m[2][1], m[2][2]);
    return {GfDot(x, x), GfDot(y, y), GfDot(z, z), GfDot(x, y), GfDot(y, z), GfDot(z, x)};
}

// A surface's light in a network of its material, and in the name the material is kept by.
void SetLight(HdUcrSurfaceLight const& light, ucr::NetworkDesc* network)
{
    if (!light.on)
        return;
    network->light = light.sync == HdUcrSurfaceLight::Sync::Add ? ucr::NetworkDesc::Light::Add
                                                                 : ucr::NetworkDesc::Light::Tint;
    for (int c = 0; c < 3; ++c)
        network->lightRadiance[c] = light.radiance[c];
}

std::string LightKey(HdUcrSurfaceLight const& light)
{
    if (!light.on)
        return {};
    char key[96];
    std::snprintf(key, sizeof(key), " light %d %.9g %.9g %.9g", int(light.sync), light.radiance[0], light.radiance[1],
                  light.radiance[2]);
    return key;
}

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

void HashMeshTopology(HdContainerDataSourceHandle const& prim, bool refined, DataHash* result)
{
    DataHash& hash = *result;
    HdMeshSchema meshSchema = HdMeshSchema::GetFromParent(prim);
    if (!meshSchema)
        return;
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
    if (refined)
    {
        const PxOsdSubdivTags tags = SubdivisionTags(meshSchema);
        for (const TfToken& rule : {tags.GetVertexInterpolationRule(), tags.GetFaceVaryingInterpolationRule(),
                                    tags.GetTriangleSubdivision()})
            hash.Add(rule);
        for (const VtIntArray& array : {tags.GetCreaseIndices(), tags.GetCreaseLengths(), tags.GetCornerIndices()})
            hash.Add(array);
        for (const VtFloatArray& array : {tags.GetCreaseWeights(), tags.GetCornerWeights()})
            hash.Add(array.cdata(), array.size() * sizeof(float));
    }
}

// Triangles of displaced meshes whose size on screen nobody asked to follow: of one, and all.
constexpr uint64_t kMostDisplacedTriangles = 1u << 20, kLeastDisplacedTriangles = 1u << 14;
constexpr uint64_t kAllDisplacedTriangles = 1u << 24;

// What is done to a mesh besides reading it.
struct MeshRecipe
{
    HdUcrRefinement refinement;
    std::shared_ptr<const HdUcrFaceParts> parts;  // null when it is all one
    std::vector<std::shared_ptr<const HdUcrDisplacement>> displacements;  // of each part; empty without any
    DataHash displacementHash;
    std::string workingColorSpace;  // that the primvars of colours are converted to

    bool Displaces() const { return !displacements.empty(); }
    // Cut by size rather than by level (HdUcrDicer).
    bool Dices() const { return Displaces() || refinement.edgeLength > 0.0f; }
    bool Refines() const { return Dices() || refinement.level > 0; }
    DataHash Hash() const
    {
        DataHash hash;
        hash.Add(TfToken(workingColorSpace));
        // Not the parts' materials: copies with others share a mesh.
        if (parts)
            hash.Add(parts->ofFace.data(), parts->ofFace.size() * sizeof(int32_t));
        if (!Refines())
            return hash;
        hash.Add(refinement.level);
        hash.Add(&refinement.edgeLength, sizeof(float));
        hash.Add(&refinement.triangles, sizeof(uint64_t));
        if (refinement.local)
        {
            hash.Add(refinement.objectToWorld.data(), 16 * sizeof(double));
            hash.Add(refinement.eye.data(), 3 * sizeof(double));
        }
        if (Displaces())
        {
            hash.Add(&displacementHash.a, sizeof(uint64_t));
            hash.Add(&displacementHash.b, sizeof(uint64_t));
        }
        return hash;
    }
};

HdUcrCurveTopology CurveTopology(HdContainerDataSourceHandle const& prim)
{
    HdUcrCurveTopology topology;
    HdBasisCurvesTopologySchema schema = HdBasisCurvesSchema::GetFromParent(prim).GetTopology();
    if (!schema)
        return topology;
    topology.counts = TypedValue<VtIntArray>(schema.GetCurveVertexCounts(), VtIntArray());
    topology.indices = TypedValue<VtIntArray>(schema.GetCurveIndices(), VtIntArray());
    topology.type = TypedValue<TfToken>(schema.GetType(), HdTokens->linear);
    topology.basis = TypedValue<TfToken>(schema.GetBasis(), HdTokens->bezier);
    topology.wrap = TypedValue<TfToken>(schema.GetWrap(), HdTokens->nonperiodic);
    return topology;
}

bool IsGeometry(TfToken const& type)
{
    return type == HdPrimTypeTokens->mesh || type == HdPrimTypeTokens->basisCurves || type == HdPrimTypeTokens->points;
}

// Of everything a prim's geometry is made from (HdUcrSceneObserver::_Mesh). frame: of all that but what
// changes as a mesh deforms, its points and how many shapes it has of them, and its normals, which a
// subdivision surface has of its own.
// shapeKeys: how many shapes it has while the shutter is open, for what builds it.
DataHash HashGeometry(TfToken const& type, HdContainerDataSourceHandle const& prim, HdUcrShutter const& shutter,
                      MeshRecipe const& recipe, int* shapeKeys, DataHash* frame = nullptr)
{
    DataHash hash = recipe.Hash();
    hash.Add(type);
    if (type == HdPrimTypeTokens->mesh)
        HashMeshTopology(prim, recipe.Refines(), &hash);
    else if (type == HdPrimTypeTokens->basisCurves)
    {
        const HdUcrCurveTopology topology = CurveTopology(prim);
        for (const VtIntArray& array : {topology.counts, topology.indices})
            hash.Add(array);
        for (const TfToken& token : {topology.type, topology.basis, topology.wrap})
            hash.Add(token);
    }
    const auto add = [&](TfToken const& name) {
        TfToken interpolation;
        if (!hash.Add(PrimvarValue(prim, name, &interpolation)))
            return;
        hash.Add(name);
        hash.Add(interpolation);
        if (std::string space; PrimvarColorSpace(prim, name, &space))
            hash.Add(TfToken(space));
        if (recipe.Refines())
            hash.Add(PrimvarIndices(prim, name));
    };
    for (const TfToken& name : HdPrimvarsSchema::GetFromParent(prim).GetPrimvarNames())
        if (name != HdTokens->points && name != HdTokens->normals)
            add(name);
    const ShapeMotion motion = ReadShapeMotion(prim, shutter);
    const int keys = *shapeKeys = motion.keys;
    if (frame)
        *frame = hash;
    hash.Add(keys);
    add(HdTokens->points);
    add(HdTokens->normals);
    for (int k = 0; keys > 1 && k < keys; ++k)
        for (const TfToken& name : ShapePrimvars())
            hash.Add(name == HdTokens->points ? motion.points[size_t(k)]
                                             : PrimvarValue(prim, name, nullptr, shutter.At(k, keys)));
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
// Only the terminal asked for is read, and the other left empty.
bool ReadNetwork(HdMaterialNetworkInterface const& network, TfToken const& terminalName, ucr::NetworkDesc* desc,
                 std::string const& workingColorSpace)
{
    const HdMaterialNetworkInterface::InputConnectionResult terminal = network.GetTerminalConnection(terminalName);
    if (!terminal.first)
        return false;
    std::string& terminalNode = terminalName == HdMaterialTerminalTokens->displacement ? desc->displacementNode
                                : terminalName == HdMaterialTerminalTokens->volume     ? desc->volumeNode
                                                                                       : desc->surfaceNode;
    terminalNode = terminal.second.upstreamNodeName.GetString();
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
            if (param != _tokens->file && input.value.kind == ucr::ParamValue::Kind::Floats &&
                !input.value.colorSpace.empty() &&
                (data.value.IsHolding<GfVec3f>() || data.value.IsHolding<GfVec3d>() ||
                 data.value.IsHolding<GfVec4f>() || data.value.IsHolding<GfVec4d>()))
            {
                const GfVec3f converted = HdUcrConvertColor(
                    GfVec3f(input.value.floats[0], input.value.floats[1], input.value.floats[2]),
                    input.value.colorSpace, workingColorSpace);
                input.value.floats[0] = converted[0];
                input.value.floats[1] = converted[1];
                input.value.floats[2] = converted[2];
            }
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
            // The colour space of a file whose name comes from another node, where that says none.
            if (inputName == _tokens->file && input.value.colorSpace.empty())
                input.value.colorSpace = !sourceColorSpace.empty()            ? sourceColorSpace
                                         : type.GetString() == "UsdUVTexture" ? "auto"
                                                                              : "raw";
            if (inputName == _tokens->file && input.value.colorSpace == _tokens->sRGB)
                input.value.colorSpace = "srgb_texture";
        }
    }
    return desc->nodes.count(terminalNode) > 0;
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

// A surface refined as recipe says, mesh holding the cage's points. Authored normals of a
// subdivision surface are the cage's and say nothing of it, so it has its own. False when it stays a
// cage. With keep the mesh's points and normals are left to the dicer it gives, for as many places of the
// cage's points as there are; false then too for a mesh whose normals are authored.
bool BuildRefined(SdfPath const& path, HdContainerDataSourceHandle const& prim, HdMeshSchema const& schema,
                  HdMeshTopology const& topology, MeshRecipe const& recipe, float time, ucr::MeshArrays* mesh,
                  std::shared_ptr<const HdUcrDicer>* keep = nullptr, HdUcrDicer const* before = nullptr)
{
    const bool smooth = topology.GetScheme() == PxOsdOpenSubdivTokens->catmullClark ||
                        topology.GetScheme() == PxOsdOpenSubdivTokens->loop;
    if (!recipe.Refines() || (!smooth && !recipe.Displaces()))
        return false;
    using Kind = HdUcrCagePrimvar::Kind;
    const size_t pointCount = mesh->positions.size() / 3;
    const size_t cornerCount = topology.GetFaceVertexIndices().size();
    std::vector<HdUcrCagePrimvar> cage;           // what the refinement interpolates
    std::vector<ucr::MeshArrays::Primvar> follow;  // and the same, for mesh
    std::vector<ucr::MeshArrays::Primvar> constants, uniforms;
    size_t normalsAt = size_t(-1);  // in cage, of polygons that have them
    for (const TfToken& name : HdPrimvarsSchema::GetFromParent(prim).GetPrimvarNames())
    {
        const bool normals = name == HdTokens->normals;
        if (name == HdTokens->points || (normals && smooth))
            continue;
        TfToken interpolation;
        ucr::MeshArrays::Primvar pv;
        std::vector<float> values;
        if (!ToFloats(PrimvarValue(prim, name, &interpolation, normals ? time : 0.0f), &pv.width, &values) ||
            pv.width == 0 || pv.width > 4 || values.empty())
            continue;
        if (normals && (pv.width != 3 || (interpolation != HdPrimvarSchemaTokens->vertex &&
                                          interpolation != HdPrimvarSchemaTokens->varying &&
                                          interpolation != HdPrimvarSchemaTokens->faceVarying)))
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
        if (normals)
            normalsAt = cage.size();
        cage.push_back(std::move(source));
        follow.push_back(std::move(pv));
    }

    PxOsdMeshTopology surface(topology.GetScheme(), topology.GetOrientation(), topology.GetFaceVertexCounts(),
                              topology.GetFaceVertexIndices(), topology.GetHoleIndices(), SubdivisionTags(schema));
    if (keep && (normalsAt != size_t(-1) || !recipe.Dices()))
        return false;
    if (recipe.Dices())
    {
        const VtVec3fArray measured = ToVec3fArray(PrimvarValue(prim, HdTokens->points, nullptr, 0.0f));
        if (measured.size() != pointCount)
            return false;
        const std::shared_ptr<const HdUcrDicer> dicer =
            HdUcrDicer::Make(path, surface, recipe.refinement, measured, keep != nullptr, &cage, mesh, before);
        if (!dicer)
            return false;
        if (keep)
            *keep = dicer;
        else
        {
            std::vector<float> positions(dicer->PointCount() * 3), normals(dicer->NormalCount() * 3);
            dicer->Evaluate(mesh->positions.data(), positions.data(), normals.data());
            mesh->positions = std::move(positions);
            mesh->normals = std::move(normals);
        }
    }
    else if (!HdUcrSubdivide(path, surface, recipe.refinement.level, &cage, mesh))
        return false;

    mesh->primvars = std::move(constants);
    for (size_t i = 0; i < follow.size(); ++i)
    {
        if (i == normalsAt)
        {
            mesh->normals = std::move(cage[i].values);
            mesh->normalsPerCorner = follow[i].interpolation == UCR_PRIMVAR_CORNER;
            for (size_t n = 0; n + 2 < mesh->normals.size(); n += 3)
                reinterpret_cast<GfVec3f*>(&mesh->normals[n])->Normalize();
            continue;
        }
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
    // Before the mesh is displaced, which a primvar of colours may do.
    PrimvarsToWorking(prim, recipe.workingColorSpace, mesh);
    return true;
}

// A mesh as the displacer reads it.
HdUcrDisplacer::Surface DisplacedSurface(ucr::MeshArrays const& mesh)
{
    const auto view = [](auto const& values) {
        return ucr::ArrayView<typename std::decay_t<decltype(values)>::value_type>{values.data(), values.size()};
    };
    HdUcrDisplacer::Surface surface;
    surface.vertices = mesh.positions.size() / 3;
    surface.normalsPerCorner = mesh.normalsPerCorner;
    surface.triangles = view(mesh.triangles);
    surface.faceIds = view(mesh.faceIds);
    for (const ucr::MeshArrays::Primvar& primvar : mesh.primvars)
        surface.primvars.push_back({primvar.name, primvar.width, primvar.interpolation, view(primvar.data)});
    return surface;
}

// A mesh prim as triangles, in the shape it has at a time from the frame on. False without any.
bool BuildMesh(SdfPath const& path, HdContainerDataSourceHandle const& prim, float time, MeshRecipe const& recipe,
               ucr::MeshArrays* mesh)
{
    HdMeshSchema meshSchema = HdMeshSchema::GetFromParent(prim);
    const VtVec3fArray points = ToVec3fArray(PrimvarValue(prim, HdTokens->points, nullptr, time));
    if (!meshSchema || points.empty())
        return false;

    HdMeshTopology topology(meshSchema);
    if (HdBoolDataSourceHandle doubleSided = meshSchema.GetDoubleSided())
        mesh->doubleSided = doubleSided->GetTypedValue(0.0f);
    mesh->positions.resize(points.size() * 3);
    for (size_t i = 0; i < points.size(); ++i)
        for (int c = 0; c < 3; ++c)
            mesh->positions[i * 3 + c] = points[i][c];

    if (BuildRefined(path, prim, meshSchema, topology, recipe, time, mesh))
    {
        if (recipe.Displaces() && !mesh->normals.empty())
            HdUcrDisplacer(DisplacedSurface(*mesh), recipe.displacements, recipe.parts, false)
                .Apply(mesh->positions.data(), mesh->normals.data());
        return true;
    }

    HdMeshUtil util(&topology, path);
    VtVec3iArray triangles;
    VtIntArray primitiveParams;
    util.ComputeTriangleIndices(&triangles, &primitiveParams);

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
    const VtVec3fArray normals = ToVec3fArray(PrimvarValue(prim, HdTokens->normals, &interpolation, time));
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

    PrimvarsToWorking(prim, recipe.workingColorSpace, mesh);
    return true;
}

HdUcrCurvePrimvar CurvePrimvar(HdContainerDataSourceHandle const& prim, TfToken const& name, float time = 0.0f)
{
    HdUcrCurvePrimvar primvar;
    primvar.name = ucr::primvarNameId(name.GetString());
    if (!ToFloats(PrimvarValue(prim, name, &primvar.interpolation, time), &primvar.width, &primvar.values))
        primvar.values.clear();
    return primvar;
}

// The same for curves and points.
bool BuildCurvesOrPoints(TfToken const& type, HdContainerDataSourceHandle const& prim, float time,
                         std::string const& working, ucr::MeshArrays* mesh)
{
    const VtVec3fArray points = ToVec3fArray(PrimvarValue(prim, HdTokens->points, nullptr, time));
    HdUcrCurvePrimvar widths = CurvePrimvar(prim, HdTokens->widths, time);
    if (widths.values.empty())
    {
        widths.interpolation = HdPrimvarSchemaTokens->constant;
        widths.width = 1;
        widths.values = {1.0f};
    }
    std::vector<HdUcrCurvePrimvar> primvars;
    for (const TfToken& name : HdPrimvarsSchema::GetFromParent(prim).GetPrimvarNames())
        if (name != HdTokens->points && name != HdTokens->normals && name != HdTokens->widths)
            primvars.push_back(CurvePrimvar(prim, name));

    const bool built = type == HdPrimTypeTokens->points
                           ? HdUcrBuildPoints(points, widths, primvars, mesh)
                           : HdUcrBuildCurves(CurveTopology(prim), points, widths,
                                              CurvePrimvar(prim, HdTokens->normals, time), primvars, mesh);
    if (built)
        PrimvarsToWorking(prim, working, mesh);
    return built;
}

// What a prim is traced as, a mesh for each of its parts, null for those without a triangle. It reads
// nothing but the prim, so many are built at once.
std::vector<std::shared_ptr<const ucr::MeshDesc>> BuildGeometry(SdfPath const& path, HdSceneIndexPrim const& prim,
                                                                HdUcrShutter const& shutter, int keys,
                                                                MeshRecipe const& recipe)
{
    const auto build = [&](float time, ucr::MeshArrays* arrays) {
        return prim.primType == HdPrimTypeTokens->mesh ? BuildMesh(path, prim.dataSource, time, recipe, arrays)
                                                       : BuildCurvesOrPoints(prim.primType, prim.dataSource, time,
                                                                             recipe.workingColorSpace, arrays);
    };
    ucr::MeshArrays arrays;
    if (keys > 1)
    {
        // Its shape at every key, one after the other. One whose points are not the same ones at
        // all of them does not move.
        bool same = build(shutter.At(0, keys), &arrays);
        for (int k = 1; same && k < keys; ++k)
        {
            ucr::MeshArrays next;
            same = build(shutter.At(k, keys), &next) && next.positions.size() * size_t(k) == arrays.positions.size() &&
                   next.normals.size() * size_t(k) == arrays.normals.size() &&
                   next.controls.size() * size_t(k) == arrays.controls.size() && next.triangles == arrays.triangles &&
                   next.segments == arrays.segments && next.normalsPerCorner == arrays.normalsPerCorner;
            for (const auto values : {&ucr::MeshArrays::positions, &ucr::MeshArrays::normals, &ucr::MeshArrays::controls})
                if (same)
                    (arrays.*values).insert((arrays.*values).end(), (next.*values).begin(), (next.*values).end());
        }
        if (same)
            arrays.keys = uint32_t(keys);
        else
            arrays = ucr::MeshArrays();
    }
    if (arrays.keys < 2 && !build(0.0f, &arrays))
        return {};
    std::vector<ucr::MeshArrays> parts;
    if (recipe.parts)
        parts = HdUcrSplitMesh(arrays, *recipe.parts);
    else
        parts.push_back(std::move(arrays));
    std::vector<std::shared_ptr<const ucr::MeshDesc>> result;
    for (const ucr::MeshArrays& part : parts)
    {
        const bool empty = part.triangles.empty();
        result.push_back(empty ? nullptr : ucr::makeMesh(part));
        if (!empty && !result.back())
            TF_WARN("usdcc Render: no memory for %s", path.GetText());
    }
    return result;
}

// What is kept of a mesh that deforms, to make its next shape from its points alone: how it is cut and
// where its displacement goes, which are most of the work.
struct MeshDeformer
{
    std::shared_ptr<const ucr::MeshDesc> frame;
    std::shared_ptr<const HdUcrDicer> dicer;
    std::unique_ptr<HdUcrDisplacer> displacer;  // reads frame; null without displacement
};

// Null for meshes it does not do: those with parts, or normals of their own.
template <class Deformer>
std::shared_ptr<Deformer> MakeDeformer(SdfPath const& path, HdContainerDataSourceHandle const& prim,
                                       int keys, MeshRecipe const& recipe, const Deformer* before)
{
    HdMeshSchema schema = HdMeshSchema::GetFromParent(prim);
    if (!schema || !recipe.Dices() || recipe.parts)
        return nullptr;
    ucr::MeshArrays arrays;
    arrays.positions.resize(ToVec3fArray(PrimvarValue(prim, HdTokens->points)).size() * 3);
    if (HdBoolDataSourceHandle doubleSided = schema.GetDoubleSided())
        arrays.doubleSided = doubleSided->GetTypedValue(0.0f);
    auto deformer = std::make_shared<Deformer>();
    if (!BuildRefined(path, prim, schema, HdMeshTopology(schema), recipe, 0.0f, &arrays, &deformer->dicer, before ? before->dicer.get() : nullptr))
        return nullptr;
    arrays.positions.clear();
    arrays.keys = uint32_t(keys);
    deformer->frame = ucr::makeMesh(arrays);
    if (!deformer->frame)
        return nullptr;
    if (recipe.Displaces())
    {
        const ucr::MeshDesc& frame = *deformer->frame;
        deformer->displacer = std::make_unique<HdUcrDisplacer>(
            HdUcrDisplacer::Surface{deformer->dicer->PointCount(), frame.normalsPerCorner, frame.triangles, frame.faceIds,
                                    frame.primvars},
            recipe.displacements, nullptr, true);
    }
    return deformer;
}

// The mesh in the shape the prim has now. Null when its points are not those the deformer is of.
std::shared_ptr<const ucr::MeshDesc> DeformedMesh(MeshDeformer const& deformer, HdContainerDataSourceHandle const& prim,
                                                  HdUcrShutter const& shutter)
{
    const int keys = int(deformer.frame->keys);
    std::vector<VtVec3fArray> cages;
    for (int k = 0; k < keys; ++k)
    {
        cages.push_back(ToVec3fArray(PrimvarValue(prim, HdTokens->points, nullptr, keys > 1 ? shutter.At(k, keys) : 0.0f)));
        if (cages.back().size() != deformer.dicer->CagePointCount())
            return nullptr;
    }
    const size_t points = deformer.dicer->PointCount() * 3, corners = deformer.dicer->NormalCount() * 3;
    return ucr::makeShape(deformer.frame, points * size_t(keys), corners * size_t(keys), [&](float* positions, float* normals) {
        for (size_t k = 0; k < size_t(keys); ++k)
        {
            deformer.dicer->Evaluate(reinterpret_cast<const float*>(cages[k].cdata()), positions + k * points,
                                     normals + k * corners);
            if (deformer.displacer)
                deformer.displacer->Apply(positions + k * points, normals + k * corners);
        }
    });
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

// How many places in the scene's materials one takes: a composite's surfaces follow it.
size_t MaterialCount(UcrMaterialGpu const& material)
{
    return (material.flags & UCR_MATERIAL_COMPOSITE) != 0u
               ? 1 + size_t(material.slots[UCR_COMPOSITE_SLOT_COUNT])
               : 1;
}

// A string or file name a prim has in a primvar.
bool PrimvarString(HdContainerDataSourceHandle const& prim, std::string const& name, ucr::ParamValue* value)
{
    if (!prim || name.empty())
        return false;
    VtValue held = PrimvarValue(prim, TfToken(name));
    if (held.IsArrayValued())
    {
        if (held.GetArraySize() == 0)
            return false;
        if (held.IsHolding<VtArray<SdfAssetPath>>())
            held = VtValue(held.UncheckedGet<VtArray<SdfAssetPath>>()[0]);
        else if (held.IsHolding<VtStringArray>())
            held = VtValue(held.UncheckedGet<VtStringArray>()[0]);
        else if (held.IsHolding<VtTokenArray>())
            held = VtValue(held.UncheckedGet<VtTokenArray>()[0]);
    }
    *value = ToParam(held);
    return value->kind == ucr::ParamValue::Kind::String;
}

class SceneResources final : public ucr::MaterialResources
{
public:
    // For the primvars of a prim that hold strings; the names of those asked for go to strings.
    explicit SceneResources(std::vector<ucr::TextureDesc>* textures, HdContainerDataSourceHandle const& prim = nullptr,
                            std::set<std::string>* strings = nullptr)
        : _textures(textures)
        , _prim(prim)
        , _strings(strings)
    {
    }
    uint32_t textureId(const std::string& path, const std::string& colorSpace) override
    {
        return textureId(path, colorSpace, std::string());
    }
    // layout: of a dome's image (TextureDesc::layout).
    uint32_t textureId(const std::string& path, const std::string& colorSpace, const std::string& layout)
    {
        for (size_t i = 0; i < _textures->size(); ++i)
            if ((*_textures)[i].path == path && (*_textures)[i].colorSpace == colorSpace &&
                (*_textures)[i].layout == layout)
                return uint32_t(i);
        ucr::TextureDesc texture;
        texture.path = path;
        texture.colorSpace = colorSpace;
        texture.layout = layout;
        _textures->push_back(std::move(texture));
        return uint32_t(_textures->size() - 1);
    }
    uint32_t primvarId(const std::string& name) override { return ucr::primvarNameId(name); }
    bool primvarString(const std::string& name, ucr::ParamValue* value) override
    {
        if (_strings)
            _strings->insert(name);
        return PrimvarString(_prim, name, value);
    }

private:
    std::vector<ucr::TextureDesc>* _textures;
    HdContainerDataSourceHandle _prim;
    std::set<std::string>* _strings;
};

// The material a prim is bound to for the first of the purposes it has one for; else any it has.
// Empty without.
SdfPath BoundMaterial(HdContainerDataSourceHandle const& prim, TfTokenVector const& purposes)
{
    HdMaterialBindingsSchema bindings = HdMaterialBindingsSchema::GetFromParent(prim);
    const HdContainerDataSourceHandle container = bindings.GetContainer();
    if (!container)
        return SdfPath();
    const auto bound = [&](TfToken const& purpose) {
        HdMaterialBindingSchema binding(HdContainerDataSource::Cast(container->Get(purpose)));
        return binding ? TypedValue<SdfPath>(binding.GetPath(), SdfPath()) : SdfPath();
    };
    for (const TfToken& purpose : purposes)
        if (const SdfPath path = bound(purpose); !path.IsEmpty())
            return path;
    static const TfTokenVector any = {HdMaterialBindingsSchemaTokens->allPurpose, TfToken("full"), TfToken("preview")};
    for (const TfToken& purpose : any)
        if (const SdfPath path = bound(purpose); !path.IsEmpty())
            return path;
    return SdfPath();
}

// What the active render pass does to all of a prim.
bool PassFlag(HdContainerDataSourceHandle const& prim, TfToken const& name)
{
    const HdContainerDataSourceHandle pass =
        prim ? HdContainerDataSource::Cast(prim->Get(HdUcrRenderPassTokens->ucrRenderPass)) : nullptr;
    return pass && TypedValue<bool>(HdBoolDataSource::Cast(pass->Get(name)), false);
}

// And to the native instances of an instancer; empty for nothing.
std::vector<bool> PassInstanceFlags(HdContainerDataSourceHandle const& prim, TfToken const& name)
{
    const HdContainerDataSourceHandle pass =
        prim ? HdContainerDataSource::Cast(prim->Get(HdUcrRenderPassTokens->ucrRenderPass)) : nullptr;
    const VtArray<bool> flags =
        pass ? TypedValue<VtArray<bool>>(HdBoolArrayDataSource::Cast(pass->Get(name)), {}) : VtArray<bool>();
    return std::vector<bool>(flags.begin(), flags.end());
}

}  // namespace

struct HdUcrSceneObserver::Recipe : MeshRecipe
{
};

struct HdUcrSceneObserver::Deformer : MeshDeformer
{
};

struct HdUcrSceneObserver::Displacement : HdUcrDisplacement
{
    DataHash hash;
};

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
    _faceParts.clear();
    _dirty = true;
}

void HdUcrSceneObserver::_ClearPending()
{
    _dirty = false;
    _movedMeshes.clear();
    _deformedMeshes.clear();
    _movedInstancers.clear();
    _editedMaterials.clear();
    _lightsEdited = false;
    _volumesEdited = false;
    _toggledMeshes.clear();
}

void HdUcrSceneObserver::PrimsAdded(const HdSceneIndexBase&, const AddedPrimEntries& entries)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const AddedPrimEntry& entry : entries)
    {
        _meshCache.erase(entry.primPath);
        _bounds.erase(entry.primPath);
        // The prim may be a mesh, or a GeomSubset of one.
        _faceParts.erase(entry.primPath);
        _faceParts.erase(entry.primPath.GetParentPath());
    }
    _dirty = true;
}

void HdUcrSceneObserver::PrimsRemoved(const HdSceneIndexBase&, const RemovedPrimEntries& entries)
{
    std::lock_guard<std::mutex> lock(_mutex);
    for (const RemovedPrimEntry& entry : entries)
        for (auto it = _meshCache.begin(); it != _meshCache.end();)
            it = it->first.HasPrefix(entry.primPath) ? _meshCache.erase(it) : std::next(it);
    _bounds.clear();
    _faceParts.clear();
    _dirty = true;
}

void HdUcrSceneObserver::PrimsDirtied(const HdSceneIndexBase&, const DirtiedPrimEntries& entries)
{
    static const HdDataSourceLocatorSet geometryLocators = {
        HdMeshSchema::GetDefaultLocator(), HdBasisCurvesSchema::GetDefaultLocator(),
        HdPrimvarsSchema::GetDefaultLocator()};
    static const HdDataSourceLocator pointsLocator = HdPrimvarsSchema::GetDefaultLocator().Append(HdTokens->points);
    static const HdDataSourceLocator normalsLocator = HdPrimvarsSchema::GetDefaultLocator().Append(HdTokens->normals);
    static const HdDataSourceLocatorSet refineLocators = {HdLegacyDisplayStyleSchema::GetRefineLevelLocator()};
    static const HdDataSourceLocatorSet shownLocators = {HdVisibilitySchema::GetDefaultLocator(),
                                                         HdPurposeSchema::GetDefaultLocator()};
    // Everything else a mesh prim is read for, but its place.
    static const HdDataSourceLocatorSet otherMeshLocators = {
        HdMaterialBindingsSchema::GetDefaultLocator(), HdCategoriesSchema::GetDefaultLocator(),
        HdInstancedBySchema::GetDefaultLocator(), HdDataSourceLocator(HdUcrRenderPassTokens->ucrRenderPass),
        // A mesh that is a light: that it is one, and the light's inputs, which are a network of the prim's.
        HdLightSchema::GetDefaultLocator(), HdMaterialSchema::GetDefaultLocator()};
    static const HdDataSourceLocatorSet instancerLocators = {
        HdInstancerTopologySchema::GetDefaultLocator(), HdVisibilitySchema::GetDefaultLocator(),
        HdInstancedBySchema::GetDefaultLocator(), HdDataSourceLocator(HdUcrRenderPassTokens->ucrRenderPass)};
    static const HdDataSourceLocatorSet xformLocators = {HdXformSchema::GetDefaultLocator()};
    // What a mesh's parts are read from, of itself and of its GeomSubsets.
    static const HdDataSourceLocatorSet partLocators = {HdMeshSchema::GetDefaultLocator(),
                                                        HdMaterialBindingsSchema::GetDefaultLocator()};
    // OpenUSD 26.11 names the values of a subset edited on a stage without the schema they are in.
    static const HdDataSourceLocatorSet subsetLocators = {
        HdGeomSubsetSchema::GetDefaultLocator(), HdDataSourceLocator(HdGeomSubsetSchemaTokens->indices),
        HdDataSourceLocator(HdGeomSubsetSchemaTokens->type), HdMaterialBindingsSchema::GetDefaultLocator(),
        HdVisibilitySchema::GetDefaultLocator()};

    std::lock_guard<std::mutex> lock(_mutex);
    for (const DirtiedPrimEntry& entry : entries)
    {
        const bool geometry = entry.dirtyLocators.Intersects(geometryLocators);
        // Every prim's display style changes with the application's complexity.
        const bool refined = entry.dirtyLocators.Intersects(refineLocators);
        if (geometry || refined)
            _meshCache.erase(entry.primPath);
        if (geometry)
            _bounds.erase(entry.primPath);
        if (entry.dirtyLocators.Intersects(partLocators))
            _faceParts.erase(entry.primPath);
        if (entry.dirtyLocators.Intersects(subsetLocators) && _subsetPrims.count(entry.primPath))
        {
            _faceParts.erase(entry.primPath.GetParentPath());
            _dirty = true;
        }
        // Another collection of a light or its shadows. Of a native instance only the prim it was hears of it.
        if (std::any_of(entry.dirtyLocators.begin(), entry.dirtyLocators.end(), [](HdDataSourceLocator const& locator) {
                return locator.HasPrefix(HdCategoriesSchema::GetDefaultLocator());
            }))
            _dirty = true;
        if (_dirty)
            continue;
        if (_volumePrims.count(entry.primPath))
            _volumesEdited = true;
        // Prims the scene was not read from change nothing in it: cameras, render buffers,
        // selections, materials nothing is bound to.
        if (auto mesh = _meshPrims.find(entry.primPath); mesh != _meshPrims.end())
        {
            if (entry.dirtyLocators.Intersects(shownLocators))
                _toggledMeshes.insert(entry.primPath);
            // A mesh that only deforms changes nothing else in the scene.
            const bool deformed = geometry && !refined &&
                                  std::all_of(entry.dirtyLocators.begin(), entry.dirtyLocators.end(),
                                              [&](HdDataSourceLocator const& locator) {
                                                  return !geometryLocators.Intersects(locator) ||
                                                         locator.HasPrefix(pointsLocator) || locator.HasPrefix(normalsLocator);
                                              });
            if (refined || (geometry && !deformed) || entry.dirtyLocators.Intersects(otherMeshLocators))
            {
                _dirty = true;
                continue;
            }
            if (deformed)
                _deformedMeshes.insert(entry.primPath);
            if (entry.dirtyLocators.Intersects(xformLocators))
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
    _faceParts.clear();
    _dirty = true;
}

VtDictionary HdUcrSceneObserver::GetActiveRenderSettings()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _held ? _held->activeRenderSettings : _ReadActiveRenderSettings();
}

VtDictionary HdUcrSceneObserver::_ReadActiveRenderSettings() const
{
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

bool HdUcrSceneObserver::IsMotionBlurDisabled()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _held ? _held->motionBlurDisabled : _ReadMotionBlurDisabled();
}

bool HdUcrSceneObserver::_ReadMotionBlurDisabled() const
{
    if (!_sceneIndex)
        return false;
    HdPathDataSourceHandle active = HdSceneGlobalsSchema::GetFromSceneIndex(_sceneIndex).GetActiveRenderSettingsPrim();
    return active && TypedValue<bool>(HdRenderSettingsSchema::GetFromParent(
                                          _sceneIndex->GetPrim(active->GetTypedValue(0.0f)).dataSource)
                                          .GetDisableMotionBlur(),
                                      false);
}

bool HdUcrSceneObserver::IsDepthOfFieldDisabled()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _held ? _held->depthOfFieldDisabled : _ReadDepthOfFieldDisabled();
}

bool HdUcrSceneObserver::_ReadDepthOfFieldDisabled() const
{
    if (!_sceneIndex)
        return false;
    HdPathDataSourceHandle active = HdSceneGlobalsSchema::GetFromSceneIndex(_sceneIndex).GetActiveRenderSettingsPrim();
    return active && TypedValue<bool>(HdRenderSettingsSchema::GetFromParent(
                                          _sceneIndex->GetPrim(active->GetTypedValue(0.0f)).dataSource)
                                          .GetDisableDepthOfField(),
                                      false);
}

TfTokenVector HdUcrSceneObserver::_ReadMaterialPurposes() const
{
    // UsdRenderSettings' own default.
    TfTokenVector purposes = {TfToken("full"), HdMaterialBindingsSchemaTokens->allPurpose};
    if (!_sceneIndex)
        return purposes;
    HdPathDataSourceHandle active = HdSceneGlobalsSchema::GetFromSceneIndex(_sceneIndex).GetActiveRenderSettingsPrim();
    if (!active)
        return purposes;
    HdTokenArrayDataSourceHandle authored =
        HdRenderSettingsSchema::GetFromParent(_sceneIndex->GetPrim(active->GetTypedValue(0.0f)).dataSource)
            .GetMaterialBindingPurposes();
    if (!authored)
        return purposes;
    const VtArray<TfToken> list = authored->GetTypedValue(0.0f);
    return list.empty() ? purposes : TfTokenVector(list.begin(), list.end());
}

float HdUcrSceneObserver::GetCurrentFrame()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _held ? _held->currentFrame : _ReadCurrentFrame();
}

float HdUcrSceneObserver::_ReadCurrentFrame() const
{
    if (!_sceneIndex)
        return 0.0f;
    HdDoubleDataSourceHandle frame = HdSceneGlobalsSchema::GetFromSceneIndex(_sceneIndex).GetCurrentFrame();
    if (!frame)
        return 0.0f;
    const double v = frame->GetTypedValue(0.0f);
    return std::isfinite(v) ? float(v) : 0.0f;
}

std::string HdUcrSceneObserver::GetRenderingColorSpace()
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _held ? _held->renderingColorSpace : _ReadRenderingColorSpace();
}

std::string HdUcrSceneObserver::_ReadRenderingColorSpace() const
{
    if (!_sceneIndex)
        return {};
    HdPathDataSourceHandle active = HdSceneGlobalsSchema::GetFromSceneIndex(_sceneIndex).GetActiveRenderSettingsPrim();
    if (!active)
        return {};
    HdTokenDataSourceHandle cs =
        HdRenderSettingsSchema::GetFromParent(_sceneIndex->GetPrim(active->GetTypedValue(0.0f)).dataSource)
            .GetRenderingColorSpace();
    return cs ? cs->GetTypedValue(0.0f).GetString() : std::string();
}

std::vector<GfMatrix4d> HdUcrSceneObserver::GetCameraMotion(SdfPath const& camera, HdUcrShutter const& shutter)
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _held ? _held->cameraMotion : _ReadCameraMotion(camera, shutter);
}

std::vector<GfMatrix4d> HdUcrSceneObserver::_ReadCameraMotion(SdfPath const& camera,
                                                              HdUcrShutter const& sceneShutter) const
{
    if (!_sceneIndex || !sceneShutter.Moves())
        return {};
    const HdContainerDataSourceHandle prim = _sceneIndex->GetPrim(camera).dataSource;
    // A camera with a blur scale moves as anything else with one does.
    const HdUcrShutter shutter = PrimShutter(prim, sceneShutter);
    if (!shutter.Moves())
        return {};
    std::vector<float> times;
    AddSampleTimes(HdXformSchema::GetFromParent(prim).GetMatrix(), shutter, &times);
    int keys = KeyCount(times, shutter);
    if (keys < 2)
        return {};
    const GfMatrix4d fromFrame = PrimTransform(prim).GetInverse();
    for (;; keys = 2 * keys - 1)
    {
        std::vector<GfMatrix4d> motion;
        bool turns = false, moves = false;
        for (int k = 0; k < keys; ++k)
        {
            motion.push_back(fromFrame * PrimTransform(prim, shutter.At(k, keys)));
            turns = turns || (k > 0 && TurnsFar(motion[size_t(k) - 1], motion[size_t(k)]));
            moves = moves || motion[size_t(k)] != motion[0];
        }
        if (!moves)
            return {};
        if (!turns || 2 * keys - 1 > int(UCR_MAX_CAMERA_KEYS))
            return motion;
    }
}

std::shared_ptr<const ucr::SceneDesc> HdUcrSceneObserver::GetScene(HdRenderIndex* renderIndex, bool named,
                                                                   HdUcrShutter const& shutter, HdUcrView const& view,
                                                                   std::string const& workingColorSpace, bool live)
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (_held)
        return _scene;
    if (_live && !live && !_deforming.empty())
    {
        // How a mesh is cut in a final frame is not to depend on the frames shown before it.
        _deforming.clear();
        _meshCache.clear();
        _sharedMeshes.clear();
        _dirty = true;
    }
    _live = live;
    const TfToken resolvedCs = HdUcrResolveColorSpace(workingColorSpace);
    const std::string targetCs = resolvedCs.IsEmpty() ? std::string("lin_rec709_scene") : resolvedCs.GetString();
    if (targetCs != _workingColorSpace)
    {
        _workingColorSpace = targetCs;
        _dirty = true;
        // Geometry holds its primvars of colours in the rendering colour space.
        _meshCache.clear();
    }
    if (TfTokenVector purposes = _ReadMaterialPurposes(); purposes != _materialPurposes)
    {
        _materialPurposes = std::move(purposes);
        _faceParts.clear();
        _dirty = true;
    }
    if (_view != view)
    {
        _view = view;
        _viewChanged = true;
    }
    if (_shutter != shutter)
    {
        // Meshes that stay the same are found again by their hash.
        _shutter = shutter;
        _meshCache.clear();
        _dirty = true;
    }
    if (named != _named)
    {
        _named = named;
        _dirty = _dirty || named;  // names nobody asks for any more stay
    }
    for (auto it = _toggledMeshes.begin(); !_dirty && it != _toggledMeshes.end(); ++it)
        _dirty = PrimRenderable(_sceneIndex->GetPrim(*it).dataSource) != _meshPrims.at(*it).shown;
    const bool edited = !_movedMeshes.empty() || !_deformedMeshes.empty() || !_movedInstancers.empty() || !_editedMaterials.empty() ||
                        _lightsEdited || _volumesEdited;
    if (!_dirty && _scene && !edited && _viewChanged)
    {
        _dirty = _RefinesOtherwise();
        _viewChanged = false;
    }
    if (_dirty || !_scene || (edited && !_Patch(renderIndex)))
        _Rebuild(renderIndex);
    else if (edited && _view.edgePixels > 0.0f)
        _viewChanged = true;  // things may have come closer: looked at once nothing moves
    _ClearPending();
    return _scene;
}

void HdUcrSceneObserver::Hold(SdfPath const& camera, HdUcrShutter const& shutter)
{
    std::lock_guard<std::mutex> lock(_mutex);
    Held held;
    held.cameraMotion = _ReadCameraMotion(camera, shutter);
    held.motionBlurDisabled = _ReadMotionBlurDisabled();
    held.depthOfFieldDisabled = _ReadDepthOfFieldDisabled();
    held.currentFrame = _ReadCurrentFrame();
    held.renderingColorSpace = _ReadRenderingColorSpace();
    held.activeRenderSettings = _ReadActiveRenderSettings();
    _held = std::move(held);
}

void HdUcrSceneObserver::Follow()
{
    std::lock_guard<std::mutex> lock(_mutex);
    _held.reset();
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

bool HdUcrSceneObserver::_PatchMeshes(bool* emittersChanged)
{
    std::vector<std::pair<SdfPath, HdSceneIndexPrim>> prims;
    std::vector<size_t> toHash;
    // A normalized mesh light of another shape has another area, and so another radiance: read again.
    if (std::any_of(_deformedMeshes.begin(), _deformedMeshes.end(),
                    [&](SdfPath const& path) { return _normalizedLights.count(path) > 0; }))
        return false;
    for (const SdfPath& path : _deformedMeshes)
    {
        if (!_meshPrims.at(path).shown)
            continue;
        prims.emplace_back(path, _sceneIndex->GetPrim(path));
        if (prims.back().second.primType == HdPrimTypeTokens->mesh)
        {
            Recipe recipe = _Recipe(path, prims.back().second);
            const DataHash hash = recipe.Hash();
            _recipeKeys[path] = {hash.a, hash.b};
            if (recipe.Refines() || recipe.parts)
                _recipes.emplace(path, std::move(recipe));
        }
        toHash.push_back(toHash.size());
    }
    _ClearPlacements();
    _BuildMeshes(prims, toHash);

    // Each in the place of the one it was, which has to be this prim's alone.
    std::vector<uint32_t> users(_building->meshes.size(), 0);
    for (const ucr::InstanceDesc& instance : _building->instances)
        ++users[instance.mesh];
    bool placed = true;
    for (const auto& [path, prim] : prims)
    {
        const MeshPrim& meshPrim = _meshPrims.at(path);
        const MeshParts& meshes = _Mesh(path, prim);
        placed = placed && meshPrim.instanceCount > 0 && meshes.size() == meshPrim.partCount;
        for (uint32_t part = 0; placed && part < meshPrim.partCount; ++part)
        {
            const ucr::InstanceDesc& first = _building->instances[meshPrim.firstInstance + part * meshPrim.instanceCount];
            std::shared_ptr<const ucr::MeshDesc>& mesh = _building->meshes[first.mesh];
            if (mesh == meshes[part].mesh)
                continue;
            placed = users[first.mesh] == meshPrim.instanceCount &&
                     _meshIndices.emplace(meshes[part].mesh.get(), first.mesh).second;
            if (!placed)
                break;
            _meshIndices.erase(mesh.get());
            mesh = meshes[part].mesh;
            *emittersChanged =
                *emittersChanged || (_building->materials[first.material].flags & UCR_MATERIAL_EMISSIVE) != 0u;
        }
    }
    _geometryKeys.clear();
    _recipes.clear();
    _ForgetMeshes();
    return placed;
}

bool HdUcrSceneObserver::_Patch(HdRenderIndex* renderIndex)
{
    // Devices keep the scene they were given, so edits go to a copy.
    _building = std::make_shared<ucr::SceneDesc>(*_scene);
    const size_t textures = _building->textures.size();
    const size_t categories = _linkBits.size();
    const auto emissive = [](UcrMaterialGpu const& m) { return (m.flags & UCR_MATERIAL_EMISSIVE) != 0u; };
    bool emittersChanged = false;

    _ClearPlacements();
    // A normalized mesh light that is another size where it is now has another radiance: read again.
    for (const auto& [path, stretches] : _normalizedLights)
    {
        if (!_movedMeshes.count(path) && !_InstancerMoved(path, 0))
            continue;
        const std::vector<Placement>& placements = _Placements(path, 0);
        if (placements.size() != stretches.size())
            return false;
        for (size_t i = 0; i < placements.size(); ++i)
        {
            const std::array<double, 6> now = Stretch(placements[i].first);
            for (size_t k = 0; k < now.size(); ++k)
                if (std::abs(now[k] - stretches[i][k]) > 1e-6 * std::max(1.0, std::abs(stretches[i][k])))
                    return false;
        }
    }
    for (const SdfPath& path : _movedMeshes)
    {
        const MeshPrim& mesh = _meshPrims.at(path);
        const GfMatrix4d xform = PrimTransform(_sceneIndex->GetPrim(path).dataSource);
        const uint32_t count = mesh.partCount * mesh.instanceCount;
        for (uint32_t i = mesh.firstInstance; i < mesh.firstInstance + count; ++i)
        {
            ucr::InstanceDesc& inst = _building->instances[i];
            std::copy(xform.data(), xform.data() + 16, inst.objectToWorld);
            emittersChanged = emittersChanged || emissive(_building->materials[inst.material]);
        }
        for (uint32_t part = 0; part < mesh.partCount; ++part)
            _SetMotion(path, mesh.firstInstance + part * mesh.instanceCount, mesh.instanceCount);
    }

    if (!_deformedMeshes.empty() && !_PatchMeshes(&emittersChanged))
        return false;

    if (!_movedInstancers.empty())
    {
        // The colours and opacities of instances are materials, which are read with the scene.
        for (const SdfPath& path : _movedInstancers)
        {
            VtVec3fArray colors;
            std::vector<float> opacities;
            ReadInstanceDisplay(_sceneIndex->GetPrim(path).dataSource, _workingColorSpace, &colors, &opacities);
            const auto known = _instanceDisplays.find(path);
            if (known == _instanceDisplays.end() || known->second != InstanceDisplayHash(colors, opacities))
                return false;
        }
        _ClearPlacements();
        for (const auto& [path, mesh] : _meshPrims)
        {
            if (mesh.instanceCount == 0 || !_InstancerMoved(path, 0))
                continue;
            const std::vector<Placement>& placements = _Placements(path, 0);
            if (placements.size() != mesh.instanceCount)
                return false;
            for (uint32_t part = 0; part < mesh.partCount; ++part)
            {
                const uint32_t first = mesh.firstInstance + part * mesh.instanceCount;
                for (uint32_t i = 0; i < mesh.instanceCount; ++i)
                {
                    ucr::InstanceDesc& inst = _building->instances[first + i];
                    const double* m = placements[i].first.data();
                    std::copy(m, m + 16, inst.objectToWorld);
                    inst.instanceId = placements[i].second;
                    emittersChanged = emittersChanged || emissive(_building->materials[inst.material]);
                }
                _SetMotion(path, first, mesh.instanceCount);
            }
        }
    }
    _ClearPlacements();

    for (const SdfPath& path : _editedMaterials)
    {
        // What reads strings from primvars is a material for each value its prims have.
        const auto readsStrings = [&] {
            const auto strings = _materialStrings.find(path);
            return strings != _materialStrings.end() && !strings->second.empty();
        };
        if (readsStrings())
            return false;
        // Another displacement is another shape.
        if (const auto known = _displacements.find(path.GetString()); known != _displacements.end())
        {
            const std::shared_ptr<const Displacement> now = _ReadDisplacement(path, nullptr);
            const auto& before = known->second;
            if (bool(now) != bool(before) || (now && (now->hash.a != before->hash.a || now->hash.b != before->hash.b)))
                return false;
        }
        // Another priority among dielectrics is another one of its prims' instances.
        if (const auto known = _materialPriorities.find(path);
            known != _materialPriorities.end() && known->second != _ReadMaterialPriority(path))
            return false;
        const auto found = _materialIndices.find(path.GetString());
        std::vector<UcrMaterialGpu> materials;
        // One that had no network the compiler reads: its prims have materials of their own. So have
        // mesh lights, of every material.
        if (found == _materialIndices.end() || _lightMaterialPrims.count(path) ||
            !_CompileMaterial(path, nullptr, &materials) || readsStrings())
            return false;
        // What it was: one material, or a composite and its surfaces. Of another number, it has no place here.
        UcrMaterialGpu* const old = &_building->materials[found->second];
        const size_t count = MaterialCount(old[0]);
        if (materials.size() != count)
            return false;
        emittersChanged = emittersChanged || emissive(old[0]) || emissive(materials[0]);
        // The new programs, which are one after the other, go where the old ones were if they fit, else stay
        // at the end.
        auto& code = _building->materialCode;
        auto& constants = _building->materialConstants;
        const uint32_t codeAt = materials[0].codeOffset, constAt = materials[0].constOffset;
        size_t oldCode = 0;
        for (size_t i = 0; i < count; ++i)
            oldCode += old[i].codeCount;
        const size_t oldConstants = old[count - 1].constOffset - old[0].constOffset +
                                    ConstantCount(*_building, old[count - 1], constAt);
        if (code.size() - codeAt <= oldCode && constants.size() - constAt <= oldConstants)
        {
            std::copy(code.begin() + codeAt, code.end(), code.begin() + old[0].codeOffset);
            std::copy(constants.begin() + constAt, constants.end(), constants.begin() + old[0].constOffset);
            code.resize(codeAt);
            constants.resize(constAt);
            for (UcrMaterialGpu& m : materials)
            {
                m.codeOffset = m.codeOffset - codeAt + old[0].codeOffset;
                m.constOffset = m.constOffset - constAt + old[0].constOffset;
            }
        }
        std::copy(materials.begin(), materials.end(), old);
    }

    // Lights go with the instancers they are under.
    const bool lightsEdited =
        _lightsEdited || (!_movedInstancers.empty() &&
                          std::any_of(_lightPrims.begin(), _lightPrims.end(),
                                      [&](SdfPath const& path) { return _InstancerMoved(path, 0); }));
    if (lightsEdited)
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
    if (lightsEdited)
        _FinishLights();
    else if (emittersChanged)
        _BuildLightTree(_building.get());

    const bool volumes = _volumesEdited || (!_movedInstancers.empty() &&
                                            std::any_of(_volumePaths.begin(), _volumePaths.end(),
                                                        [&](SdfPath const& path) { return _InstancerMoved(path, 0); }));
    if (volumes)
    {
        _ReadVolumes(renderIndex);
        // While the timeline plays, fields that may change are dirty in every frame. An image of the
        // same volumes goes on.
        if (_movedMeshes.empty() && _deformedMeshes.empty() && _movedInstancers.empty() && _editedMaterials.empty() && !lightsEdited &&
            _building->volumes == _scene->volumes && _building->volumeInstances == _scene->volumeInstances)
        {
            _building.reset();
            return true;
        }
    }

    _building->version = ++_version;
    if (lightsEdited || volumes || !_editedMaterials.empty() || !_deformedMeshes.empty())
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
        const LightColors colors = ReadLightColors(path, prim.dataSource, _workingColorSpace);
        const GfVec3f emission = LightEmission(light, colors);
        // A dome for each place the prim is in, as for the lights below; each is turned as its instance is.
        const std::vector<Placement>& placements = _Placements(path, 0);
        if (placements.empty())
            return true;
        UcrLightGpu gpu{};
        gpu.type = UCR_LIGHT_DOME;
        gpu.flags = PassFlag(prim.dataSource, HdUcrRenderPassTokens->cameraHidden) ? UCR_LIGHT_CAMERA_HIDDEN : 0u;
        gpu.texture = UCR_LIGHT_NO_TEXTURE;
        for (int c = 0; c < 3; ++c)
            gpu.radiance[c] = emission[c];
        gpu.coneAngle = gpu.coneSmoothStart = float(M_PI);
        SetLightMultipliers(light, &gpu);
        SetLightShadows(light, colors, &gpu);
        gpu.power = Luminance(emission) * 4.0f * float(M_PI);
        const std::string path = LightTexturePath(light);
        if (!path.empty())
        {
            // The kernels read a lat-long. An image in another of UsdLux's formats is made into one when
            // it is loaded (HdUcrDomeAsLatLong), and one that says none is looked at then.
            TfToken format;
            const VtValue formatValue = SampledValue(light->Get(HdLightTokens->textureFormat));
            if (formatValue.IsHolding<TfToken>())
                format = formatValue.UncheckedGet<TfToken>();
            std::string layout;
            if (format.IsEmpty() || format == _tokens->automatic)
                layout = _tokens->automatic.GetString();
            else if (format == _tokens->mirroredBall || format == _tokens->angular ||
                     format == _tokens->cubeMapVerticalCross)
                layout = format.GetString();
            else if (format != _tokens->latlong)
                TF_WARN("usdcc Render: dome %s: texture format %s is not known, read as latlong", path.c_str(),
                        format.GetText());
            gpu.texture = SceneResources(&_building->textures).textureId(path, LightTextureSpace(colors), layout);
        }
        gpu.lightLinkMask = _LinkMask(light, HdTokens->lightLink);
        gpu.shadowLinkMask = _LinkMask(light, HdTokens->shadowLink);
        gpu.group = _LightGroup(light);
        // DomeLight_1's pole axis: UsdImaging gives the turn that brings the image's pole, +Y, to it. It is
        // of the dome itself, before the light's transform.
        GfMatrix4d pole(1.0);
        const VtValue offset = SampledValue(light->Get(HdLightTokens->domeOffset));
        if (offset.IsHolding<GfMatrix4d>())
            pole = offset.UncheckedGet<GfMatrix4d>();
        for (const Placement& placement : placements)
        {
            // The dome's frame: its rotation, without scale. The image's +Y is up in it.
            const GfMatrix4d frame = pole * placement.first;
            GfVec3d axisX = frame.TransformDir(GfVec3d(1.0, 0.0, 0.0));
            GfVec3d axisY = frame.TransformDir(GfVec3d(0.0, 1.0, 0.0));
            GfVec3d axisZ = frame.TransformDir(GfVec3d(0.0, 0.0, 1.0));
            if (axisX.Normalize() <= 0.0 || axisY.Normalize() <= 0.0 || axisZ.Normalize() <= 0.0)
                continue;
            for (int c = 0; c < 3; ++c)
            {
                gpu.axisU[c] = float(axisX[c]);
                gpu.axisV[c] = float(axisY[c]);
                gpu.normal[c] = float(axisZ[c]);
            }
            if (gpu.texture == UCR_LIGHT_NO_TEXTURE)
                for (int c = 0; c < 3; ++c)
                    _building->domeRadiance[c] += emission[c];
            _building->lights.push_back(gpu);
        }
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
        // A light for each place the prim is in: its own, or those of the instances it is part of,
        // of a point instancer or of native instancing. They share what the prim says and its profile.
        const std::vector<Placement>& placements = _Placements(path, 0);
        if (placements.empty())
            return true;
        const IesShape ies = ReadIes(light, &_building->lightData);
        // A rect light's texture: its image is read with the scene's others, and _FinishLights has
        // what it comes to.
        const std::string texture =
            prim.primType == HdPrimTypeTokens->rectLight ? LightTexturePath(light) : std::string();
        const LightColors colors = ReadLightColors(path, prim.dataSource, _workingColorSpace);
        // Of the first that gives light: one that gives none takes no link bit and names no group.
        uint32_t lightLinkMask = 0, shadowLinkMask = 0, group = 0;
        bool any = false;
        for (const Placement& placement : placements)
        {
            UcrLightGpu gpu{};
            if (!MakeLight(prim.primType, light, colors, placement.first, ies, &gpu))
                continue;
            if (!any)
            {
                lightLinkMask = _LinkMask(light, HdTokens->lightLink);
                shadowLinkMask = _LinkMask(light, HdTokens->shadowLink);
                group = _LightGroup(light);
                any = true;
            }
            gpu.lightLinkMask = lightLinkMask;
            gpu.shadowLinkMask = shadowLinkMask;
            gpu.group = group;
            if (!texture.empty())
            {
                gpu.texture = SceneResources(&_building->textures).textureId(texture, LightTextureSpace(colors));
                gpu.flags |= UCR_LIGHT_TEXTURED;
            }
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
        // A rect light's texture: one that cannot be read leaves the light its colour. Among other
        // lights it counts by what the texture leaves of it.
        if ((light.flags & UCR_LIGHT_TEXTURED) != 0u)
        {
            const ucr::TextureDesc& texture = _building->textures[light.texture];
            if (texture.image)
                light.power *= std::max(_TextureMean(texture.colorSpace + "|" + texture.path, texture.image), 1e-6f);
            else
                light.flags &= ~UCR_LIGHT_TEXTURED;
            continue;
        }
        if (light.type != UCR_LIGHT_DOME || light.texture == UCR_LIGHT_NO_TEXTURE)
            continue;
        const ucr::TextureDesc& texture = _building->textures[light.texture];
        if (!texture.image)
        {
            light.texture = UCR_LIGHT_NO_TEXTURE;
            continue;
        }
        const DomeMap& map =
            _DomeMap(texture.colorSpace + "|" + texture.layout + "|" + texture.path, texture.image);
        light.mapWidth = map.map.width;
        light.mapHeight = map.map.height;
        light.mapParts = map.map.parts;
        // Its importance against other lights: the irradiance of its mean radiance.
        light.power = float(M_PI) * map.meanLuminance *
                      Luminance(GfVec3f(light.radiance[0], light.radiance[1], light.radiance[2]));
        // The kernels read it in groups of four floats.
        _building->lightData.resize((_building->lightData.size() + 3) / 4 * 4);
        light.dataOffset = uint32_t(_building->lightData.size());
        _building->lightData.insert(_building->lightData.end(), map.map.data.begin(), map.map.data.end());
    }
    // Lights the render pass hides count as not there, as those it prunes do; hidden in the stage
    // they leave it dark.
    // A mesh that is a light is one as well, whatever it gives.
    const bool unlit = !_hasMeshLights && std::all_of(_lightPrims.begin(), _lightPrims.end(), [&](SdfPath const& path) {
        return PassFlag(_sceneIndex->GetPrim(path).dataSource, HdUcrRenderPassTokens->hidden);
    });
    if (unlit)
    {
        // The default lighting: a constant dome, also sampled as a light.
        UcrLightGpu gpu{};
        gpu.type = UCR_LIGHT_DOME;
        gpu.texture = UCR_LIGHT_NO_TEXTURE;
        gpu.axisU[0] = gpu.axisV[1] = gpu.normal[2] = 1.0f;
        gpu.coneAngle = gpu.coneSmoothStart = float(M_PI);
        gpu.diffuse = gpu.specular = 1.0f;
        for (int c = 0; c < 3; ++c)
            gpu.radiance[c] = kDefaultDomeRadiance;
        gpu.power = kDefaultDomeRadiance * 4.0f * float(M_PI);
        gpu.lightLinkMask = gpu.shadowLinkMask = UCR_LINK_ALL;
        _building->lights.push_back(gpu);
    }

    _BuildLightTree(_building.get());

    _building->domeIsDefault = unlit;
    if (_building->domeIsDefault)
        std::fill(_building->domeRadiance, _building->domeRadiance + 3, kDefaultDomeRadiance);
}

void HdUcrSceneObserver::_BuildMeshes(std::vector<std::pair<SdfPath, HdSceneIndexPrim>> const& prims,
                                      std::vector<size_t> const& toHash)
{
    const auto recipeOf = [&](SdfPath const& path) {
        const auto found = _recipes.find(path);
        return found == _recipes.end() ? _PlainRecipe() : found->second;
    };
    std::vector<GeometryKey> keys(toHash.size()), frames(toHash.size());
    std::vector<int> shapeKeys(toHash.size(), 1);
    WorkParallelForN(toHash.size(), [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k)
        {
            const auto& [path, prim] = prims[toHash[k]];
            DataHash frame;
            const DataHash hash = HashGeometry(prim.primType, prim.dataSource, PrimShutter(prim.dataSource, _shutter),
                                               recipeOf(path), &shapeKeys[k], &frame);
            keys[k] = {hash.a, hash.b};
            frames[k] = {frame.a, frame.b};
        }
    });
    for (size_t k = 0; k < toHash.size(); ++k)
        _geometryKeys.emplace(prims[toHash[k]].first, keys[k]);

    // The meshes nobody has yet, each once, in parallel too.
    std::vector<size_t> toBuild;  // of toHash
    std::unordered_set<GeometryKey, GeometryKey::Hash> building;
    for (size_t k = 0; k < toHash.size(); ++k)
    {
        if (_Shared(keys[k]).empty() && building.insert(keys[k]).second)
            toBuild.push_back(k);
    }
    std::vector<MeshParts> built(toBuild.size());
    std::vector<std::shared_ptr<Deformer>> deformers(toBuild.size());
    WorkParallelForN(toBuild.size(), [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
        {
            const auto& [path, prim] = prims[toHash[toBuild[i]]];
            const Recipe recipe = recipeOf(path);
            // One that has only been given other points, in a viewport: how it was cut will do again, and
            // from the second time on that is kept.
            const auto before = _deforming.find(path);
            if (_live && before != _deforming.end() && before->second.frame == frames[toBuild[i]])
            {
                deformers[i] = before->second.deformer;
                if (!deformers[i] || int(deformers[i]->frame->keys) != shapeKeys[toBuild[i]] ||
                    !deformers[i]->dicer->Fits(ToVec3fArray(PrimvarValue(prim.dataSource, HdTokens->points))))
                    deformers[i] = MakeDeformer(path, prim.dataSource, shapeKeys[toBuild[i]], recipe, deformers[i].get());
                if (deformers[i])
                    if (auto mesh = DeformedMesh(*deformers[i], prim.dataSource, PrimShutter(prim.dataSource, _shutter)))
                    {
                        built[i].push_back({0u, std::move(mesh)});
                        continue;
                    }
                deformers[i].reset();
            }
            const auto meshes =
                BuildGeometry(path, prim, PrimShutter(prim.dataSource, _shutter), shapeKeys[toBuild[i]], recipe);
            for (size_t part = 0; part < meshes.size(); ++part)
                if (meshes[part] && meshes[part]->triangleCount() > 0)
                    built[i].push_back({uint32_t(part), meshes[part]});
        }
    }, 1);
    for (size_t i = 0; i < toBuild.size(); ++i)
    {
        _Share(keys[toBuild[i]], built[i]);
        const SdfPath& path = prims[toHash[toBuild[i]]].first;
        if (const Recipe recipe = recipeOf(path); _live && recipe.Dices() && !recipe.parts)
            _deforming[path] = {frames[toBuild[i]], std::move(deformers[i])};
        else
            _deforming.erase(path);
    }
    // Only weakly held by what is shared, so prims get theirs now.
    for (size_t k = 0; k < toHash.size(); ++k)
        if (MeshParts meshes = _Shared(keys[k]); !meshes.empty())
            _meshCache[prims[toHash[k]].first] = std::move(meshes);
}

void HdUcrSceneObserver::_Rebuild(HdRenderIndex* renderIndex)
{
    _building = std::make_shared<ucr::SceneDesc>();
    _ClearPlacements();
    _assetNames.clear();
    _materialIndices.clear();
    _materialPriorities.clear();
    _meshIndices.clear();
    _building->version = ++_version;
    _building->shadingVersion = ++_shadingVersion;
    _meshPrims.clear();
    _instancerPrims.clear();
    _instancedBy.clear();
    _instanceDisplays.clear();
    _lightMaterialPrims.clear();
    _normalizedLights.clear();
    _hasMeshLights = false;
    _materialPrims.clear();
    _volumePaths.clear();
    _volumePrims.clear();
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
    std::vector<bool> cameraHidden;                    // too

    // The hashes of the meshes to read, in parallel: reading the arrays is most of the work, and
    // copies of a mesh already read need no more than that.
    std::vector<std::pair<SdfPath, HdSceneIndexPrim>> prims;
    std::vector<size_t> toHash;
    std::unordered_map<SdfPath, std::vector<HdSceneIndexPrim>, SdfPath::Hash> subsets;  // of each prim
    _subsetPrims.clear();
    for (const SdfPath& path : HdSceneIndexPrimView(_sceneIndex))
    {
        HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
        if (!prim.dataSource)
            continue;
        if (prim.primType == HdPrimTypeTokens->geomSubset)
        {
            _subsetPrims.insert(path);
            subsets[path.GetParentPath()].push_back(std::move(prim));
            continue;
        }
        prims.emplace_back(path, std::move(prim));
    }
    // Which faces have which material, for the meshes with subsets that are not known yet.
    std::vector<size_t> toPart;  // of prims
    for (size_t i = 0; i < prims.size(); ++i)
        if (prims[i].second.primType == HdPrimTypeTokens->mesh && PrimRenderable(prims[i].second.dataSource) &&
            subsets.count(prims[i].first) && !_faceParts.count(prims[i].first))
            toPart.push_back(i);
    std::vector<std::shared_ptr<const HdUcrFaceParts>> faceParts(toPart.size());
    WorkParallelForN(toPart.size(), [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k)
        {
            const auto& [path, prim] = prims[toPart[k]];
            faceParts[k] = _ReadFaceParts(prim, subsets.at(path));
        }
    });
    for (size_t k = 0; k < toPart.size(); ++k)
        _faceParts.emplace(prims[toPart[k]].first, std::move(faceParts[k]));

    // How fine each mesh is to be and what displaces it; one for which that changed is read again.
    _displacements.clear();
    _materialStrings.clear();
    size_t displaced = 0;
    for (const auto& [path, prim] : prims)
        if (prim.primType == HdPrimTypeTokens->mesh && PrimRenderable(prim.dataSource))
        {
            bool any = false;
            for (const SdfPath& material : _PartMaterials(path, prim))
                any = _DisplacementOf(material, prim.dataSource) || any;
            displaced += any ? 1 : 0;
        }
    // Without a size on screen displaced meshes share out a number of triangles, in powers of two
    // so that one more seldom changes the others.
    _displacedTriangles = kMostDisplacedTriangles;
    while (displaced * _displacedTriangles > kAllDisplacedTriangles && _displacedTriangles > kLeastDisplacedTriangles)
        _displacedTriangles /= 2;
    _recipes.clear();
    std::unordered_map<SdfPath, GeometryKey, SdfPath::Hash> recipeKeys;
    for (size_t i = 0; i < prims.size(); ++i)
    {
        const auto& [path, prim] = prims[i];
        if (!IsGeometry(prim.primType) || !PrimRenderable(prim.dataSource))
            continue;
        if (prim.primType == HdPrimTypeTokens->mesh)
        {
            Recipe recipe = _Recipe(path, prim);
            const DataHash hash = recipe.Hash();
            const GeometryKey key{hash.a, hash.b};
            const auto old = _recipeKeys.find(path);
            if (old == _recipeKeys.end() || !(old->second == key))
                _meshCache.erase(path);
            recipeKeys.emplace(path, key);
            if (recipe.Refines() || recipe.parts)
                _recipes.emplace(path, std::move(recipe));
        }
        if (!_meshCache.count(path))
            toHash.push_back(i);
    }
    _recipeKeys = std::move(recipeKeys);
    _viewChanged = false;
    _BuildMeshes(prims, toHash);

    for (const auto& [path, prim] : prims)
    {
        if (_ReadLight(path, prim))
        {
            _lightPrims.push_back(path);
            continue;
        }
        if (prim.primType == HdPrimTypeTokens->volume)
            _volumePaths.push_back(path);
        if (!IsGeometry(prim.primType))
            continue;
        MeshPrim& meshPrim = _meshPrims[path];
        meshPrim.shown = PrimRenderable(prim.dataSource);
        if (!meshPrim.shown)
            continue;

        const MeshParts& meshes = _Mesh(path, prim);
        if (meshes.empty())
            continue;

        const std::vector<Placement>& placements = _Placements(path, 0);
        if (placements.empty())
            continue;

        int32_t primId = -1;
        if (renderIndex)
            if (HdRprim const* rprim = renderIndex->GetRprim(path))
                primId = rprim->GetPrimId();
        const VtArray<TfToken> categories = CategoryNames(HdCategoriesSchema::GetFromParent(prim.dataSource));
        int32_t primPriority = 0;
        const bool primRanked = PrimPriority(prim.dataSource, &primPriority);

        meshPrim.firstInstance = uint32_t(_building->instances.size());
        meshPrim.instanceCount = uint32_t(placements.size());
        meshPrim.partCount = uint32_t(meshes.size());
        meshPrim.instanced = placements.size() != 1 || placements[0].second != -1;
        const std::string asset = _named ? _AssetName(path) : std::string();
        const std::vector<SdfPath> materials = _PartMaterials(path, prim);
        // A mesh that is a light: what it emits is in its instances' materials. Normalized, its radiance is
        // over the area of all its parts where the instance is, the same for instances of one size.
        const MeshLight meshLight = ReadMeshLight(path, prim.dataSource, _workingColorSpace);
        _hasMeshLights = _hasMeshLights || meshLight.light.on;
        std::vector<GfVec3f> radiances(meshLight.light.on ? placements.size() : 0, meshLight.light.radiance);
        if (meshLight.light.on && meshLight.normalize)
        {
            std::map<std::array<double, 6>, double> areas;  // by how the instance stretches the mesh
            std::vector<std::array<double, 6>>& stretches = _normalizedLights[path];
            for (size_t i = 0; i < placements.size(); ++i)
            {
                const std::array<double, 6> stretch = Stretch(placements[i].first);
                stretches.push_back(stretch);
                auto known = areas.find(stretch);
                if (known == areas.end())
                {
                    double area = 0.0;
                    for (const auto& [part, mesh] : meshes)
                        area += MeshArea(*mesh, placements[i].first);
                    known = areas.emplace(stretch, area).first;
                }
                if (known->second > 0.0)
                    radiances[i] /= float(known->second);
            }
        }
        for (const auto& [part, mesh] : meshes)
        {
            const auto [found, added] = _meshIndices.emplace(mesh.get(), uint32_t(_building->meshes.size()));
            if (added)
                _building->meshes.push_back(mesh);
            const uint32_t meshIndex = found->second;
            const SdfPath& materialPath = materials[part];
            // A light's material is made for each radiance below, from the prim's own or the display one.
            bool displayed = meshLight.light.on;
            const uint32_t material = meshLight.light.on ? 0u : _Material(materialPath, prim.dataSource, &displayed);
            // What the prim says of its colour and opacity goes before what is said for its instances.
            const HdUcrDisplayStyle own =
                displayed ? ReadDisplayStyle(prim.dataSource, _workingColorSpace) : HdUcrDisplayStyle();
            size_t placed = 0;
            // A material the compiler cannot read still names its prims.
            const uint32_t materialId =
                _named && !materialPath.IsEmpty()
                    ? _CryptoId(1, _OriginPath(materialPath, _sceneIndex->GetPrim(materialPath).dataSource, SdfPath())
                                       .GetString())
                    : 0u;
            int32_t priority = primPriority;
            const bool ranked = primRanked || _MaterialPriority(materialPath, &priority);
            const uint32_t first = uint32_t(_building->instances.size());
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
                const bool color = placement.display.hasColor && !own.hasColor;
                const bool opacity = placement.display.hasOpacity && !own.hasOpacity;
                HdUcrDisplayStyle style = own;
                if (color)
                    style.color = placement.display.color;
                if (opacity)
                    style.opacity = placement.display.opacity;
                if (meshLight.light.on)
                {
                    HdUcrSurfaceLight light = meshLight.light;
                    light.radiance = radiances[placed];
                    inst.material = _LightMaterial(materialPath, prim.dataSource, style, light);
                }
                else if (displayed && (color || opacity))
                    inst.material = _DisplayMaterial(style);
                ++placed;
                inst.primId = primId;
                inst.instanceId = placement.second;
                const double* m = placement.first.data();
                std::copy(m, m + 16, inst.objectToWorld);
                inst.matte = placement.matte;
                inst.ranked = ranked;
                inst.priority = priority;
                _building->instances.push_back(inst);
                cameraHidden.push_back(placement.cameraHidden);
                _building->hidesFromCamera = _building->hidesFromCamera || placement.cameraHidden;
                instanceCategories.push_back(placement.second == -1 ? categories : placement.categories);
            }
            _SetMotion(path, first, meshPrim.instanceCount);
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
    _ReadVolumes(renderIndex);
    // What the camera does not see gives up the bit its rays look for. For the other rays it needs
    // one: the first that no collection has.
    const uint32_t hiddenBit = 1u << std::min<size_t>(_linkBits.size() + 1, 31);
    for (size_t i = 0; i < _building->instances.size(); ++i)
        if (cameraHidden[i])
            _building->instances[i].linkMask = (_building->instances[i].linkMask & ~UCR_LINK_EVERYONE) | hiddenBit;

    _LoadTextures(&_building->textures);

    _FinishLights();
    if (_building->materials.empty())
        _building->materials.push_back(ucr::defaultMaterial());
    _geometryKeys.clear();
    _recipes.clear();
    for (auto it = _deforming.begin(); it != _deforming.end();)
        it = _meshPrims.count(it->first) ? std::next(it) : _deforming.erase(it);
    _ForgetMeshes();

    if (verbose)
        TF_STATUS("usdcc Render: scene %llu: %zu meshes, %zu instances (%zu with a priority among dielectrics), "
                  "%zu materials, %zu lights, %zu emitters in the light tree, dome (%g, %g, %g)",
                  (unsigned long long)_building->version, _building->meshes.size(), _building->instances.size(),
                  size_t(std::count_if(_building->instances.begin(), _building->instances.end(),
                                       [](const ucr::InstanceDesc& inst) { return inst.ranked; })),
                  _building->materials.size(), _building->lights.size(), _building->emitters.size(),
                  _building->domeRadiance[0], _building->domeRadiance[1], _building->domeRadiance[2]);
    _ClearPlacements();
    _rebuiltCodeSize = _building->materialCode.size();
    _scene = std::move(_building);
}

std::vector<int> HdUcrSceneObserver::_UdimTiles(std::string const& path, size_t udim)
{
    // Looking for a hundred files takes time in every frame that is played. A folder's time changes with
    // the files it has; not trusted while it is recent, as some file systems count in seconds.
    std::error_code error;
    std::filesystem::file_time_type changed;
    const size_t folder = path.find_last_of("/\\");
    bool settled = folder != std::string::npos && folder < udim;
    if (settled)
    {
        changed = std::filesystem::last_write_time(std::filesystem::path(path.substr(0, folder + 1)), error);
        settled = !error && std::filesystem::file_time_type::clock::now() - changed > std::chrono::seconds(5);
    }
    const auto known = _udimTiles.find(path);
    if (settled && known != _udimTiles.end() && known->second.first == changed)
        return known->second.second;
    std::vector<int> tiles;
    for (int tile = 0; tile < 100; ++tile)
    {
        std::string file = path;
        file.replace(udim, 6, std::to_string(1001 + tile));
        if (TfIsFile(file))
            tiles.push_back(tile);
    }
    if (settled)
        _udimTiles[path] = {changed, tiles};
    else
        _udimTiles.erase(path);
    return tiles;
}

void HdUcrSceneObserver::_LoadTextures(std::vector<ucr::TextureDesc>* list)
{
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    std::vector<ucr::TextureDesc>& textures = *list;
    // A UDIM set (<UDIM> in its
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
    for (size_t i = 0; i < textures.size(); ++i)
    {
        const ucr::TextureDesc& texture = textures[i];
        const size_t udim = texture.path.find("<UDIM>");
        if (udim == std::string::npos)
        {
            files.push_back({i, -1, texture.path, nullptr, {}});
            continue;
        }
        for (const int tile : _UdimTiles(texture.path, udim))
        {
            std::string path = texture.path;
            path.replace(udim, 6, std::to_string(1001 + tile));
            files.push_back({i, tile, path, nullptr, {}});
        }
    }
    // A dome's image in another layout than a lat-long is another image of the same file.
    const auto cacheKey = [&](FileToLoad const& file) {
        const ucr::TextureDesc& texture = textures[file.texture];
        return _workingColorSpace + "|" + texture.colorSpace + "|" + texture.layout + "|" + file.path;
    };
    std::vector<size_t> toLoad;
    for (size_t k = 0; k < files.size(); ++k)
    {
        auto cached = _textureCache.find(cacheKey(files[k]));
        if (cached != _textureCache.end())
            files[k].image = cached->second;
        else
            toLoad.push_back(k);
    }
    WorkParallelForN(toLoad.size(), [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k)
        {
            FileToLoad& file = files[toLoad[k]];
            file.image =
                HdUcrLoadTexture(file.path, textures[file.texture].colorSpace, &file.error, _workingColorSpace);
            if (file.image && !textures[file.texture].layout.empty())
                file.image = HdUcrDomeAsLatLong(file.image, textures[file.texture].layout);
            if (file.image)
                file.image->prepareMipChain();
        }
    });
    for (size_t k : toLoad)
    {
        const FileToLoad& file = files[k];
        const std::string& colorSpace = textures[file.texture].colorSpace;
        _textureCache[cacheKey(file)] = file.image;
        if (!file.image)
            TF_WARN("usdcc Render: texture %s: %s", file.path.c_str(), file.error.c_str());
        else if (verbose)
            TF_STATUS("usdcc Render: texture %s (%s): %dx%d", file.path.c_str(), colorSpace.c_str(),
                      file.image->width, file.image->height);
    }
    for (const FileToLoad& file : files)
    {
        ucr::TextureDesc& texture = textures[file.texture];
        if (file.tile < 0)
            texture.image = file.image;
        else if (file.image)
            texture.tiles.push_back({file.tile, file.image});
    }
    for (const ucr::TextureDesc& texture : textures)
        if (texture.path.find("<UDIM>") != std::string::npos && texture.tiles.empty())
            TF_WARN("usdcc Render: texture %s: no UDIM tiles found", texture.path.c_str());
}

std::string HdUcrSceneObserver::_StringsKey(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim) const
{
    std::string key;
    if (const auto strings = _materialStrings.find(materialPath); strings != _materialStrings.end())
        for (const std::string& name : strings->second)
        {
            ucr::ParamValue value;
            const bool has = PrimvarString(prim, name, &value);
            key += TfStringPrintf(" %s%s%zu:%s", name.c_str(), has ? "=" : "!", value.string.size(), value.string.c_str());
        }
    return key;
}

std::shared_ptr<const HdUcrSceneObserver::Displacement>
HdUcrSceneObserver::_DisplacementOf(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim)
{
    if (materialPath.IsEmpty())
        return nullptr;
    const std::string name = materialPath.GetString();
    if (const auto found = _displacements.find(name + _StringsKey(materialPath, prim)); found != _displacements.end())
        return found->second;
    const std::shared_ptr<const Displacement> read = _ReadDisplacement(materialPath, prim);
    // Which strings it reads is known now that it is read.
    return _displacements[name + _StringsKey(materialPath, prim)] = read;
}

std::shared_ptr<const HdUcrSceneObserver::Displacement>
HdUcrSceneObserver::_ReadDisplacement(SdfPath const& materialPath, HdContainerDataSourceHandle const& meshPrim)
{
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(materialPath);
    if (!prim.dataSource)
        return nullptr;
    HdMaterialNetworkSchema network =
        HdMaterialSchema::GetFromParent(prim.dataSource).GetMaterialNetwork(TfTokenVector{_tokens->mtlx});
    HdContainerDataSourceHandle container = network.GetContainer();
    if (!container)
        return nullptr;
    ucr::NetworkDesc desc;
    HdDataSourceMaterialNetworkInterface interface(materialPath, container, prim.dataSource);
    if (!ReadNetwork(interface, HdMaterialTerminalTokens->displacement, &desc, _workingColorSpace))
        return nullptr;
    auto result = std::make_shared<Displacement>();
    SceneResources resources(&result->textures, meshPrim, &_materialStrings[materialPath]);
    const bool moves = Compiler().compileDisplacement(desc, resources, &result->program);
    for (const std::string& warning : result->program.warnings)
        TF_WARN("usdcc Render: %s: %s", materialPath.GetText(), warning.c_str());
    if (!moves)
        return nullptr;
    _LoadTextures(&result->textures);
    const ucr::CompiledMaterial& program = result->program;
    result->hash.Add(program.code.data(), program.code.size() * sizeof(UcrInstr));
    result->hash.Add(program.constants.data(), program.constants.size() * sizeof(float));
    result->hash.Add(program.slots, sizeof(program.slots));
    for (const ucr::TextureDesc& texture : result->textures)
        for (const std::string* text : {&texture.path, &texture.colorSpace})
            result->hash.Add(text->data(), text->size());
    return result;
}

void HdUcrSceneObserver::_ReadVolumes(HdRenderIndex* renderIndex)
{
    _building->volumes.clear();
    _building->volumeInstances.clear();
    _volumePrims.clear();
    for (const SdfPath& path : _volumePaths)
        _ReadVolume(renderIndex, path, _sceneIndex->GetPrim(path));
    // Volumes nobody reads any more go.
    for (auto it = _volumes.begin(); it != _volumes.end();)
        it = it->second && std::find(_building->volumes.begin(), _building->volumes.end(), it->second) ==
                               _building->volumes.end()
                 ? _volumes.erase(it)
                 : std::next(it);
}

void HdUcrSceneObserver::_ReadVolume(HdRenderIndex* renderIndex, SdfPath const& path, HdSceneIndexPrim const& prim)
{
    _volumePrims.insert(path);
    if (!PrimRenderable(prim.dataSource))
        return;
    const GfMatrix4d fromWorld = PrimTransform(prim.dataSource).GetInverse();
    HdVolumeFieldBindingSchema bindings = HdVolumeFieldBindingSchema::GetFromParent(prim.dataSource);
    std::vector<HdUcrVolumeField> fields;
    std::string density;  // what stands for it without a material
    for (const TfToken& name : bindings.GetVolumeFieldBindingNames())
    {
        const SdfPath fieldPath = TypedValue<SdfPath>(bindings.GetVolumeFieldBinding(name), SdfPath());
        if (fieldPath.IsEmpty())
            continue;
        _volumePrims.insert(fieldPath);
        const HdSceneIndexPrim fieldPrim = _sceneIndex->GetPrim(fieldPath);
        if (!fieldPrim.dataSource)
            continue;
        HdVolumeFieldSchema schema = HdVolumeFieldSchema::GetFromParent(fieldPrim.dataSource);
        const SdfAssetPath file = TypedValue<SdfAssetPath>(schema.GetFilePath(), SdfAssetPath());
        HdUcrVolumeField field;
        field.name = ucr::primvarNameId(name.GetString());
        field.path = file.GetResolvedPath().empty() ? file.GetAssetPath() : file.GetResolvedPath();
        field.gridName = TypedValue<TfToken>(schema.GetFieldName(), name).GetString();
        field.gridIndex = TypedValue<int>(schema.GetFieldIndex(), 0);
        if (HdXformSchema::GetFromParent(fieldPrim.dataSource))
            field.toVolume = PrimTransform(fieldPrim.dataSource) * fromWorld;
        if (field.path.empty())
            continue;
        if (density.empty() || name == "density")
            density = name.GetString();
        fields.push_back(std::move(field));
    }
    if (fields.empty())
        return;

    // The material's medium; else the density as it is, in the prim's colour.
    ucr::CompiledMaterial program;
    bool compiled = false;
    const SdfPath materialPath = BoundMaterial(prim.dataSource, _materialPurposes);
    std::vector<ucr::TextureDesc> textures;
    SceneResources resources(&textures, prim.dataSource);
    if (!materialPath.IsEmpty())
    {
        _volumePrims.insert(materialPath);
        const HdSceneIndexPrim material = _sceneIndex->GetPrim(materialPath);
        if (material.dataSource)
        {
            HdMaterialNetworkSchema network =
                HdMaterialSchema::GetFromParent(material.dataSource).GetMaterialNetwork(TfTokenVector{_tokens->mtlx});
            ucr::NetworkDesc desc;
            if (HdContainerDataSourceHandle container = network.GetContainer())
            {
                HdDataSourceMaterialNetworkInterface interface(materialPath, container, material.dataSource);
                compiled = ReadNetwork(interface, HdMaterialTerminalTokens->volume, &desc, _workingColorSpace) &&
                           Compiler().compileVolume(desc, resources, &program);
            }
            for (const std::string& warning : program.warnings)
                TF_WARN("usdcc Render: %s: %s", materialPath.GetText(), warning.c_str());
        }
    }
    if (!compiled)
    {
        GfVec3f color(0.8f);
        if (ToColor(PrimvarValue(prim.dataSource, _tokens->displayColor), &color))
            DisplayColorsToWorking(prim.dataSource, _workingColorSpace, &color, 1);
        ucr::NetworkDesc desc;
        desc.volumeNode = "volume";
        const auto floats = [](std::vector<float> values) {
            ucr::NetworkInput input;
            input.value.kind = ucr::ParamValue::Kind::Floats;
            input.value.floats = std::move(values);
            return input;
        };
        const auto from = [](const char* node) {
            ucr::NetworkInput input;
            input.upstreamNode = node;
            input.upstreamOutput = "out";
            return input;
        };
        ucr::NetworkInput field;
        field.value.kind = ucr::ParamValue::Kind::String;
        field.value.string = density;
        desc.nodes["density"] = {"ND_geompropvalue_float", {{"geomprop", field}}};
        desc.nodes["vdf"] = {"ND_anisotropic_vdf",
                             {{"absorption", floats({1.0f - color[0], 1.0f - color[1], 1.0f - color[2]})},
                              {"scattering", floats({color[0], color[1], color[2]})}}};
        desc.nodes["medium"] = {"ND_multiply_vdfF", {{"in1", from("vdf")}, {"in2", from("density")}}};
        desc.nodes["volume"] = {"ND_volume", {{"vdf", from("medium")}}};
        if (!Compiler().compileVolume(desc, resources, &program))
        {
            for (const std::string& warning : program.warnings)
                TF_WARN("usdcc Render: %s: %s", path.GetText(), warning.c_str());
            return;
        }
    }

    DataHash hash;
    hash.Add(program.code.data(), program.code.size() * sizeof(UcrInstr));
    hash.Add(program.constants.data(), program.constants.size() * sizeof(float));
    hash.Add(program.slots, sizeof(program.slots));
    for (HdUcrVolumeField const& field : fields)
    {
        hash.Add(&field.name, sizeof(field.name));
        hash.Add(field.path.data(), field.path.size());
        hash.Add(field.gridName.data(), field.gridName.size());
        hash.Add(field.gridIndex);
        hash.Add(field.toVolume.data(), 16 * sizeof(double));
    }
    const GeometryKey key{hash.a, hash.b};
    auto known = _volumes.find(key);
    if (known == _volumes.end())
    {
        static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
        std::string why;
        known = _volumes.emplace(key, HdUcrBuildVolume(fields, program, &why)).first;
        if (!why.empty())
            TF_WARN("usdcc Render: volume %s: %s", path.GetText(), why.c_str());
        if (const auto& volume = known->second; volume && verbose)
            TF_STATUS("usdcc Render: volume %s: %u x %u x %u bricks, %zu filled, %u channels, %zu KB", path.GetText(),
                      volume->bricks[0], volume->bricks[1], volume->bricks[2], volume->brickCount, volume->channels(),
                      volume->blockSize >> 10);
    }
    if (!known->second)
        return;
    auto& volumes = _building->volumes;
    const auto at = std::find(volumes.begin(), volumes.end(), known->second);
    const uint32_t index = uint32_t(at - volumes.begin());
    if (at == volumes.end())
        volumes.push_back(known->second);
    int32_t primId = -1;
    if (renderIndex)
        if (HdRprim const* rprim = renderIndex->GetRprim(path))
            primId = rprim->GetPrimId();
    uint32_t linkMask = UCR_LINK_EVERYONE;
    if (HdCategoriesSchema schema = HdCategoriesSchema::GetFromParent(prim.dataSource); schema && !_linkBits.empty())
        for (const TfToken& category : schema.GetIncludedCategoryNames())
            if (const auto found = _linkBits.find(category); found != _linkBits.end())
                linkMask |= found->second;
    for (const Placement& placement : _Placements(path, 0))
    {
        ucr::VolumeInstanceDesc inst;
        inst.volume = index;
        std::copy_n(placement.first.data(), 16, inst.volumeToWorld);
        inst.primId = primId;
        inst.instanceId = placement.second;
        // For volumes any bit will do: they are in no acceleration structure, and shadow rays of all
        // lights meet them.
        inst.linkMask = placement.cameraHidden ? (linkMask & ~UCR_LINK_EVERYONE) | 0x80000000u : linkMask;
        inst.matte = placement.matte;
        _building->hidesFromCamera = _building->hidesFromCamera || placement.cameraHidden;
        _building->volumeInstances.push_back(inst);
    }
}

HdUcrSceneObserver::Recipe HdUcrSceneObserver::_PlainRecipe() const
{
    Recipe recipe;
    recipe.workingColorSpace = _workingColorSpace;
    return recipe;
}

HdUcrSceneObserver::Recipe HdUcrSceneObserver::_Recipe(SdfPath const& path, HdSceneIndexPrim const& prim)
{
    Recipe recipe = _PlainRecipe();
    if (prim.primType != HdPrimTypeTokens->mesh)
        return recipe;
    if (const auto found = _faceParts.find(path); found != _faceParts.end())
        recipe.parts = found->second;
    const std::vector<SdfPath> materials = _PartMaterials(path, prim);
    for (size_t part = 0; part < materials.size(); ++part)
    {
        if (const auto displacement = _DisplacementOf(materials[part], prim.dataSource))
        {
            recipe.displacements.resize(materials.size());
            recipe.displacements[part] = displacement;
            recipe.displacementHash.Add(int(part));
            recipe.displacementHash.Add(&displacement->hash.a, sizeof(uint64_t));
            recipe.displacementHash.Add(&displacement->hash.b, sizeof(uint64_t));
        }
    }
    HdUcrRefinement& refinement = recipe.refinement;
    const TfToken scheme = TypedValue<TfToken>(HdMeshSchema::GetFromParent(prim.dataSource).GetSubdivisionScheme(),
                                               PxOsdOpenSubdivTokens->none);
    const bool smooth = scheme == PxOsdOpenSubdivTokens->catmullClark || scheme == PxOsdOpenSubdivTokens->loop;
    if (_view.edgePixels <= 0.0f || (!smooth && !recipe.Displaces()))
    {
        refinement.level = RefineLevel(prim.dataSource);
        if (recipe.Displaces())
            refinement.triangles = _displacedTriangles;
        return recipe;
    }

    auto known = _bounds.find(path);
    if (known == _bounds.end())
    {
        GfRange3f bounds;
        for (const GfVec3f& p : ToVec3fArray(PrimvarValue(prim.dataSource, HdTokens->points)))
            bounds.UnionWith(p);
        known = _bounds.emplace(path, bounds).first;
    }
    const GfRange3f& bounds = known->second;
    const std::vector<Placement>& placements = _Placements(path, 0);
    if (bounds.IsEmpty() || placements.empty())
        return recipe;

    // A pixel is size * (w of the point) wide in the world, which for a perspective camera is its
    // distance, and for an orthographic one always the same.
    const GfMatrix4d& clip = _view.worldToClip;
    const auto column = [&](int c) { return GfVec3d(clip[0][c], clip[1][c], clip[2][c]); };
    const double size = std::min(_view.ndcPerPixel[0] / std::max(column(0).GetLength(), 1e-30),
                                 _view.ndcPerPixel[1] / std::max(column(1).GetLength(), 1e-30));
    const double perspective = column(3).GetLength();
    const GfVec4d apex = GfVec4d(0.0, 0.0, 1.0, 0.0) * clip.GetInverse();
    const bool hasEye = perspective > 1e-12 && std::abs(apex[3]) > 1e-30;
    const GfVec3d eye = hasEye ? GfVec3d(apex[0], apex[1], apex[2]) / apex[3] : GfVec3d(0.0);

    double finest = std::numeric_limits<double>::max();
    for (const Placement& placement : placements)
    {
        const GfMatrix4d& m = placement.first;
        double scale = 1e-30;
        for (int row = 0; row < 3; ++row)
            scale = std::max(scale, GfVec3d(m[row][0], m[row][1], m[row][2]).GetLength());
        double pixel = size * std::abs(clip[3][3]);
        if (hasEye)
        {
            GfRange3d box;
            int outside[4] = {0, 0, 0, 0};
            for (size_t c = 0; c < 8; ++c)
            {
                const GfVec3d p = m.Transform(GfVec3d(bounds.GetCorner(c)));
                box.UnionWith(p);
                const GfVec4d q = GfVec4d(p[0], p[1], p[2], 1.0) * clip;
                outside[0] += q[0] < -q[3];
                outside[1] += q[0] > q[3];
                outside[2] += q[1] < -q[3];
                outside[3] += q[1] > q[3];
            }
            const bool visible = std::none_of(outside, outside + 4, [](int n) { return n == 8; });
            const double distance = std::sqrt(box.GetDistanceSquared(eye)), extent = box.GetSize().GetLength();
            if (placements.size() == 1 && visible && distance < extent)
            {
                refinement.local = true;
                refinement.objectToWorld = m;
                refinement.eye = eye;
                refinement.edgeLength = float(_view.edgePixels * size * perspective / scale);
                return recipe;
            }
            pixel = size * perspective * std::max(distance, 0.05 * extent);
            // What only reflections and shadows show can be coarser.
            if (!visible)
                pixel *= 4.0;
        }
        finest = std::min(finest, _view.edgePixels * pixel / scale);
    }
    // In steps of a half of an octave, so that little changes with the view, and copies of a mesh
    // at about the same distance share one.
    refinement.edgeLength = float(std::exp2(std::floor(2.0 * std::log2(std::max(finest, 1e-30))) / 2.0));
    return recipe;
}

bool HdUcrSceneObserver::_RefinesOtherwise()
{
    bool differs = false;
    _ClearPlacements();
    for (const auto& [path, key] : _recipeKeys)
    {
        const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
        if (!prim.dataSource)
            continue;
        const DataHash hash = _Recipe(path, prim).Hash();
        if (!(GeometryKey{hash.a, hash.b} == key))
        {
            differs = true;
            break;
        }
    }
    _ClearPlacements();
    return differs;
}

// Orders the lights (distant lights and domes that are sampled, then local lights, then the other
// constant domes) and builds the light tree over the local lights and the triangles of emissive meshes whose
// emission next event estimation can sample: a constant one, not under a coat or fuzz, on a
// surface that is not volumetric. The others are found by BSDF rays alone.
void HdUcrSceneObserver::_BuildLightTree(ucr::SceneDesc* scene)
{
    auto& lights = scene->lights;
    // A constant dome is left to the rays that escape, which need no shadow ray. One whose shadows are
    // linked or have controls is sampled as a textured one is: those rays stop at all that is in the way.
    const auto infinite = [](UcrLightGpu const& l) {
        return l.type == UCR_LIGHT_DISTANT ||
               (l.type == UCR_LIGHT_DOME &&
                (l.texture != UCR_LIGHT_NO_TEXTURE || l.shadowLinkMask != UCR_LINK_ALL ||
                 (l.flags & UCR_LIGHT_SHADOW_CONTROLS) != 0u));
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
        // As much of it as there is surface: rays pass what is not opaque.
        const GfVec3f radiance = vec(m.slots + UCR_SLOT_EMISSION_COLOR) *
                                 (m.slots[UCR_SLOT_EMISSION_LUMINANCE] *
                                  std::clamp(m.slots[UCR_SLOT_GEOMETRY_OPACITY], 0.0f, 1.0f));
        if (!(Luminance(radiance) > 0.0f))
            continue;
        const ucr::MeshDesc& mesh = *scene->meshes[inst.mesh];
        if (mesh.isCurves())
            continue;  // found by the rays that happen to hit them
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

    // The local lights are the first emitters, in the order of the lights.
    const ucr::LightTree tree = ucr::buildLightTree(bounds, scene->sampledLightCount - scene->infiniteLightCount);
    scene->lightTree = tree.nodes;
    for (size_t i = 0; i < scene->emitters.size(); ++i)
        scene->emitters[i].trail = tree.trails[i];
}

const HdUcrSceneObserver::DomeMap& HdUcrSceneObserver::_DomeMap(
    std::string const& key, std::shared_ptr<const ucr::TextureImage> const& image)
{
    DomeMap& map = _domeMaps[key];
    if (map.image == image && !map.map.data.empty())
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
    double total = 0.0;
    for (double v : weight)
        total += v;
    map.map = ucr::buildDomeMap(weight, w, h);
    if (map.map.width == 0)
        return map;
    double rowWeights = 0.0;
    for (int y = 0; y < h; ++y)
        rowWeights += std::cos(((double(y) + 0.5) / h - 0.5) * M_PI) * w;
    map.meanLuminance = float(total / rowWeights);
    return map;
}

float HdUcrSceneObserver::_TextureMean(std::string const& key, std::shared_ptr<const ucr::TextureImage> const& image)
{
    TextureMean& mean = _textureMeans[key];
    if (mean.image == image)
        return mean.luminance;
    mean.image = image;
    mean.luminance = 1.0f;
    const auto pixels = image->pixels();
    if (!pixels || image->width <= 0 || image->height <= 0)
        return mean.luminance;
    // Of at most 512 x 512 texels, evenly spread: it is a weight among lights, no more.
    const int W = image->width, H = image->height;
    const int w = std::min(W, 512), h = std::min(H, 512);
    double sum = 0.0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            const size_t texel = size_t((2 * y + 1) * H / (2 * h)) * W + size_t((2 * x + 1) * W / (2 * w));
            sum += std::max(0.0f, Luminance(TexelRgb(*image, pixels->data(), texel)));
        }
    mean.luminance = float(sum / (double(w) * h));
    return mean.luminance;
}

const std::vector<HdUcrSceneObserver::Placement>&
HdUcrSceneObserver::_Placements(SdfPath const& path, int depth, float time)
{
    auto& known = _placements[time].placements;
    auto found = known.find(path);
    if (found != known.end())
        return found->second;

    std::vector<Placement> result;
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
    // time is the shutter's. Each prim on the way, this one and the instancers it is in, is where its own
    // blur scale has it then.
    const GfMatrix4d xform = PrimTransform(prim.dataSource, time == 0.0f ? 0.0f : time * BlurScale(prim.dataSource));

    HdInstancedBySchema instancedBy = HdInstancedBySchema::GetFromParent(prim.dataSource);
    const VtArray<SdfPath> instancers = TypedValue<VtArray<SdfPath>>(instancedBy.GetPaths(), {});
    const VtArray<SdfPath> roots =
        TypedValue<VtArray<SdfPath>>(instancedBy.GetPrototypeRoots(), {});

    if (!instancers.empty())
        _instancedBy[path].assign(instancers.begin(), instancers.end());
    if (instancers.empty())
        result.push_back({xform, -1, {}, {}, PassFlag(prim.dataSource, HdUcrRenderPassTokens->cameraHidden),
                          PassFlag(prim.dataSource, HdUcrRenderPassTokens->matte)});
    else if (depth < kMaxInstancingDepth)
    {
        for (size_t k = 0; k < instancers.size(); ++k)
        {
            const InstancerData& instancer = _Instancer(instancers[k], depth + 1, time);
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
                if (_named && time == 0.0f && size_t(index) < instancer.locations.size())
                {
                    location = instancer.locations[index];
                    instance = _sceneIndex->GetPrim(location).dataSource;
                }
                const auto flagged = [index](std::vector<bool> const& flags) {
                    return size_t(index) < flags.size() && flags[size_t(index)];
                };
                const bool cameraHidden = flagged(instancer.cameraHidden), matte = flagged(instancer.matte);
                const GfVec3f* color = InstanceValue(instancer.colors, index);
                const float* opacity = InstanceValue(instancer.opacities, index);
                const VtArray<TfToken>& categories = size_t(index) < instancer.instanceCategories.size()
                                                         ? instancer.instanceCategories[size_t(index)]
                                                         : instancer.categories;
                for (const Placement& outer : instancer.placements)
                {
                    Placement placement{local * outer.first, index, outer.origin, outer.asset,
                                        outer.cameraHidden || cameraHidden, outer.matte || matte};
                    placement.display = outer.display;
                    placement.categories = outer.second == -1 ? categories : outer.categories;
                    if (color)
                    {
                        placement.display.color = *color;
                        placement.display.hasColor = true;
                    }
                    if (opacity)
                    {
                        placement.display.opacity = std::clamp(*opacity, 0.0f, 1.0f);
                        placement.display.hasOpacity = true;
                    }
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
    return known.emplace(path, std::move(result)).first->second;
}

void HdUcrSceneObserver::_ClearPlacements()
{
    _placements.clear();
    _placementTimes.clear();
}

const std::vector<float>& HdUcrSceneObserver::_PlacementTimes(SdfPath const& path, int depth)
{
    if (const auto found = _placementTimes.find(path); found != _placementTimes.end())
        return found->second;
    std::vector<float> times;
    const HdContainerDataSourceHandle prim = _sceneIndex->GetPrim(path).dataSource;
    const float blurScale = BlurScale(prim);
    AddSampleTimes(HdXformSchema::GetFromParent(prim).GetMatrix(), _shutter, &times, blurScale);
    // A native instancer's instances may each have their own, which are then few.
    std::vector<float> scales = InstanceBlurScales(prim);
    std::sort(scales.begin(), scales.end());
    scales.erase(std::unique(scales.begin(), scales.end()), scales.end());
    if (scales.empty())
        scales.push_back(blurScale);
    const auto primvars = HdPrimvarsSchema::GetFromParent(prim);
    for (const TfToken& name : {HdInstancerTokens->instanceTransforms, HdInstancerTokens->instanceScales,
                                HdInstancerTokens->instanceRotations, HdInstancerTokens->instanceTranslations})
        if (HdPrimvarSchema primvar = primvars.GetPrimvar(name))
            for (float scale : scales)
                AddSampleTimes(primvar.GetFlattenedPrimvarValue(), _shutter, &times, scale);
    if (depth < kMaxInstancingDepth)
        for (const SdfPath& instancer :
             TypedValue<VtArray<SdfPath>>(HdInstancedBySchema::GetFromParent(prim).GetPaths(), {}))
        {
            const std::vector<float>& outer = _PlacementTimes(instancer, depth + 1);
            times.insert(times.end(), outer.begin(), outer.end());
        }
    return _placementTimes.emplace(path, std::move(times)).first->second;
}

void HdUcrSceneObserver::_SetMotion(SdfPath const& path, uint32_t first, uint32_t count)
{
    const auto still = [&] {
        for (uint32_t i = first; i < first + count; ++i)
            _building->instances[i].motionKeys = 1;
    };
    int keys = _shutter.Moves() ? KeyCount(_PlacementTimes(path, 0), _shutter) : 1;
    if (keys < 2)
        return still();

    // More keys than samples where something turns.
    constexpr int kMostKeys = 65;
    std::vector<const std::vector<Placement>*> at;
    for (bool turns = true; turns; keys = turns ? 2 * keys - 1 : keys)
    {
        at.clear();
        turns = false;
        for (int k = 0; k < keys; ++k)
        {
            at.push_back(&_Placements(path, 0, _shutter.At(k, keys)));
            if (at.back()->size() != count)
                return still();
            if (2 * keys - 1 <= kMostKeys && k > 0)
                for (uint32_t i = 0; i < count && !turns; ++i)
                    turns = TurnsFar((*at[size_t(k) - 1])[i].first, (*at[size_t(k)])[i].first);
        }
    }

    std::vector<float>& motion = _building->motion;
    for (uint32_t i = 0; i < count; ++i)
    {
        ucr::InstanceDesc& inst = _building->instances[first + i];
        if (std::all_of(at.begin(), at.end(), [&](auto const* places) { return (*places)[i].first == (*at[0])[i].first; }))
        {
            inst.motionKeys = 1;
            continue;
        }
        // An edit writes over what was there if it fits.
        if (inst.motionKeys != uint32_t(keys))
        {
            inst.motionKeys = uint32_t(keys);
            inst.motionOffset = uint32_t(motion.size() / 12);
            motion.resize(motion.size() + size_t(keys) * 12);
        }
        float* to = motion.data() + size_t(inst.motionOffset) * 12;
        for (auto const* places : at)
            for (int row = 0; row < 4; ++row)
                for (int axis = 0; axis < 3; ++axis)
                    *to++ = float((*places)[i].first[row][axis]);
    }
}

const HdUcrSceneObserver::InstancerData& HdUcrSceneObserver::_Instancer(SdfPath const& path,
                                                                        int depth, float time)
{
    auto& known = _placements[time].instancers;
    auto found = known.find(path);
    if (found != known.end())
        return found->second;

    InstancerData data;
    _instancerPrims.insert(path);
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
    if (prim.dataSource)
    {
        data.visible = PrimVisible(prim.dataSource);
        data.placements = _Placements(path, depth, time);
        if (time == 0.0f)
        {
            // Read where instances get their materials, which is at the frame's own time.
            ReadInstanceDisplay(prim.dataSource, _workingColorSpace, &data.colors, &data.opacities);
            _instanceDisplays[path] = InstanceDisplayHash(data.colors, data.opacities);

            // Light linking names instances as they are in the stage, not what is in them. An instancer in
            // another has a path no collection means, but which one of everything has in it.
            data.categories = CategoryNames(HdCategoriesSchema::GetFromParent(prim.dataSource));
            if (HdVectorDataSourceHandle values =
                    HdInstanceCategoriesSchema::GetFromParent(prim.dataSource).GetCategoriesValues())
                for (size_t i = 0; i < values->GetNumElements(); ++i)
                    data.instanceCategories.push_back(
                        CategoryNames(HdCategoriesSchema(HdContainerDataSource::Cast(values->GetElement(i)))));
        }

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
        data.cameraHidden = PassInstanceFlags(prim.dataSource, HdUcrRenderPassTokens->cameraHidden);
        data.matte = PassInstanceFlags(prim.dataSource, HdUcrRenderPassTokens->matte);

        // Instance transforms, in Hydra's order: transform * scale * rotate * translate. At the time the
        // instancer's blur scale makes of the shutter's, or each instance's own where they have their own:
        // those with the scale wanted are read, all of them where it is negative.
        data.instanceTransforms.resize(instanceCount, GfMatrix4d(1.0));
        const std::vector<float> each = time == 0.0f ? std::vector<float>() : InstanceBlurScales(prim.dataSource);
        const auto read = [&](float at, float wanted) {
            const VtValue transformsValue =
                PrimvarValue(prim.dataSource, HdInstancerTokens->instanceTransforms, nullptr, at);
            const VtMatrix4dArray transforms = transformsValue.IsHolding<VtMatrix4dArray>()
                                                   ? transformsValue.UncheckedGet<VtMatrix4dArray>()
                                                   : VtMatrix4dArray();
            const VtVec3fArray scales =
                ToVec3fArray(PrimvarValue(prim.dataSource, HdInstancerTokens->instanceScales, nullptr, at));
            const std::vector<GfQuatd> rotations =
                ToQuatArray(PrimvarValue(prim.dataSource, HdInstancerTokens->instanceRotations, nullptr, at));
            const VtVec3fArray translations =
                ToVec3fArray(PrimvarValue(prim.dataSource, HdInstancerTokens->instanceTranslations, nullptr, at));
            for (size_t i = 0; i < instanceCount; ++i)
            {
                if (wanted >= 0.0f && (i < each.size() ? each[i] : 1.0f) != wanted)
                    continue;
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
        };
        if (each.empty())
            read(time == 0.0f ? 0.0f : time * BlurScale(prim.dataSource), -1.0f);
        else
        {
            std::vector<float> distinct = each;
            if (each.size() < instanceCount)
                distinct.push_back(1.0f);
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            for (float scale : distinct)
                read(time * scale, scale);
        }
    }
    return known.emplace(path, std::move(data)).first->second;
}

std::shared_ptr<const HdUcrFaceParts> HdUcrSceneObserver::_ReadFaceParts(
    HdSceneIndexPrim const& prim, std::vector<HdSceneIndexPrim> const& subsets) const
{
    auto parts = std::make_shared<HdUcrFaceParts>();
    parts->materials.push_back(BoundMaterial(prim.dataSource, _materialPurposes));
    bool several = false;
    for (const HdSceneIndexPrim& subset : subsets)
    {
        HdGeomSubsetSchema schema = HdGeomSubsetSchema::GetFromParent(subset.dataSource);
        if (!schema || TypedValue<TfToken>(schema.GetType(), TfToken()) != HdGeomSubsetSchemaTokens->typeFaceSet)
            continue;
        const bool shown = PrimVisible(subset.dataSource);
        // Subsets that are for something else than materials have what the mesh is bound to.
        const SdfPath material = BoundMaterial(subset.dataSource, _materialPurposes);
        if (shown && (material.IsEmpty() || material == parts->materials[0]))
            continue;
        const VtIntArray faces = TypedValue<VtIntArray>(schema.GetIndices(), VtIntArray());
        if (faces.empty())
            continue;
        int32_t part = HdUcrFaceParts::kHidden;
        if (shown)
        {
            // Subsets with the same material are one part.
            const auto same = std::find(parts->materials.begin() + 1, parts->materials.end(), material);
            part = int32_t(same - parts->materials.begin());
            if (same == parts->materials.end())
                parts->materials.push_back(material);
        }
        if (parts->ofFace.empty())
        {
            const HdMeshTopologySchema topology = HdMeshSchema::GetFromParent(prim.dataSource).GetTopology();
            parts->ofFace.assign(TypedValue<VtIntArray>(topology.GetFaceVertexCounts(), VtIntArray()).size(), 0);
        }
        for (const int face : faces)
        {
            if (face < 0 || size_t(face) >= parts->ofFace.size())
                continue;
            // A face is in the first subset that names it, unless one hides it.
            int32_t& of = parts->ofFace[size_t(face)];
            if (of == 0 || part == HdUcrFaceParts::kHidden)
                of = part;
            several = true;
        }
    }
    return several ? parts : nullptr;
}

std::vector<SdfPath> HdUcrSceneObserver::_PartMaterials(SdfPath const& path, HdSceneIndexPrim const& prim) const
{
    const auto found = _faceParts.find(path);
    if (found != _faceParts.end() && found->second)
        return found->second->materials;
    return {BoundMaterial(prim.dataSource, _materialPurposes)};
}

HdUcrSceneObserver::MeshParts HdUcrSceneObserver::_Shared(GeometryKey const& key) const
{
    MeshParts meshes;
    const auto found = _sharedMeshes.find(key);
    if (found == _sharedMeshes.end())
        return meshes;
    for (const SharedMesh& shared : found->second)
    {
        meshes.push_back({shared.part, shared.mesh.lock()});
        if (!meshes.back().mesh)
            return {};
    }
    return meshes;
}

void HdUcrSceneObserver::_Share(GeometryKey const& key, MeshParts const& meshes)
{
    std::vector<SharedMesh>& shared = _sharedMeshes[key];
    shared.clear();
    for (const MeshPart& part : meshes)
        shared.push_back({part.part, part.mesh});
}

void HdUcrSceneObserver::_ForgetMeshes()
{
    for (auto it = _sharedMeshes.begin(); it != _sharedMeshes.end();)
        it = _Shared(it->first).empty() ? _sharedMeshes.erase(it) : std::next(it);
}

const HdUcrSceneObserver::MeshParts& HdUcrSceneObserver::_Mesh(SdfPath const& path, HdSceneIndexPrim const& prim)
{
    auto cached = _meshCache.find(path);
    if (cached != _meshCache.end())
        return cached->second;

    const auto refined = _recipes.find(path);
    const Recipe recipe = refined == _recipes.end() ? _PlainRecipe() : refined->second;
    GeometryKey key;
    int shapeKeys = 0;  // not known
    if (const auto found = _geometryKeys.find(path); found != _geometryKeys.end())
        key = found->second;
    else
    {
        const DataHash hash =
            HashGeometry(prim.primType, prim.dataSource, PrimShutter(prim.dataSource, _shutter), recipe, &shapeKeys);
        key = {hash.a, hash.b};
    }
    MeshParts meshes = _Shared(key);
    if (meshes.empty())
    {
        const HdUcrShutter shutter = PrimShutter(prim.dataSource, _shutter);
        if (shapeKeys == 0)
            shapeKeys = ReadShapeMotion(prim.dataSource, shutter).keys;
        const auto built = BuildGeometry(path, prim, shutter, shapeKeys, recipe);
        for (size_t part = 0; part < built.size(); ++part)
            if (built[part] && built[part]->triangleCount() > 0)
                meshes.push_back({uint32_t(part), built[part]});
        _Share(key, meshes);
    }
    return _meshCache[path] = std::move(meshes);
}

std::pair<bool, int32_t> HdUcrSceneObserver::_ReadMaterialPriority(SdfPath const& materialPath) const
{
    std::pair<bool, int32_t> read(false, 0);
    const HdSceneIndexPrim prim = _sceneIndex->GetPrim(materialPath);
    HdContainerDataSourceHandle container;
    if (prim.dataSource)
        container = HdMaterialSchema::GetFromParent(prim.dataSource)
                        .GetMaterialNetwork(TfTokenVector{_tokens->mtlx})
                        .GetContainer();
    if (container)
    {
        HdDataSourceMaterialNetworkInterface interface(materialPath, container, prim.dataSource);
        read.first = SurfacePriority(interface, &read.second);
    }
    return read;
}

bool HdUcrSceneObserver::_MaterialPriority(SdfPath const& materialPath, int32_t* priority)
{
    if (materialPath.IsEmpty())
        return false;
    const auto [found, added] = _materialPriorities.emplace(materialPath, std::pair<bool, int32_t>(false, 0));
    if (added)
        found->second = _ReadMaterialPriority(materialPath);
    if (found->second.first)
        *priority = found->second.second;
    return found->second.first;
}

bool HdUcrSceneObserver::_CompileMaterial(SdfPath const& materialPath, HdContainerDataSourceHandle const& meshPrim,
                                          std::vector<UcrMaterialGpu>* materials, HdUcrSurfaceLight const& light)
{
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
    if (!ReadNetwork(interface, HdMaterialTerminalTokens->surface, &desc, _workingColorSpace))
        return false;
    SetLight(light, &desc);
    return _CompileNetwork(desc, materialPath.GetString() + LightKey(light), materials, meshPrim,
                           &_materialStrings[materialPath]);
}

bool HdUcrSceneObserver::_CompileNetwork(ucr::NetworkDesc const& desc, std::string const& name,
                                         std::vector<UcrMaterialGpu>* materials, HdContainerDataSourceHandle const& prim,
                                         std::set<std::string>* strings)
{
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    SceneResources resources(&_building->textures, prim, strings);
    ucr::CompiledMaterial compiled;
    const bool ok = Compiler().compile(desc, resources, &compiled);
    for (const std::string& warning : compiled.warnings)
        TF_WARN("usdcc Render: %s: %s", name.c_str(), warning.c_str());
    if (!ok)
        return false;
    static const bool dump = TfGetenvBool("UCR_DUMP_MATERIALS", false);
    const auto append = [&](ucr::CompiledMaterial const& from, std::string const& called) {
        UcrMaterialGpu material{};
        std::copy(from.slots, from.slots + UCR_SLOT_STORAGE, material.slots);
        material.flags = from.flags;
        material.codeOffset = uint32_t(_building->materialCode.size());
        material.codeCount = uint32_t(from.code.size());
        material.constOffset = uint32_t(_building->materialConstants.size());
        _building->materialCode.insert(_building->materialCode.end(), from.code.begin(), from.code.end());
        _building->materialConstants.insert(_building->materialConstants.end(), from.constants.begin(),
                                            from.constants.end());
        materials->push_back(material);
        if (verbose)
            TF_STATUS("usdcc Render: material %s: %zu instructions, %zu constants", called.c_str(), from.code.size(),
                      from.constants.size());
        if (dump)
            std::printf("%s:\n%s", called.c_str(), ucr::disassemble(from).c_str());
    };
    materials->clear();
    append(compiled, name);
    for (size_t i = 0; i < compiled.children.size(); ++i)
        append(compiled.children[i], TfStringPrintf("%s, surface %zu", name.c_str(), i + 1));
    return true;
}

uint32_t HdUcrSceneObserver::_AddMaterial(std::string const& key, std::vector<UcrMaterialGpu> const& materials)
{
    const uint32_t index = uint32_t(_building->materials.size());
    _building->materials.insert(_building->materials.end(), materials.begin(), materials.end());
    _materialIndices.emplace(key, index);
    return index;
}

uint32_t HdUcrSceneObserver::_Material(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim,
                                       bool* displayed)
{
    if (displayed)
        *displayed = false;
    if (!materialPath.IsEmpty())
    {
        const std::string key = materialPath.GetString();
        auto found = _materialIndices.find(key + _StringsKey(materialPath, prim));
        if (found != _materialIndices.end())
            return found->second;
        _materialPrims.insert(materialPath);
        std::vector<UcrMaterialGpu> materials;
        // Which strings it reads from the prim is known once it is compiled.
        if (_CompileMaterial(materialPath, prim, &materials))
            return _AddMaterial(key + _StringsKey(materialPath, prim), materials);
    }
    // No material the compiler can read: the prim's display colour and opacity on the default surface.
    if (displayed)
        *displayed = true;
    return _DisplayMaterial(ReadDisplayStyle(prim, _workingColorSpace));
}

uint32_t HdUcrSceneObserver::_LightMaterial(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim,
                                            HdUcrDisplayStyle const& style, HdUcrSurfaceLight const& light)
{
    if (light.sync == HdUcrSurfaceLight::Sync::Alone)
    {
        // Nothing of a material: a surface that reflects nothing and glows.
        const std::string key = "no material" + LightKey(light);
        if (const auto found = _materialIndices.find(key); found != _materialIndices.end())
            return found->second;
        const float most = std::max({light.radiance[0], light.radiance[1], light.radiance[2]});
        ucr::NetworkDesc network;
        network.surfaceNode = "surface";
        ucr::NetworkNode& surface = network.nodes["surface"];
        surface.nodeDef = "ND_surface_unlit";
        surface.inputs["emission"] = FloatsInput({most});
        if (most > 0.0f)
            surface.inputs["emission_color"] =
                FloatsInput({light.radiance[0] / most, light.radiance[1] / most, light.radiance[2] / most});
        std::vector<UcrMaterialGpu> materials = {ucr::defaultMaterial()};
        _CompileNetwork(network, key, &materials);
        return _AddMaterial(key, materials);
    }
    if (!materialPath.IsEmpty())
    {
        const std::string key = materialPath.GetString() + LightKey(light);
        if (const auto found = _materialIndices.find(key + _StringsKey(materialPath, prim)); found != _materialIndices.end())
            return found->second;
        _materialPrims.insert(materialPath);
        _lightMaterialPrims.insert(materialPath);
        std::vector<UcrMaterialGpu> materials;
        if (_CompileMaterial(materialPath, prim, &materials, light))
            return _AddMaterial(key + _StringsKey(materialPath, prim), materials);
    }
    return _DisplayMaterial(style, light);
}

uint32_t HdUcrSceneObserver::_DisplayMaterial(HdUcrDisplayStyle const& style, HdUcrSurfaceLight const& light)
{
    char name[192];
    std::snprintf(name, sizeof(name), "displayColor %.9g %.9g %.9g%s displayOpacity %.9g%s", style.color[0],
                  style.color[1], style.color[2], style.colorVaries ? " varying" : "", style.opacity,
                  style.opacityVaries ? " varying" : "");
    const std::string key = name + LightKey(light);
    if (const auto found = _materialIndices.find(key); found != _materialIndices.end())
        return found->second;

    std::vector<UcrMaterialGpu> materials = {ucr::defaultMaterial()};
    for (int c = 0; c < 3; ++c)
        materials[0].slots[UCR_SLOT_BASE_COLOR + c] = style.color[c];
    if (style.colorVaries || style.opacityVaries || style.opacity < 1.0f || light.on)
    {
        // The same surface as a network: what varies is read from the primvars, with the first value
        // for geometry that has not kept them, and an opacity or a light sets what the compiler knows
        // of it.
        const std::vector<float> color = {style.color[0], style.color[1], style.color[2]};
        ucr::NetworkDesc network;
        network.surfaceNode = "surface";
        ucr::NetworkNode& surface = network.nodes["surface"];
        surface.nodeDef = "ND_open_pbr_surface_surfaceshader";
        surface.inputs["specular_roughness"] = FloatsInput({materials[0].slots[UCR_SLOT_SPECULAR_ROUGHNESS]});
        surface.inputs["base_color"] = FloatsInput(color);
        surface.inputs["geometry_opacity"] = FloatsInput({style.opacity});
        if (style.colorVaries)
        {
            network.nodes["color"] = {"ND_geompropvalue_color3",
                                      {{"geomprop", StringInput(_tokens->displayColor.GetString())},
                                       {"default", FloatsInput(color)}}};
            surface.inputs["base_color"] = NodeInput("color");
        }
        if (style.opacityVaries)
        {
            network.nodes["opacity"] = {"ND_geompropvalue_float",
                                        {{"geomprop", StringInput(_tokens->displayOpacity.GetString())},
                                         {"default", FloatsInput({style.opacity})}}};
            surface.inputs["geometry_opacity"] = NodeInput("opacity");
        }
        SetLight(light, &network);
        _CompileNetwork(network, key, &materials);
    }
    return _AddMaterial(key, materials);
}

PXR_NAMESPACE_CLOSE_SCOPE
