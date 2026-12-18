#include "hydra/sceneObserver.h"

#include "hydra/textureLoader.h"
#include "material/compiler.h"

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
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/dataSourceMaterialNetworkInterface.h>
#include <pxr/imaging/hd/instancedBySchema.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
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
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/imaging/hdMtlx/hdMtlx.h>
#include <pxr/usd/sdf/assetPath.h>

#include <MaterialXFormat/XmlIo.h>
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
                         (raw));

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

    std::lock_guard<std::mutex> lock(_mutex);
    for (const DirtiedPrimEntry& entry : entries)
    {
        if (entry.dirtyLocators.Intersects(geometryLocators))
            _meshCache.erase(entry.primPath);
    }
    // Any dirtied prim may be one the scene reads (a camera or render buffer is not, but
    // telling them apart costs a lookup per notice, more than the flag).
    if (!entries.empty())
        _dirty = true;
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

std::shared_ptr<const ucr::SceneDesc> HdUcrSceneObserver::GetScene(HdRenderIndex* renderIndex)
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (_dirty || !_scene)
    {
        _Rebuild(renderIndex);
        _dirty = false;
    }
    return _scene;
}

void HdUcrSceneObserver::_Rebuild(HdRenderIndex* renderIndex)
{
    _building = std::make_shared<ucr::SceneDesc>();
    _placements.clear();
    _instancers.clear();
    _materialIndices.clear();
    _meshIndices.clear();
    _building->version = ++_version;

    if (!_sceneIndex)
    {
        _scene = std::move(_building);
        return;
    }

    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    bool hasLights = false;
    float dome[3] = {0.0f, 0.0f, 0.0f};

    for (const SdfPath& path : HdSceneIndexPrimView(_sceneIndex))
    {
        const HdSceneIndexPrim prim = _sceneIndex->GetPrim(path);
        if (!prim.dataSource)
            continue;

        if (verbose && HdPrimTypeIsLight(prim.primType))
            TF_STATUS("usdcc Render: light %s (%s)%s", path.GetText(), prim.primType.GetText(),
                      PrimVisible(prim.dataSource) ? "" : ", invisible");
        if (prim.primType == HdPrimTypeTokens->domeLight ||
            prim.primType == HdPrimTypeTokens->distantLight)
        {
            hasLights = true;
            if (!PrimVisible(prim.dataSource))
                continue;
            HdContainerDataSourceHandle light =
                HdContainerDataSource::Cast(prim.dataSource->Get(HdLightSchemaTokens->light));
            if (!light)
                continue;
            float intensity = 1.0f, exposure = 0.0f;
            GfVec3f color(1.0f);
            ToFloat(SampledValue(light->Get(HdLightTokens->intensity)), &intensity);
            ToFloat(SampledValue(light->Get(HdLightTokens->exposure)), &exposure);
            ToColor(SampledValue(light->Get(HdLightTokens->color)), &color);
            const GfVec3f emission = color * (intensity * std::exp2(exposure));

            if (prim.primType == HdPrimTypeTokens->domeLight)
            {
                // Textured domes come with M2; their colour and intensity light the scene.
                for (int c = 0; c < 3; ++c)
                    dome[c] += emission[c];
                continue;
            }
            // A distant light shines along its -Z axis. As UsdLux defines it, intensity is the
            // radiance of a disc of the given angle, so a surface facing it receives radiance
            // times the disc's solid angle; with normalize on, it receives intensity itself.
            const GfMatrix4d xf = PrimTransform(prim.dataSource);
            GfVec3d toLight = xf.TransformDir(GfVec3d(0.0, 0.0, 1.0));
            if (toLight.Normalize() <= 0.0)
                continue;
            float angle = 0.53f;
            ToFloat(SampledValue(light->Get(HdLightTokens->angle)), &angle);
            float normalize = 0.0f;
            ToFloat(SampledValue(light->Get(HdLightTokens->normalize)), &normalize);
            const float cosHalfAngle = std::cos(0.5f * angle * float(M_PI) / 180.0f);
            const float solidAngle = 2.0f * float(M_PI) * (1.0f - cosHalfAngle);
            const float scale = normalize != 0.0f || solidAngle <= 0.0f ? 1.0f : solidAngle;
            UcrDistantLightGpu gpu{};
            for (int c = 0; c < 3; ++c)
            {
                gpu.direction[c] = float(toLight[c]);
                gpu.irradiance[c] = emission[c] * scale;
            }
            gpu.cosHalfAngle = cosHalfAngle;
            _building->distantLights.push_back(gpu);
            continue;
        }

        if (prim.primType != HdPrimTypeTokens->mesh)
            continue;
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

        for (const Placement& placement : placements)
        {
            ucr::InstanceDesc inst;
            inst.mesh = meshIndex;
            inst.material = material;
            inst.primId = primId;
            inst.instanceId = placement.second;
            const double* m = placement.first.data();
            std::copy(m, m + 16, inst.objectToWorld);
            _building->instances.push_back(inst);
        }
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

    const float domeDefault = hasLights ? 0.0f : kDefaultDomeRadiance;
    for (int c = 0; c < 3; ++c)
        _building->domeRadiance[c] = hasLights ? dome[c] : domeDefault;
    _building->domeIsDefault = !hasLights;
    if (_building->materials.empty())
        _building->materials.push_back(ucr::defaultMaterial());

    if (verbose)
        TF_STATUS("usdcc Render: scene %llu: %zu meshes, %zu instances, %zu materials, "
                  "%zu distant lights, dome (%g, %g, %g)",
                  (unsigned long long)_building->version, _building->meshes.size(),
                  _building->instances.size(), _building->materials.size(),
                  _building->distantLights.size(), _building->domeRadiance[0],
                  _building->domeRadiance[1], _building->domeRadiance[2]);
    _placements.clear();
    _instancers.clear();
    _scene = std::move(_building);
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

    if (instancers.empty())
        result.emplace_back(xform, -1);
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
                for (const Placement& outer : instancer.placements)
                    result.emplace_back(local * outer.first, index);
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

    HdMeshSchema meshSchema = HdMeshSchema::GetFromParent(prim);
    const VtVec3fArray points = ToVec3fArray(PrimvarValue(prim, HdTokens->points));
    if (!meshSchema || points.empty())
    {
        _meshCache[path] = nullptr;
        return nullptr;
    }

    HdMeshTopology topology(meshSchema);
    HdMeshUtil util(&topology, path);
    VtVec3iArray triangles;
    VtIntArray primitiveParams;
    util.ComputeTriangleIndices(&triangles, &primitiveParams);

    auto mesh = std::make_shared<ucr::MeshDesc>();
    mesh->positions.resize(points.size() * 3);
    for (size_t i = 0; i < points.size(); ++i)
        for (int c = 0; c < 3; ++c)
            mesh->positions[i * 3 + c] = points[i][c];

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
        VtValue triangulated;
        if (util.ComputeTriangulatedFaceVaryingPrimvar(normals.cdata(), int(normals.size()),
                                                       HdTypeFloatVec3, &triangulated) ==
                HdMeshComputationResult::Success &&
            triangulated.IsHolding<VtVec3fArray>())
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
        ucr::MeshDesc::Primvar pv;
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
            if (util.ComputeTriangulatedFaceVaryingPrimvar(values.data(), int(count),
                                                           types[pv.width - 1], &triangulated) !=
                HdMeshComputationResult::Success)
                continue;
            std::vector<float> corners;
            uint32_t width = 0;
            if (!ToFloats(triangulated, &width, &corners) || width != pv.width ||
                corners.size() != triangles.size() * 3 * width)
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

    std::shared_ptr<const ucr::MeshDesc> result = std::move(mesh);
    _meshCache[path] = result;
    return result;
}

namespace {

// Texture and primvar ids for the materials of the scene being built.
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

uint32_t HdUcrSceneObserver::_Material(SdfPath const& materialPath,
                                       HdContainerDataSourceHandle const& prim)
{
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    UcrMaterialGpu material = ucr::defaultMaterial();
    std::string key;

    bool fromNetwork = false;
    if (!materialPath.IsEmpty())
    {
        key = materialPath.GetString();
        auto found = _materialIndices.find(key);
        if (found != _materialIndices.end())
            return found->second;

        const HdSceneIndexPrim materialPrim = _sceneIndex->GetPrim(materialPath);
        if (materialPrim.dataSource)
        {
            HdMaterialSchema schema = HdMaterialSchema::GetFromParent(materialPrim.dataSource);
            HdMaterialNetworkSchema network = schema.GetMaterialNetwork(TfTokenVector{_tokens->mtlx});
            ucr::NetworkDesc desc;
            if (HdContainerDataSourceHandle container = network.GetContainer())
            {
                HdDataSourceMaterialNetworkInterface interface(materialPath, container,
                                                               materialPrim.dataSource);
                if (ReadNetwork(interface, &desc))
                {
                    SceneResources resources(_building.get());
                    ucr::CompiledMaterial compiled;
                    fromNetwork = Compiler().compile(desc, resources, &compiled);
                    for (const std::string& warning : compiled.warnings)
                        TF_WARN("usdcc Render: %s: %s", materialPath.GetText(), warning.c_str());
                    if (fromNetwork)
                    {
                        std::copy(compiled.slots, compiled.slots + UCR_SLOT_STORAGE, material.slots);
                        material.flags = compiled.flags;
                        material.codeOffset = uint32_t(_building->materialCode.size());
                        material.codeCount = uint32_t(compiled.code.size());
                        material.constOffset = uint32_t(_building->materialConstants.size());
                        _building->materialCode.insert(_building->materialCode.end(),
                                                       compiled.code.begin(), compiled.code.end());
                        _building->materialConstants.insert(_building->materialConstants.end(),
                                                            compiled.constants.begin(),
                                                            compiled.constants.end());
                        if (verbose)
                            TF_STATUS("usdcc Render: material %s: %zu instructions, %zu constants",
                                      materialPath.GetText(), compiled.code.size(),
                                      compiled.constants.size());
                        static const bool dump = TfGetenvBool("UCR_DUMP_MATERIALS", false);
                        if (dump)
                            std::printf("%s:\n%s", materialPath.GetText(),
                                        ucr::disassemble(compiled).c_str());
                    }
                }
            }
        }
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
