#include "hydra/renderDelegate.h"

#include "core/aov.h"
#include "hydra/mesh.h"
#include "hydra/renderBuffer.h"
#include "hydra/renderPass.h"
#include "hydra/renderSettings.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/plug/plugin.h>
#include <pxr/base/plug/registry.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/renderThread.h>
#include <pxr/imaging/hd/tokens.h>

#include <cmath>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PUBLIC_TOKENS(HdUcrSettingsTokens, HDUCR_SETTINGS_TOKENS);

namespace {

const TfToken kOpenvdbAsset("openvdbAsset");
const TfToken kReadScene("ucr:readScene");
const TfTokenVector kSupportedRprimTypes = {HdPrimTypeTokens->mesh, HdPrimTypeTokens->basisCurves,
                                            HdPrimTypeTokens->points, HdPrimTypeTokens->volume};
const TfTokenVector kSupportedSprimTypes = {HdPrimTypeTokens->camera};
const TfTokenVector kSupportedBprimTypes = {HdPrimTypeTokens->renderBuffer,
                                            HdPrimTypeTokens->renderSettings, kOpenvdbAsset};

// Hydra asks for a render param; M0 keeps nothing in it.
class HdUcrRenderParam final : public HdRenderParam
{
};

// The plugin's resources folder, where ucr_kernels.metallib is.
std::string KernelDirectory()
{
    PlugPluginPtr plugin = PlugRegistry::GetInstance().GetPluginWithName("hdUcr");
    return plugin ? plugin->GetResourcePath() : std::string();
}

HdResourceRegistrySharedPtr SharedResourceRegistry()
{
    static HdResourceRegistrySharedPtr registry = std::make_shared<HdResourceRegistry>();
    return registry;
}

}  // namespace

HdUcrRenderDelegate::HdUcrRenderDelegate()
{
    _Initialize();
}

HdUcrRenderDelegate::HdUcrRenderDelegate(HdRenderSettingsMap const& settingsMap)
    : HdRenderDelegate(settingsMap)
{
    _Initialize();
}

HdUcrRenderDelegate::~HdUcrRenderDelegate() = default;

void HdUcrRenderDelegate::_Initialize()
{
    _renderParam = std::make_unique<HdUcrRenderParam>();
    // Settings not given at creation get their defaults.
    for (HdRenderSettingDescriptor const& descriptor : GetRenderSettingDescriptors())
        if (_settingsMap.find(descriptor.key) == _settingsMap.end())
            _settingsMap[descriptor.key] = descriptor.defaultValue;
}

HdRenderParam* HdUcrRenderDelegate::GetRenderParam() const
{
    return _renderParam.get();
}

const TfTokenVector& HdUcrRenderDelegate::GetSupportedRprimTypes() const
{
    return kSupportedRprimTypes;
}

const TfTokenVector& HdUcrRenderDelegate::GetSupportedSprimTypes() const
{
    return kSupportedSprimTypes;
}

const TfTokenVector& HdUcrRenderDelegate::GetSupportedBprimTypes() const
{
    return kSupportedBprimTypes;
}

HdResourceRegistrySharedPtr HdUcrRenderDelegate::GetResourceRegistry() const
{
    return SharedResourceRegistry();
}

HdRenderSettingDescriptorList HdUcrRenderDelegate::GetRenderSettingDescriptors() const
{
    // UCR_BACKEND sets the default backend, for tests and machines without a usable GPU, and
    // UCR_VIEWPORT_DENOISE=0 leaves viewports as rendered, for tests that compare pixels.
    const std::string backend = TfGetenv("UCR_BACKEND", "auto");
    // UCR_BSDF sets the default of ucr:bsdf, for tests that render everything with either.
    const std::string bsdf = TfGetenv("UCR_BSDF", "fast");
    return {
        {"Backend (auto, metal, optix, cpu)", HdUcrSettingsTokens->backend, VtValue(backend)},
        {"Samples per pixel", HdUcrSettingsTokens->maxSamples, VtValue(256)},
        {"Noise threshold (0 = off)", HdUcrSettingsTokens->noiseThreshold, VtValue(0.01f)},
        {"Min samples per pixel", HdUcrSettingsTokens->minSamples, VtValue(16)},
        {"Max bounces", HdUcrSettingsTokens->maxBounces, VtValue(8)},
        {"Clamp indirect (0 = off)", HdUcrSettingsTokens->clampIndirect, VtValue(10.0f)},
        {"Firefly re-weighting (asymptotically unbiased)", HdUcrSettingsTokens->fireflyReweight, VtValue(false)},
        {"Glossy filter (0 = off)", HdUcrSettingsTokens->glossyFilter, VtValue(1.0f)},
        {"Path guiding", HdUcrSettingsTokens->pathGuiding, VtValue(false)},
        {"BSDF (reference, fast)", HdUcrSettingsTokens->bsdf, VtValue(bsdf)},
        {"Deep bounces in a pass of their own (faster, same image)", HdUcrSettingsTokens->deepPass, VtValue(true)},
        {"Motion blur (as the camera's shutter)", HdUcrSettingsTokens->motionBlur, VtValue(true)},
        {"Depth of field (as the camera's f-stop and focus distance)", HdUcrSettingsTokens->depthOfField, VtValue(true)},
        {"Exposure (as the camera's exposure, ISO, time, f-stop and responsivity)",
         HdUcrSettingsTokens->exposureCompensation, VtValue(true)},
        {"Back plates (the camera's, behind the image)", HdUcrSettingsTokens->backPlates, VtValue(true)},
        {"Edge length of refined surfaces in pixels (0 = as the complexity)", HdUcrSettingsTokens->edgePixels,
         VtValue(0.0f)},
        {"Sampling seed", HdUcrSettingsTokens->seed, VtValue(0)},
        {"Time per frame (ms)", HdUcrSettingsTokens->frameBudgetMs, VtValue(33)},
        {"Denoise while navigating", HdUcrSettingsTokens->interactiveDenoise, VtValue(true)},
        {"Pixel size while navigating (1, 2, 4, 8, 16)", HdUcrSettingsTokens->interactivePixelSize, VtValue(2)},
        {"Reuse light samples while navigating (ReSTIR)", HdUcrSettingsTokens->interactiveReuse, VtValue(true)},
        {"Neural radiance cache while navigating (experiment)", HdUcrSettingsTokens->interactiveCache, VtValue(false)},
        {"Denoise the viewport while it converges", HdUcrSettingsTokens->viewportDenoise,
         VtValue(TfGetenvBool("UCR_VIEWPORT_DENOISE", true))},
        {"Denoise the finished image (off, color, all: light path AOVs too)", HdUcrSettingsTokens->denoise,
         VtValue(std::string("off"))},
        {"Debug view (none, shadingNormal, geometricNormal, baseColor, sampleCount)",
         HdUcrSettingsTokens->debugView, VtValue(TfGetenv("UCR_DEBUG_VIEW", "none"))},
        {"Rendering color space (empty = RenderSettings prim, e.g. lin_rec709_scene, lin_ap1_scene)",
         HdUcrSettingsTokens->renderingColorSpace, VtValue(std::string())},
    };
}

void HdUcrRenderDelegate::SetProgress(const Progress& progress)
{
    std::lock_guard<std::mutex> lock(_progressMutex);
    _progress = progress;
}

VtDictionary HdUcrRenderDelegate::GetRenderStats() const
{
    Progress progress;
    std::string backend;
    {
        std::lock_guard<std::mutex> lock(_progressMutex);
        progress = _progress;
        backend = _backendName;
    }
    VtDictionary stats;
    // The backend that renders, which is not always the one asked for: "auto" picks one, and a
    // backend that cannot start leaves its work to the CPU.
    stats["backend"] = VtValue(backend);
    double percent = progress.maxSamples > 0 ? 100.0 * progress.samples / progress.maxSamples : 0.0;
    if (progress.converged)
        percent = 100.0;
    stats["percentDone"] = VtValue(std::min(percent, 100.0));
    stats["samples"] = VtValue(int(progress.samples));
    stats["maxSamples"] = VtValue(int(progress.maxSamples));
    stats["activePixels"] = VtValue(progress.activePixels < 0 ? progress.pixels : progress.activePixels);
    stats["pixels"] = VtValue(progress.pixels);
    stats["totalClockTime"] = VtValue(progress.seconds);
    stats["converged"] = VtValue(progress.converged);
    stats["sceneUpdateMs"] = VtValue(progress.sceneUpdateMs);
    stats["deviceUpdateMs"] = VtValue(progress.deviceUpdateMs);
    stats["backgroundWork"] = VtValue(progress.backgroundWork);
    stats["meshes"] = VtValue(progress.meshes);
    stats["geometryBytes"] = VtValue(progress.geometryBytes);
    stats["reshapedMeshes"] = VtValue(progress.reshaped);
    stats["denoiseMs"] = VtValue(progress.denoiseMs);
    stats["denoisedSamples"] = VtValue(int(progress.denoisedSamples));
    if (progress.aovMetadata)
        stats["aovMetadata"] = VtValue(*progress.aovMetadata);
    if (progress.bench)
        stats["bench"] = VtValue(*progress.bench);
    if (progress.capture)
    {
        stats["interactiveCapture"] = VtValue(*progress.capture);
        stats["interactiveCaptureWidth"] = VtValue(progress.captureWidth);
        stats["interactiveCaptureHeight"] = VtValue(progress.captureHeight);
        stats["interactiveCaptureFrame"] = VtValue(int(progress.captureFrame));
    }
    // For an application to show as it is: samples taken of the most there will be.
    stats["progressText"] = VtValue(std::to_string(progress.samples) + "/" + std::to_string(progress.maxSamples));
    return stats;
}

TfTokenVector HdUcrRenderDelegate::GetMaterialRenderContexts() const
{
    static const TfTokenVector contexts = {TfToken("mtlx"), TfToken()};
    return contexts;
}

HdAovDescriptor HdUcrRenderDelegate::GetDefaultAovDescriptor(TfToken const& name) const
{
    if (name == HdAovTokens->color)
        return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0.0f)));
    if (name == HdAovTokens->depth)
        return HdAovDescriptor(HdFormatFloat32, false, VtValue(1.0f));
    if (name == HdAovTokens->primId || name == HdAovTokens->instanceId ||
        name == HdAovTokens->elementId)
        return HdAovDescriptor(HdFormatInt32, false, VtValue(-1));
    const ucr::AovName aov = ucr::parseAovName(name.GetString());
    if (aov.kind == ucr::AovName::Kind::None)
        return HdAovDescriptor();
    if (aov.components == 1)
        return HdAovDescriptor(HdFormatFloat32, false, VtValue(0.0f));
    if (aov.components == 3)
        return HdAovDescriptor(HdFormatFloat32Vec3, false, VtValue(GfVec3f(0.0f)));
    return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0.0f)));
}

HdRenderPassSharedPtr HdUcrRenderDelegate::CreateRenderPass(HdRenderIndex* index,
                                                            HdRprimCollection const& collection)
{
    return std::make_shared<HdUcrRenderPass>(index, collection, this);
}

HdInstancer* HdUcrRenderDelegate::CreateInstancer(HdSceneDelegate* delegate, SdfPath const& id)
{
    return new HdInstancer(delegate, id);
}

void HdUcrRenderDelegate::DestroyInstancer(HdInstancer* instancer)
{
    delete instancer;
}

HdRprim* HdUcrRenderDelegate::CreateRprim(TfToken const& typeId, SdfPath const& rprimId)
{
    if (typeId == HdPrimTypeTokens->mesh)
        return new HdUcrMesh(rprimId);
    if (typeId == HdPrimTypeTokens->basisCurves)
        return new HdUcrBasisCurves(rprimId);
    if (typeId == HdPrimTypeTokens->points)
        return new HdUcrPoints(rprimId);
    if (typeId == HdPrimTypeTokens->volume)
        return new HdUcrVolume(rprimId);
    TF_CODING_ERROR("Unknown Rprim type %s", typeId.GetText());
    return nullptr;
}

void HdUcrRenderDelegate::DestroyRprim(HdRprim* rPrim)
{
    delete rPrim;
}

HdSprim* HdUcrRenderDelegate::CreateSprim(TfToken const& typeId, SdfPath const& sprimId)
{
    if (typeId == HdPrimTypeTokens->camera)
        return new HdCamera(sprimId);
    TF_CODING_ERROR("Unknown Sprim type %s", typeId.GetText());
    return nullptr;
}

HdSprim* HdUcrRenderDelegate::CreateFallbackSprim(TfToken const& typeId)
{
    return CreateSprim(typeId, SdfPath::EmptyPath());
}

void HdUcrRenderDelegate::DestroySprim(HdSprim* sprim)
{
    delete sprim;
}

HdBprim* HdUcrRenderDelegate::CreateBprim(TfToken const& typeId, SdfPath const& bprimId)
{
    if (typeId == HdPrimTypeTokens->renderBuffer)
        return new HdUcrRenderBuffer(bprimId);
    if (typeId == HdPrimTypeTokens->renderSettings)
        return new HdUcrRenderSettings(bprimId, this);
    if (typeId == kOpenvdbAsset)
        return new HdUcrField(bprimId);
    TF_CODING_ERROR("Unknown Bprim type %s", typeId.GetText());
    return nullptr;
}

HdBprim* HdUcrRenderDelegate::CreateFallbackBprim(TfToken const& typeId)
{
    return CreateBprim(typeId, SdfPath::EmptyPath());
}

void HdUcrRenderDelegate::DestroyBprim(HdBprim* bprim)
{
    delete bprim;
}

void HdUcrRenderDelegate::CommitResources(HdChangeTracker*)
{
}

void HdUcrRenderDelegate::SetTerminalSceneIndex(HdSceneIndexBaseRefPtr const& terminalSceneIndex)
{
    _terminalSceneIndex = terminalSceneIndex;
    _sceneObserver.SetSceneIndex(terminalSceneIndex);
}

void HdUcrRenderDelegate::Update()
{
    // Notices are collected as they arrive; the scene is rebuilt when a render pass needs it.
}

bool HdUcrRenderDelegate::InvokeCommand(TfToken const& command, HdCommandArgs const&)
{
    if (command != kReadScene)
        return false;
    _readsAhead = true;
    _sceneObserver.Follow();
    return true;
}

bool HdUcrRenderDelegate::HoldScene(HdCamera const* camera, HdUcrShutter const& shutter)
{
    if (!_readsAhead)
        return false;
    _readsAhead = false;
    _sceneObserver.Hold(camera ? camera->GetId() : SdfPath(), shutter);
    return true;
}

void HdUcrRenderDelegate::ApplySceneRenderSettings()
{
    for (auto const& [key, value] : _sceneObserver.GetActiveRenderSettings())
    {
        if (!TfStringStartsWith(key, "ucr:") || value.IsEmpty())
            continue;
        const TfToken token(key);
        if (GetRenderSetting(token) != value)
            SetRenderSetting(token, value);
    }
}

std::shared_ptr<const ucr::SceneDesc> HdUcrRenderDelegate::GetScene(HdRenderIndex* renderIndex, bool named,
                                                                   HdUcrShutter const& shutter, HdUcrView const& view,
                                                                   std::string const& workingColorSpace, bool live)
{
    return _sceneObserver.GetScene(renderIndex, named, shutter, view, workingColorSpace, live);
}

float HdUcrRenderDelegate::GetCurrentFrame()
{
    const VtValue v = GetRenderSetting(HdUcrSettingsTokens->frame);
    if (v.IsHolding<float>())
    {
        const float f = v.UncheckedGet<float>();
        return std::isfinite(f) ? f : 0.0f;
    }
    if (v.IsHolding<double>())
    {
        const double d = v.UncheckedGet<double>();
        return std::isfinite(d) ? float(d) : 0.0f;
    }
    if (v.IsHolding<int>())
        return float(v.UncheckedGet<int>());
    return _sceneObserver.GetCurrentFrame();
}

std::string HdUcrRenderDelegate::GetRenderingColorSpace()
{
    const std::string overrideSpace =
        GetRenderSetting<std::string>(HdUcrSettingsTokens->renderingColorSpace, std::string());
    if (!overrideSpace.empty())
        return overrideSpace;
    return _sceneObserver.GetRenderingColorSpace();
}

HdUcrShutter HdUcrRenderDelegate::GetShutter(HdCamera const* camera)
{
    HdUcrShutter shutter;
    if (!camera || !GetRenderSetting<bool>(HdUcrSettingsTokens->motionBlur, true))
        return shutter;
    // An application that renders a product sets what the product says; else it is the prim's.
    const VtValue disabled = GetRenderSetting(HdRenderSettingsPrimTokens->disableMotionBlur);
    if (disabled.IsHolding<bool>() ? disabled.UncheckedGet<bool>() : _sceneObserver.IsMotionBlurDisabled())
        return shutter;
    shutter.open = float(camera->GetShutterOpen());
    shutter.close = float(camera->GetShutterClose());
    return shutter.Moves() ? shutter : HdUcrShutter();
}

float HdUcrRenderDelegate::GetLensRadius(HdCamera const* camera)
{
    if (!camera || !GetRenderSetting<bool>(HdUcrSettingsTokens->depthOfField, true))
        return 0.0f;
    const VtValue disabled = GetRenderSetting(HdRenderSettingsPrimTokens->disableDepthOfField);
    if (disabled.IsHolding<bool>() ? disabled.UncheckedGet<bool>() : _sceneObserver.IsDepthOfFieldDisabled())
        return 0.0f;
    // UsdGeomCamera: an f-stop of 0 is no defocusing.
    const bool opens = camera->GetProjection() == HdCamera::Perspective && camera->GetFStop() > 0.0f &&
                       camera->GetFocusDistance() > 0.0f && camera->GetFocalLength() > 0.0f;
    return opens ? camera->GetFocalLength() / (2.0f * camera->GetFStop()) : 0.0f;
}

float HdUcrRenderDelegate::GetExposure(HdCamera const* camera)
{
    if (!camera || !GetRenderSetting<bool>(HdUcrSettingsTokens->exposureCompensation, true))
        return 1.0f;
    // UsdGeomCamera::ComputeLinearExposureScale, of exposure and exposure:iso, :time, :fStop and
    // :responsivity. A view given as matrices has none of them, and 1.
    const float scale = camera->GetLinearExposureScale();
    return std::isfinite(scale) && scale > 0.0f ? scale : 1.0f;
}

std::vector<HdUcrBackPlate> HdUcrRenderDelegate::GetBackPlates(HdCamera const* camera)
{
    if (!camera || !GetRenderSetting<bool>(HdUcrSettingsTokens->backPlates, true))
        return {};
    return _sceneObserver.GetBackPlates(camera->GetId());
}

std::vector<GfMatrix4d> HdUcrRenderDelegate::GetCameraMotion(SdfPath const& camera, HdUcrShutter const& shutter)
{
    return _sceneObserver.GetCameraMotion(camera, shutter);
}

void HdUcrRenderDelegate::SetDrivers(HdDriverVector const& drivers)
{
    _hasDrivers = !drivers.empty();
}

bool HdUcrRenderDelegate::IsForViewport() const
{
    return _hasDrivers && GetRenderSetting<bool>(HdRenderSettingsTokens->enableInteractive, true);
}

std::string HdUcrRenderDelegate::GetResourceDirectory()
{
    return KernelDirectory();
}

ucr::Denoiser* HdUcrRenderDelegate::AcquireDenoiser()
{
    if (_denoiserTried)
        return _denoiser.get();
    _denoiserTried = true;
    std::string why;
    _denoiser = ucr::Denoiser::create(KernelDirectory(), &why);
    if (_denoiser)
        TF_STATUS("usdcc Render: final frames are denoised by %s", _denoiser->description().c_str());
    else
        TF_WARN("usdcc Render: ucr:denoise has no effect: %s", why.c_str());
    return _denoiser.get();
}

void HdUcrRenderDelegate::StartDevice()
{
    std::lock_guard<std::mutex> lock(_deviceMutex);
    if (_device || _starting.valid())
        return;
    ucr::DeviceOptions options;
    options.backend = ucr::parseBackend(GetRenderSetting<std::string>(HdUcrSettingsTokens->backend, "auto"));
    options.kernelDirectory = KernelDirectory();
    _startingBackend = options.backend;
    _starting = std::async(std::launch::async, [options] {
        _Started started;
        started.device = ucr::createDevice(options, &started.log);
        return started;
    });
}

std::shared_ptr<ucr::Device> HdUcrRenderDelegate::AcquireDevice()
{
    std::lock_guard<std::mutex> lock(_deviceMutex);
    const unsigned int version = GetRenderSettingsVersion();
    if (_device && version == _deviceSettingsVersion)
        return _device;
    _deviceSettingsVersion = version;

    const ucr::Backend wanted =
        ucr::parseBackend(GetRenderSetting<std::string>(HdUcrSettingsTokens->backend, "auto"));
    if (_device && wanted == _deviceBackend)
        return _device;

    _Started started;
    if (_starting.valid())
        started = _starting.get();
    // Another may have been asked for since that one was begun.
    if (!started.device || _startingBackend != wanted)
    {
        ucr::DeviceOptions options;
        options.backend = wanted;
        options.kernelDirectory = KernelDirectory();
        started = {};
        started.device = ucr::createDevice(options, &started.log);
    }
    _device = std::move(started.device);
    const std::string log = std::move(started.log);
    _deviceBackend = wanted;
    {
        std::lock_guard<std::mutex> progressLock(_progressMutex);
        _backendName = ucr::backendName(_device->backend());
    }
    if (!log.empty())
        TF_WARN("usdcc Render: %s", log.c_str());
    TF_STATUS("usdcc Render: %s", _device->description().c_str());
    return _device;
}

PXR_NAMESPACE_CLOSE_SCOPE
