// The render delegate. Its Prim classes stay thin: from M1 the scene is read from the terminal
// scene index in Update() (docs/ARCHITECTURE.md §4.2).
#pragma once

#include "device/device.h"
#include "hydra/sceneObserver.h"
#include "output/denoiser.h"

#include <pxr/pxr.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/sceneIndex.h>

#include <future>
#include <memory>
#include <mutex>
#include <string>

PXR_NAMESPACE_OPEN_SCOPE

class HdCamera;

// Settings keys carry the delegate's namespace, so the same names work as attributes on a
// UsdRenderSettings prim (usdcc FINAL_RENDER.md §2.2).
#define HDUCR_SETTINGS_TOKENS             \
    ((backend, "ucr:backend"))            \
    ((maxSamples, "ucr:maxSamples"))      \
    ((noiseThreshold, "ucr:noiseThreshold")) \
    ((minSamples, "ucr:minSamples"))      \
    ((maxBounces, "ucr:maxBounces"))      \
    ((clampIndirect, "ucr:clampIndirect")) \
    ((fireflyReweight, "ucr:fireflyReweight")) \
    ((glossyFilter, "ucr:glossyFilter"))  \
    ((deepPass, "ucr:deepPass")) \
    ((pathGuiding, "ucr:pathGuiding"))    \
    ((bsdf, "ucr:bsdf"))                  \
    ((seed, "ucr:seed"))                  \
    ((motionBlur, "ucr:motionBlur"))      \
    ((depthOfField, "ucr:depthOfField"))  \
    ((exposureCompensation, "ucr:exposureCompensation")) \
    ((backPlates, "ucr:backPlates"))      \
    ((edgePixels, "ucr:edgePixels"))      \
    ((frameBudgetMs, "ucr:frameBudgetMs")) \
    ((interactiveDenoise, "ucr:interactiveDenoise")) \
    ((interactivePixelSize, "ucr:interactivePixelSize")) \
    ((interactiveReuse, "ucr:interactiveReuse")) \
    ((interactiveCache, "ucr:interactiveCache")) \
    ((interactiveLightPaths, "ucr:interactiveLightPaths")) \
    ((interactiveCapture, "ucr:interactiveCapture")) \
    ((viewportDenoise, "ucr:viewportDenoise")) \
    ((denoise, "ucr:denoise"))            \
    ((debugView, "ucr:debugView"))        \
    ((frame, "ucr:frame"))                \
    ((renderingColorSpace, "ucr:renderingColorSpace"))

TF_DECLARE_PUBLIC_TOKENS(HdUcrSettingsTokens, HDUCR_SETTINGS_TOKENS);

class HdUcrRenderDelegate final : public HdRenderDelegate
{
public:
    HdUcrRenderDelegate();
    explicit HdUcrRenderDelegate(HdRenderSettingsMap const& settingsMap);
    ~HdUcrRenderDelegate() override;

    HdRenderParam* GetRenderParam() const override;

    const TfTokenVector& GetSupportedRprimTypes() const override;
    const TfTokenVector& GetSupportedSprimTypes() const override;
    const TfTokenVector& GetSupportedBprimTypes() const override;

    HdResourceRegistrySharedPtr GetResourceRegistry() const override;

    HdRenderSettingDescriptorList GetRenderSettingDescriptors() const override;
    // percentDone (0-100), samples and maxSamples (the samples per pixel taken and the most
    // that will be), activePixels and pixels (adaptive sampling: those still sampling, of all),
    // totalClockTime (seconds spent on the image so far), and progressText ("95/256", samples of
    // maxSamples) for an application to show as it is. Also sceneUpdateMs and deviceUpdateMs, what
    // the last call spent on changes of the scene, and backgroundWork, the pipelines and
    // upscalers still being made. meshes counts the distinct ones, geometryBytes is the memory
    // they take with their acceleration structures. aovMetadata, while Cryptomatte AOVs are
    // rendered, is what belongs in an EXR's header with them, strings by attribute name.
    VtDictionary GetRenderStats() const override;
    HdAovDescriptor GetDefaultAovDescriptor(TfToken const& name) const override;
    // The outputs of a material that are read: outputs:mtlx:surface, else outputs:surface. The scene
    // observer asks for them itself; this says so to the application (usdcc's material preview warns of
    // a material that none of them is on) and to UsdImaging's scene delegate, which picks by them.
    TfTokenVector GetMaterialRenderContexts() const override;

    HdRenderPassSharedPtr CreateRenderPass(HdRenderIndex* index,
                                           HdRprimCollection const& collection) override;

    HdInstancer* CreateInstancer(HdSceneDelegate* delegate, SdfPath const& id) override;
    void DestroyInstancer(HdInstancer* instancer) override;

    HdRprim* CreateRprim(TfToken const& typeId, SdfPath const& rprimId) override;
    void DestroyRprim(HdRprim* rPrim) override;

    HdSprim* CreateSprim(TfToken const& typeId, SdfPath const& sprimId) override;
    HdSprim* CreateFallbackSprim(TfToken const& typeId) override;
    void DestroySprim(HdSprim* sprim) override;

    HdBprim* CreateBprim(TfToken const& typeId, SdfPath const& bprimId) override;
    HdBprim* CreateFallbackBprim(TfToken const& typeId) override;
    void DestroyBprim(HdBprim* bprim) override;

    void CommitResources(HdChangeTracker* tracker) override;

    // An application that shows frames hands its graphics device over; one that renders final frames
    // (usdrecord, ucr, usdcc's Final Render) has none or says so with enableInteractive.
    void SetDrivers(HdDriverVector const& drivers) override;
    bool IsForViewport() const;

    // Hydra 2.0 hooks: the scene is read from the terminal scene index, not from the Prims.
    void SetTerminalSceneIndex(HdSceneIndexBaseRefPtr const& terminalSceneIndex) override;
    void Update() override;

    // ucr:readScene, for an application that renders on a thread of its own (usdcc NPR): the next render pass
    // reads the scene and renders nothing. Those after it render what it read, whatever has changed since,
    // and may run on another thread, as they don't read the scene index. So it goes until the next of these.
    // False for other commands. It is not among the descriptors, which are what there is for people to choose.
    bool InvokeCommand(TfToken const& command, HdCommandArgs const& args = HdCommandArgs()) override;
    // Called by the render pass that has read the scene. True when that is all it is to do.
    bool HoldScene(HdCamera const* camera, HdUcrShutter const& shutter);

    // The device for the current ucr:backend setting, created or recreated on first use after
    // the setting changes. Called from the render pass.
    // Shared with the render buffers that are to be written from its film once they are read.
    std::shared_ptr<ucr::Device> AcquireDevice();
    // Has the first device made on a thread of its own, which AcquireDevice then waits for.
    void StartDevice();

    // Applies the ucr: settings of the scene's active RenderSettings prim, read from the scene
    // index's globals. Called before each render, so the prim works however the application
    // activates it.
    void ApplySceneRenderSettings();

    // How far the image has got, for GetRenderStats. Called by the render pass.
    struct Progress
    {
        uint32_t samples = 0;
        uint32_t maxSamples = 0;
        int64_t activePixels = -1;
        int64_t pixels = 0;
        double seconds = 0.0;
        bool converged = false;
        // The last change's cost: reading the scene from Hydra, then uploading it and building
        // acceleration structures.
        double sceneUpdateMs = 0.0;
        double deviceUpdateMs = 0.0;
        int backgroundWork = 0;  // pipelines and upscalers still being made
        int64_t meshes = 0;      // distinct ones: prims with the same geometry share one
        int64_t geometryBytes = 0;
        int reshaped = 0;  // meshes given another shape, cut and displaced as they were
        std::shared_ptr<const VtDictionary> aovMetadata;  // null without any
        double denoiseMs = 0.0;
        uint32_t denoisedSamples = 0;  // of the denoised image that is shown; 0 without one
        std::shared_ptr<const VtDictionary> bench;  // a benchmark's times and counts; null otherwise
        // ucr:interactiveCapture: the last interactive frame as it was traced
        // (ucr::InteractiveCaptureView), UCR_INTERACTIVE_CAPTURE_FLOATS a pixel, ids as floats.
        std::shared_ptr<const VtFloatArray> capture;
        int captureWidth = 0;
        int captureHeight = 0;
        uint32_t captureFrame = 0;
    };
    void SetProgress(const Progress& progress);

    // The scene as of now, rebuilt if the scene index changed.
    std::shared_ptr<const ucr::SceneDesc> GetScene(HdRenderIndex* renderIndex, bool named = false,
                                                   HdUcrShutter const& shutter = {}, HdUcrView const& view = {},
                                                   std::string const& workingColorSpace = {}, bool live = false);
    // Current frame number (ucr:frame override if set, else scene globals currentFrame).
    float GetCurrentFrame();
    // Active scene-linear working color space (ucr:renderingColorSpace override, else active
    // RenderSettings prim's renderingColorSpace, else lin_rec709_scene).
    std::string GetRenderingColorSpace();
    // When the camera's shutter is open; closed where motion blur is off.
    HdUcrShutter GetShutter(HdCamera const* camera);
    std::vector<GfMatrix4d> GetCameraMotion(SdfPath const& camera, HdUcrShutter const& shutter);
    // The radius of the camera's lens in world units; 0 for a pinhole, or where depth of field is off.
    float GetLensRadius(HdCamera const* camera);
    // What the camera's exposure makes of the light that reaches it: 1 with ucr:exposureCompensation off.
    float GetExposure(HdCamera const* camera);
    // The back plates the camera shows (hydra/backPlate.h): none with ucr:backPlates off.
    std::vector<HdUcrBackPlate> GetBackPlates(HdCamera const* camera);

    // The final frames' denoiser, made when first asked for; null when there is none, said once.
    ucr::Denoiser* AcquireDenoiser();
    // Where the renderer's own files are.
    static std::string GetResourceDirectory();

private:
    void _Initialize();

    HdSceneIndexBaseRefPtr _terminalSceneIndex;
    HdUcrSceneObserver _sceneObserver;
    bool _readsAhead = false;  // the next render pass only reads the scene

    std::mutex _deviceMutex;
    std::shared_ptr<ucr::Device> _device;
    // One on its way, and what there is to say about it, which is said on the thread that takes it.
    struct _Started
    {
        std::shared_ptr<ucr::Device> device;
        std::string log;
    };
    std::future<_Started> _starting;
    ucr::Backend _startingBackend = ucr::Backend::Auto;
    ucr::Backend _deviceBackend = ucr::Backend::Auto;
    unsigned int _deviceSettingsVersion = ~0u;

    std::unique_ptr<ucr::Denoiser> _denoiser;
    bool _denoiserTried = false;
    bool _hasDrivers = false;

    std::unique_ptr<HdRenderParam> _renderParam;

    mutable std::mutex _progressMutex;
    Progress _progress;
    std::string _backendName;  // of the device in use, under _progressMutex
};

PXR_NAMESPACE_CLOSE_SCOPE
