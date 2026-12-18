// The render delegate. Its Prim classes stay thin: from M1 the scene is read from the terminal
// scene index in Update() (docs/ARCHITECTURE.md §4.2).
#pragma once

#include "device/device.h"
#include "hydra/sceneObserver.h"

#include <pxr/pxr.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/sceneIndex.h>

#include <memory>
#include <mutex>

PXR_NAMESPACE_OPEN_SCOPE

// Settings keys carry the delegate's namespace, so the same names work as attributes on a
// UsdRenderSettings prim (usdcc FINAL_RENDER.md §2.2).
#define HDUCR_SETTINGS_TOKENS             \
    ((backend, "ucr:backend"))            \
    ((maxSamples, "ucr:maxSamples"))      \
    ((maxBounces, "ucr:maxBounces"))      \
    ((frameBudgetMs, "ucr:frameBudgetMs")) \
    ((debugView, "ucr:debugView"))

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
    HdAovDescriptor GetDefaultAovDescriptor(TfToken const& name) const override;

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

    // Hydra 2.0 hooks: the scene is read from the terminal scene index, not from the Prims.
    void SetTerminalSceneIndex(HdSceneIndexBaseRefPtr const& terminalSceneIndex) override;
    void Update() override;

    // The device for the current ucr:backend setting, created or recreated on first use after
    // the setting changes. Called from the render pass.
    ucr::Device* AcquireDevice();

    // Applies the ucr: settings of the scene's active RenderSettings prim, read from the scene
    // index's globals. Called before each render, so the prim works however the application
    // activates it.
    void ApplySceneRenderSettings();

    // The scene as of now, rebuilt if the scene index changed.
    std::shared_ptr<const ucr::SceneDesc> GetScene(HdRenderIndex* renderIndex);

private:
    void _Initialize();

    HdSceneIndexBaseRefPtr _terminalSceneIndex;
    HdUcrSceneObserver _sceneObserver;

    std::mutex _deviceMutex;
    std::unique_ptr<ucr::Device> _device;
    ucr::Backend _deviceBackend = ucr::Backend::Auto;
    unsigned int _deviceSettingsVersion = ~0u;

    std::unique_ptr<HdRenderParam> _renderParam;
};

PXR_NAMESPACE_CLOSE_SCOPE
