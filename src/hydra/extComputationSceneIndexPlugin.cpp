#include "hydra/extComputationSceneIndexPlugin.h"

#include <pxr/base/arch/env.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hdsi/extComputationPrimvarPruningSceneIndex.h>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         ((sceneIndexPluginName, "HdUcr_ExtComputationSceneIndexPlugin")));

// Must match the renderer's displayName in plugInfo.json.
static const char* const kRendererDisplayName = "usdcc Render";

TF_REGISTRY_FUNCTION(TfType)
{
    // UsdSkelImaging takes the authored normals of a skinned mesh away and skins them only where
    // this is set, which it is not by default: a polygon mesh then shades flat. It reads it once,
    // as its library loads, which is after this one where the first engine of a process is made
    // with this renderer (usdrecord --renderer). Any other application has to say it itself as
    // it starts, as ucr does: here it would be too late. A value the user set stays, which
    // ArchSetEnv's own switch for that does not do on Windows, where it sets nothing.
    if (!ArchHasEnv("USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS"))
        ArchSetEnv("USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS", "1", true);

    HdSceneIndexPluginRegistry::Define<HdUcr_ExtComputationSceneIndexPlugin>();
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin)
{
    // Before the renderer's other scene indices, which are in phase 0: they see the computed
    // points as they see authored ones.
    const HdSceneIndexPluginRegistry::InsertionPhase insertionPhase = -1;
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        kRendererDisplayName, _tokens->sceneIndexPluginName, nullptr, insertionPhase,
        HdSceneIndexPluginRegistry::InsertionOrderAtStart);
}

HdUcr_ExtComputationSceneIndexPlugin::HdUcr_ExtComputationSceneIndexPlugin() = default;

HdSceneIndexBaseRefPtr HdUcr_ExtComputationSceneIndexPlugin::_AppendSceneIndex(
    const HdSceneIndexBaseRefPtr& inputScene,
    const HdContainerDataSourceHandle&)
{
    return HdSiExtComputationPrimvarPruningSceneIndex::New(inputScene);
}

PXR_NAMESPACE_CLOSE_SCOPE
