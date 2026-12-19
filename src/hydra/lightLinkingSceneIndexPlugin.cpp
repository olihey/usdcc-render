#include "hydra/lightLinkingSceneIndexPlugin.h"

#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdsi/lightLinkingSceneIndex.h>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         ((sceneIndexPluginName, "HdUcr_LightLinkingSceneIndexPlugin")));

// Must match the renderer's displayName in plugInfo.json.
static const char* const kRendererDisplayName = "usdcc Render";

TF_REGISTRY_FUNCTION(TfType)
{
    HdSceneIndexPluginRegistry::Define<HdUcr_LightLinkingSceneIndexPlugin>();
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin)
{
    // After the implicit surfaces became meshes.
    const HdSceneIndexPluginRegistry::InsertionPhase insertionPhase = 1;
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        kRendererDisplayName, _tokens->sceneIndexPluginName, nullptr, insertionPhase,
        HdSceneIndexPluginRegistry::InsertionOrderAtStart);
}

HdUcr_LightLinkingSceneIndexPlugin::HdUcr_LightLinkingSceneIndexPlugin() = default;

HdSceneIndexBaseRefPtr HdUcr_LightLinkingSceneIndexPlugin::_AppendSceneIndex(
    const HdSceneIndexBaseRefPtr& inputScene,
    const HdContainerDataSourceHandle&)
{
    const auto tokens = [](VtArray<TfToken> const& list) {
        return HdRetainedTypedSampledDataSource<VtArray<TfToken>>::New(list);
    };
    HdContainerDataSourceHandle const args = HdRetainedContainerDataSource::New(
        HdsiLightLinkingSceneIndexTokens->lightPrimTypes,
        tokens({HdPrimTypeTokens->distantLight, HdPrimTypeTokens->rectLight, HdPrimTypeTokens->diskLight,
                HdPrimTypeTokens->sphereLight, HdPrimTypeTokens->cylinderLight, HdPrimTypeTokens->domeLight}),
        HdsiLightLinkingSceneIndexTokens->lightFilterPrimTypes, tokens({HdPrimTypeTokens->lightFilter}),
        HdsiLightLinkingSceneIndexTokens->geometryPrimTypes,
        tokens({HdPrimTypeTokens->mesh, HdPrimTypeTokens->sphere, HdPrimTypeTokens->cube, HdPrimTypeTokens->cone,
                HdPrimTypeTokens->cylinder, HdPrimTypeTokens->capsule, HdPrimTypeTokens->plane,
                HdPrimTypeTokens->basisCurves, HdPrimTypeTokens->points}));
    return HdsiLightLinkingSceneIndex::New(inputScene, args);
}

PXR_NAMESPACE_CLOSE_SCOPE
