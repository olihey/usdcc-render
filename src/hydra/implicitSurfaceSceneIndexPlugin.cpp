#include "hydra/implicitSurfaceSceneIndexPlugin.h"

#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdsi/implicitSurfaceSceneIndex.h>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         ((sceneIndexPluginName, "HdUcr_ImplicitSurfaceSceneIndexPlugin")));

// Must match the renderer's displayName in plugInfo.json.
static const char* const kRendererDisplayName = "usdcc Render";

TF_REGISTRY_FUNCTION(TfType)
{
    HdSceneIndexPluginRegistry::Define<HdUcr_ImplicitSurfaceSceneIndexPlugin>();
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin)
{
    const HdSceneIndexPluginRegistry::InsertionPhase insertionPhase = 0;
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        kRendererDisplayName, _tokens->sceneIndexPluginName, nullptr, insertionPhase,
        HdSceneIndexPluginRegistry::InsertionOrderAtStart);
}

HdUcr_ImplicitSurfaceSceneIndexPlugin::HdUcr_ImplicitSurfaceSceneIndexPlugin() = default;

HdSceneIndexBaseRefPtr HdUcr_ImplicitSurfaceSceneIndexPlugin::_AppendSceneIndex(
    const HdSceneIndexBaseRefPtr& inputScene,
    const HdContainerDataSourceHandle&)
{
    HdDataSourceBaseHandle const toMesh =
        HdRetainedTypedSampledDataSource<TfToken>::New(HdsiImplicitSurfaceSceneIndexTokens->toMesh);
    HdContainerDataSourceHandle const args = HdRetainedContainerDataSource::New(
        HdPrimTypeTokens->sphere, toMesh, HdPrimTypeTokens->cube, toMesh, HdPrimTypeTokens->cone,
        toMesh, HdPrimTypeTokens->cylinder, toMesh, HdPrimTypeTokens->capsule, toMesh,
        HdPrimTypeTokens->plane, toMesh);
    return HdsiImplicitSurfaceSceneIndex::New(inputScene, args);
}

PXR_NAMESPACE_CLOSE_SCOPE
