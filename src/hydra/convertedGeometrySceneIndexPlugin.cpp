#include "hydra/convertedGeometrySceneIndexPlugin.h"

#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/filteringSceneIndex.h>
#include <pxr/imaging/hd/meshSchema.h>
#include <pxr/imaging/hd/overlayContainerDataSource.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/tetMeshSchema.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdsi/nurbsApproximatingSceneIndex.h>
#include <pxr/imaging/hdsi/tetMeshConversionSceneIndex.h>
#include <pxr/imaging/pxOsd/tokens.h>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         ((sceneIndexPluginName, "HdUcr_ConvertedGeometrySceneIndexPlugin")));

namespace {

// OpenUSD's conversion calls the surface of a tet mesh a subdivision surface, which Storm draws as
// its cage. It is one of flat triangles, and refined here it would be round.
class FlatTetSurfaceSceneIndex final : public HdSingleInputFilteringSceneIndexBase
{
public:
    static HdSceneIndexBaseRefPtr New(const HdSceneIndexBaseRefPtr& inputScene)
    {
        return TfCreateRefPtr(new FlatTetSurfaceSceneIndex(inputScene));
    }

    HdSceneIndexPrim GetPrim(const SdfPath& primPath) const override
    {
        HdSceneIndexPrim prim = _GetInputSceneIndex()->GetPrim(primPath);
        // The converted prim is a mesh that still has what it was made from.
        if (prim.primType == HdPrimTypeTokens->mesh && prim.dataSource &&
            prim.dataSource->Get(HdTetMeshSchemaTokens->tetMesh))
        {
            static const HdContainerDataSourceHandle flat = HdRetainedContainerDataSource::New(
                HdMeshSchemaTokens->mesh,
                HdMeshSchema::Builder()
                    .SetSubdivisionScheme(HdRetainedTypedSampledDataSource<TfToken>::New(PxOsdOpenSubdivTokens->none))
                    .Build());
            prim.dataSource = HdOverlayContainerDataSource::New(flat, prim.dataSource);
        }
        return prim;
    }

    SdfPathVector GetChildPrimPaths(const SdfPath& primPath) const override
    {
        return _GetInputSceneIndex()->GetChildPrimPaths(primPath);
    }

protected:
    explicit FlatTetSurfaceSceneIndex(const HdSceneIndexBaseRefPtr& inputScene)
        : HdSingleInputFilteringSceneIndexBase(inputScene)
    {
    }

    void _PrimsAdded(const HdSceneIndexBase&, const HdSceneIndexObserver::AddedPrimEntries& entries) override
    {
        _SendPrimsAdded(entries);
    }
    void _PrimsRemoved(const HdSceneIndexBase&, const HdSceneIndexObserver::RemovedPrimEntries& entries) override
    {
        _SendPrimsRemoved(entries);
    }
    void _PrimsDirtied(const HdSceneIndexBase&, const HdSceneIndexObserver::DirtiedPrimEntries& entries) override
    {
        _SendPrimsDirtied(entries);
    }
};

}  // namespace

// Must match the renderer's displayName in plugInfo.json.
static const char* const kRendererDisplayName = "usdcc Render";

TF_REGISTRY_FUNCTION(TfType)
{
    HdSceneIndexPluginRegistry::Define<HdUcr_ConvertedGeometrySceneIndexPlugin>();
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin)
{
    const HdSceneIndexPluginRegistry::InsertionPhase insertionPhase = 0;
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        kRendererDisplayName, _tokens->sceneIndexPluginName, nullptr, insertionPhase,
        HdSceneIndexPluginRegistry::InsertionOrderAtStart);
}

HdUcr_ConvertedGeometrySceneIndexPlugin::HdUcr_ConvertedGeometrySceneIndexPlugin() = default;

HdSceneIndexBaseRefPtr HdUcr_ConvertedGeometrySceneIndexPlugin::_AppendSceneIndex(
    const HdSceneIndexBaseRefPtr& inputScene,
    const HdContainerDataSourceHandle&)
{
    return HdsiNurbsApproximatingSceneIndex::New(
        FlatTetSurfaceSceneIndex::New(HdsiTetMeshConversionSceneIndex::New(inputScene)));
}

PXR_NAMESPACE_CLOSE_SCOPE
