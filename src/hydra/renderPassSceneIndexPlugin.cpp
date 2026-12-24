#include "hydra/renderPassSceneIndexPlugin.h"

#include <pxr/imaging/hd/collectionExpressionEvaluator.h>
#include <pxr/imaging/hd/collectionsSchema.h>
#include <pxr/imaging/hd/filteringSceneIndex.h>
#include <pxr/imaging/hd/instancedBySchema.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/overlayContainerDataSource.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneGlobalsSchema.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/sceneIndexPrimView.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hdsi/renderPassPruneSceneIndex.h>
#include <pxr/usdImaging/usdImaging/collectionPredicateLibrary.h>

#include <algorithm>
#include <array>
#include <optional>

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PUBLIC_TOKENS(HdUcrRenderPassTokens, HDUCR_RENDER_PASS_TOKENS);

TF_DEFINE_PRIVATE_TOKENS(_tokens,
                         (renderVisibility)
                         (cameraVisibility)
                         // UsdImagingUsdPrimInfoSchema's, which every prim of a stage has.
                         ((usdPrimInfo, "__usdPrimInfo"))
                         ((sceneIndexPluginName, "HdUcr_RenderPassSceneIndexPlugin")));

// Must match the renderer's displayName in plugInfo.json.
static const char* const kRendererDisplayName = "usdcc Render";

TF_REGISTRY_FUNCTION(TfType)
{
    HdSceneIndexPluginRegistry::Define<HdUcr_RenderPassSceneIndexPlugin>();
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin)
{
    // After procedurals (phase 2) have made their prims, as Storm's does it.
    const HdSceneIndexPluginRegistry::InsertionPhase insertionPhase = 4;
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        kRendererDisplayName, _tokens->sceneIndexPluginName, nullptr, insertionPhase,
        HdSceneIndexPluginRegistry::InsertionOrderAtStart);
}

namespace {

// What a pass does to a prim, by one collection each.
enum Rule
{
    Hide,        // outside renderVisibility
    HideCamera,  // outside cameraVisibility
    Matte,       // in matte
    RuleCount
};

VtArray<SdfPath> InstanceLocations(HdSceneIndexPrim const& prim)
{
    if (prim.primType == HdPrimTypeTokens->instancer)
        if (HdPathArrayDataSourceHandle paths =
                HdInstancerTopologySchema::GetFromParent(prim.dataSource).GetInstanceLocations())
            return paths->GetTypedValue(0.0f);
    return {};
}

// Prototypes are not where the stage has them, so no collection can mean them.
bool IsPrototype(HdSceneIndexPrim const& prim)
{
    HdPathArrayDataSourceHandle paths = HdInstancedBySchema::GetFromParent(prim.dataSource).GetPaths();
    return paths && !paths->GetTypedValue(0.0f).empty();
}

// Whether a light is the stage's, or a procedural's in it. The application's are made by Hydra's task
// controller, where no collection can name them.
bool IsStageLight(HdSceneIndexBaseRefPtr const& sceneIndex, SdfPath const& path)
{
    for (SdfPath at = path; at.IsPrimPath(); at = at.GetParentPath())
        if (const HdContainerDataSourceHandle prim = sceneIndex->GetPrim(at).dataSource;
            prim && prim->Get(_tokens->usdPrimInfo))
            return true;
    return false;
}

struct PassState
{
    HdSceneIndexBaseRefPtr scene;
    SdfPath path;
    std::array<SdfPathExpression, RuleCount> expressions;
    // Empty for a rule that touches nothing. As for Storm and RenderMan that is also one whose
    // collection is empty.
    std::array<std::optional<HdCollectionExpressionEvaluator>, RuleCount> collections;

    bool Any() const { return collections[Hide] || collections[HideCamera] || collections[Matte]; }

    bool Applies(Rule rule, SdfPath const& at) const
    {
        return collections[rule]->Match(at) == (rule == Matte);
    }

    // Whether a rule applies to all of a prim. Not to instancers made of native instances, whose
    // paths are not the stage's either: their instances are looked at one by one.
    bool AppliesToPrim(Rule rule, SdfPath const& at, HdSceneIndexPrim const& prim) const
    {
        if (!collections[rule] || !prim.dataSource)
            return false;
        if (HdPrimTypeIsLight(prim.primType))
            return rule != Matte && Applies(rule, at) && !IsPrototype(prim) && IsStageLight(scene, at);
        const bool instancer = prim.primType == HdPrimTypeTokens->instancer;
        if (!instancer && !HdPrimTypeIsGprim(prim.primType))
            return false;
        return Applies(rule, at) && !(instancer && !InstanceLocations(prim).empty()) && !IsPrototype(prim);
    }

    // And to which native instances of an instancer; empty for none.
    VtArray<bool> AppliesToInstances(Rule rule, HdSceneIndexPrim const& prim) const
    {
        if (!collections[rule] || !prim.dataSource)
            return {};
        const VtArray<SdfPath> locations = InstanceLocations(prim);
        if (locations.empty() || IsPrototype(prim))
            return {};
        VtArray<bool> applies(locations.size(), false);
        bool any = false;
        for (size_t i = 0; i < locations.size(); ++i)
            if (Applies(rule, locations[i]))
                applies[i] = any = true;
        return any ? applies : VtArray<bool>();
    }
};

TF_DECLARE_WEAK_AND_REF_PTRS(RenderPassSceneIndex);

class RenderPassSceneIndex : public HdSingleInputFilteringSceneIndexBase
{
public:
    using AddedPrimEntries = HdSceneIndexObserver::AddedPrimEntries;
    using RemovedPrimEntries = HdSceneIndexObserver::RemovedPrimEntries;
    using DirtiedPrimEntries = HdSceneIndexObserver::DirtiedPrimEntries;

    static RenderPassSceneIndexRefPtr New(HdSceneIndexBaseRefPtr const& input)
    {
        return TfCreateRefPtr(new RenderPassSceneIndex(input));
    }

    // All prims are wrapped, also while no pass is active: whoever holds on to one's data source
    // then sees what a later pass does to it.
    HdSceneIndexPrim GetPrim(SdfPath const& path) const override;
    SdfPathVector GetChildPrimPaths(SdfPath const& path) const override
    {
        return _GetInputSceneIndex()->GetChildPrimPaths(path);
    }

    PassState const& Pass() const { return _pass; }

protected:
    explicit RenderPassSceneIndex(HdSceneIndexBaseRefPtr const& input) : HdSingleInputFilteringSceneIndexBase(input)
    {
        SetDisplayName("usdcc Render: render pass");
        DirtiedPrimEntries none;
        _ReadPass(&none);
    }

    void _PrimsAdded(HdSceneIndexBase const&, AddedPrimEntries const& entries) override
    {
        DirtiedPrimEntries changed;
        if (_ConcernsPass(entries))
            _ReadPass(&changed);
        _populated = true;
        _SendPrimsAdded(entries);
        _SendPrimsDirtied(changed);
    }
    void _PrimsRemoved(HdSceneIndexBase const&, RemovedPrimEntries const& entries) override
    {
        DirtiedPrimEntries changed;
        if (std::any_of(entries.begin(), entries.end(),
                        [&](auto const& entry) { return _pass.path.HasPrefix(entry.primPath); }))
            _ReadPass(&changed);
        _SendPrimsRemoved(entries);
        _SendPrimsDirtied(changed);
    }
    void _PrimsDirtied(HdSceneIndexBase const&, DirtiedPrimEntries const& entries) override
    {
        DirtiedPrimEntries changed;
        if (_ConcernsPass(entries))
            _ReadPass(&changed);
        _SendPrimsDirtied(entries);
        _SendPrimsDirtied(changed);
    }

private:
    // The scene globals, which name the pass, are the root's.
    template <typename Entries>
    bool _ConcernsPass(Entries const& entries) const
    {
        return std::any_of(entries.begin(), entries.end(), [&](auto const& entry) {
            return entry.primPath.IsAbsoluteRootPath() || entry.primPath == _pass.path;
        });
    }

    // Reads the active pass, and says which prims it changes from what the last one made of them.
    void _ReadPass(DirtiedPrimEntries* changed);

    PassState _pass;
    bool _populated = false;  // before that nobody has seen a prim to hear of a change
};

class RenderPassDataSource : public HdContainerDataSource
{
public:
    HD_DECLARE_DATASOURCE(RenderPassDataSource);

    TfTokenVector GetNames() override
    {
        TfTokenVector names = _prim.dataSource->GetNames();
        if (_sceneIndex && _sceneIndex->Pass().Any())
            names.push_back(HdUcrRenderPassTokens->ucrRenderPass);
        return names;
    }

    HdDataSourceBaseHandle Get(TfToken const& name) override
    {
        if (!_sceneIndex)
            return nullptr;
        PassState const& pass = _sceneIndex->Pass();
        if (name == HdUcrRenderPassTokens->ucrRenderPass)
        {
            const HdDataSourceBaseHandle hidden = _Flag(pass, Hide), cameraHidden = _Flag(pass, HideCamera),
                                         matte = _Flag(pass, Matte);
            if (!hidden && !cameraHidden && !matte)
                return nullptr;
            return HdRetainedContainerDataSource::New(HdUcrRenderPassTokens->hidden, hidden,
                                                      HdUcrRenderPassTokens->cameraHidden, cameraHidden,
                                                      HdUcrRenderPassTokens->matte, matte);
        }
        if (name == HdVisibilitySchema::GetSchemaToken() && pass.AppliesToPrim(Hide, _path, _prim))
            return HdVisibilitySchema::Builder()
                .SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(false))
                .Build();
        if (name == HdInstancerTopologySchema::GetSchemaToken())
            if (const VtArray<bool> hidden = pass.AppliesToInstances(Hide, _prim); !hidden.empty())
            {
                VtArray<bool> mask;
                HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(_prim.dataSource);
                if (HdBoolArrayDataSourceHandle before = topology.GetMask())
                    mask = before->GetTypedValue(0.0f);
                mask.resize(hidden.size(), true);
                for (size_t i = 0; i < hidden.size(); ++i)
                    if (hidden[i])
                        mask[i] = false;
                return HdOverlayContainerDataSource::New(
                    HdInstancerTopologySchema::Builder()
                        .SetMask(HdRetainedTypedSampledDataSource<VtArray<bool>>::New(mask))
                        .Build(),
                    topology.GetContainer());
            }
        return _prim.dataSource->Get(name);
    }

private:
    RenderPassDataSource(RenderPassSceneIndexConstPtr const& sceneIndex, SdfPath const& path,
                         HdSceneIndexPrim const& prim)
        : _sceneIndex(sceneIndex), _path(path), _prim(prim)
    {
    }

    HdDataSourceBaseHandle _Flag(PassState const& pass, Rule rule) const
    {
        if (pass.AppliesToPrim(rule, _path, _prim))
            return HdRetainedTypedSampledDataSource<bool>::New(true);
        if (const VtArray<bool> instances = pass.AppliesToInstances(rule, _prim); !instances.empty())
            return HdRetainedTypedSampledDataSource<VtArray<bool>>::New(instances);
        return nullptr;
    }

    const RenderPassSceneIndexConstPtr _sceneIndex;
    const SdfPath _path;
    const HdSceneIndexPrim _prim;
};

HdSceneIndexPrim RenderPassSceneIndex::GetPrim(SdfPath const& path) const
{
    HdSceneIndexPrim prim = _GetInputSceneIndex()->GetPrim(path);
    if (prim.dataSource && (prim.primType == HdPrimTypeTokens->instancer || HdPrimTypeIsGprim(prim.primType) ||
                            HdPrimTypeIsLight(prim.primType)))
        prim.dataSource = RenderPassDataSource::New(TfCreateWeakPtr(this), path, prim);
    return prim;
}

void RenderPassSceneIndex::_ReadPass(DirtiedPrimEntries* changed)
{
    const HdSceneIndexBaseRefPtr input = _GetInputSceneIndex();
    PassState before;
    std::swap(before, _pass);
    _pass.scene = input;
    if (HdPathDataSourceHandle active = HdSceneGlobalsSchema::GetFromSceneIndex(input).GetActiveRenderPassPrim())
        _pass.path = active->GetTypedValue(0.0f);
    if (!_pass.path.IsEmpty())
    {
        HdCollectionsSchema collections =
            HdCollectionsSchema::GetFromParent(input->GetPrim(_pass.path).dataSource);
        const TfToken names[RuleCount] = {_tokens->renderVisibility, _tokens->cameraVisibility,
                                          HdUcrRenderPassTokens->matte};
        for (int rule = 0; collections && rule < RuleCount; ++rule)
        {
            HdPathExpressionDataSourceHandle members =
                collections.GetCollection(names[rule]).GetMembershipExpression();
            if (!members)
                continue;
            SdfPathExpression& expression = _pass.expressions[rule];
            expression = members->GetTypedValue(0.0f);
            // Everything is visible unless the pass says otherwise: nothing to look at then.
            if (expression.IsEmpty() || (rule != Matte && expression == SdfPathExpression::Everything()))
                continue;
            _pass.collections[rule] =
                HdCollectionExpressionEvaluator(input, expression, UsdImagingGetCollectionPredicateLibrary());
        }
    }
    if (before.expressions == _pass.expressions || !_populated)
        return;

    static const HdDataSourceLocator flags(HdUcrRenderPassTokens->ucrRenderPass);
    for (SdfPath const& path : HdSceneIndexPrimView(input))
    {
        const HdSceneIndexPrim prim = input->GetPrim(path);
        const auto differs = [&](Rule rule) {
            return before.AppliesToPrim(rule, path, prim) != _pass.AppliesToPrim(rule, path, prim);
        };
        const auto instancesDiffer = [&](Rule rule) {
            return before.AppliesToInstances(rule, prim) != _pass.AppliesToInstances(rule, prim);
        };
        HdDataSourceLocatorSet locators;
        if (differs(Hide))
            locators.insert(HdVisibilitySchema::GetDefaultLocator());
        if (instancesDiffer(Hide))
            locators.insert(HdInstancerTopologySchema::GetDefaultLocator());
        if (differs(HideCamera) || differs(Matte) || instancesDiffer(HideCamera) || instancesDiffer(Matte))
            locators.insert(flags);
        if (!locators.IsEmpty())
            changed->push_back({path, locators});
    }
}

}  // namespace

HdUcr_RenderPassSceneIndexPlugin::HdUcr_RenderPassSceneIndexPlugin() = default;

HdSceneIndexBaseRefPtr HdUcr_RenderPassSceneIndexPlugin::_AppendSceneIndex(const HdSceneIndexBaseRefPtr& inputScene,
                                                                           const HdContainerDataSourceHandle&)
{
#if PXR_VERSION < 2611
    // OpenUSD registers it for every renderer later on, before procedurals run.
    return RenderPassSceneIndex::New(HdsiRenderPassPruneSceneIndex::New(inputScene));
#else
    return RenderPassSceneIndex::New(inputScene);
#endif
}

PXR_NAMESPACE_CLOSE_SCOPE
