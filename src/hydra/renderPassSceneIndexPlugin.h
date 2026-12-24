// Applies the collections of the active UsdRenderPass (HdSceneGlobalsSchema's activeRenderPassPrim)
// for this renderer:
//   prune             takes prims away. OpenUSD does that itself from 26.11 on.
//   renderVisibility  prims outside it are invisible.
//   cameraVisibility  prims outside it are not seen by camera rays, all others still meet them.
//   matte             prims in it hold out what is behind them.
// They are about the stage: lights the application adds (the camera light, a fallback dome) stay.
// Visibility goes where Hydra has it: HdVisibilitySchema, or the instancer's mask for native instances.
// The other two are in a container of our own, HdUcrRenderPassTokens->ucrRenderPass: a bool each, of a
// prim or a point instancer as a whole, or an array with one for each native instance. It also says
// which prims are hidden by the pass rather than by the stage.
#pragma once

#include <pxr/pxr.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>

PXR_NAMESPACE_OPEN_SCOPE

#define HDUCR_RENDER_PASS_TOKENS \
    (ucrRenderPass)              \
    (hidden)                     \
    (cameraHidden)               \
    (matte)

TF_DECLARE_PUBLIC_TOKENS(HdUcrRenderPassTokens, , HDUCR_RENDER_PASS_TOKENS);

class HdUcr_RenderPassSceneIndexPlugin : public HdSceneIndexPlugin
{
public:
    HdUcr_RenderPassSceneIndexPlugin();

protected:
    HdSceneIndexBaseRefPtr _AppendSceneIndex(const HdSceneIndexBaseRefPtr& inputScene,
                                             const HdContainerDataSourceHandle& inputArgs) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
