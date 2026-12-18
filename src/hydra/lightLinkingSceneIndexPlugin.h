// Resolves UsdLux light and shadow linking collections into categories for this renderer:
// lights get the category of their collection (HdLightTokens->lightLink, shadowLink; empty for
// everything), geometry the categories it belongs to (HdCategoriesSchema).
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcr_LightLinkingSceneIndexPlugin : public HdSceneIndexPlugin
{
public:
    HdUcr_LightLinkingSceneIndexPlugin();

protected:
    HdSceneIndexBaseRefPtr _AppendSceneIndex(const HdSceneIndexBaseRefPtr& inputScene,
                                             const HdContainerDataSourceHandle& inputArgs) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
