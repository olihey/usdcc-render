// The renderSettings Bprim. On OpenUSD 26.08 this is how a UsdRenderSettings prim's attributes
// reach the delegate: the active prim's settings in our namespace become render settings.
// 26.11 forwards them to SetRenderSetting itself (docs/ARCHITECTURE.md §4.3).
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/renderSettings.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcrRenderDelegate;

class HdUcrRenderSettings final : public HdRenderSettings
{
public:
    HdUcrRenderSettings(SdfPath const& id, HdUcrRenderDelegate* renderDelegate);

protected:
    void _Sync(HdSceneDelegate* sceneDelegate,
               HdRenderParam* renderParam,
               const HdDirtyBits* dirtyBits) override;

private:
    HdUcrRenderDelegate* _renderDelegate;
};

PXR_NAMESPACE_CLOSE_SCOPE
