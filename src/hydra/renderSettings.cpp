#include "hydra/renderSettings.h"

#include "hydra/renderDelegate.h"

#include <pxr/base/tf/stringUtils.h>

PXR_NAMESPACE_OPEN_SCOPE

HdUcrRenderSettings::HdUcrRenderSettings(SdfPath const& id, HdUcrRenderDelegate* renderDelegate)
    : HdRenderSettings(id)
    , _renderDelegate(renderDelegate)
{
}

void HdUcrRenderSettings::_Sync(HdSceneDelegate*, HdRenderParam*, const HdDirtyBits*)
{
    if (!IsActive())
        return;
    for (auto const& [key, value] : GetNamespacedSettings())
        if (TfStringStartsWith(key, "ucr:"))
            _renderDelegate->SetRenderSetting(TfToken(key), value);
}

PXR_NAMESPACE_CLOSE_SCOPE
