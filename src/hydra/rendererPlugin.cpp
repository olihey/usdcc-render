#include "hydra/rendererPlugin.h"

#include "hydra/renderDelegate.h"

#include <pxr/imaging/hd/rendererPluginRegistry.h>

PXR_NAMESPACE_OPEN_SCOPE

TF_REGISTRY_FUNCTION(TfType)
{
    HdRendererPluginRegistry::Define<HdUcrRendererPlugin>();
}

HdRenderDelegate* HdUcrRendererPlugin::CreateRenderDelegate()
{
    return new HdUcrRenderDelegate();
}

HdRenderDelegate* HdUcrRendererPlugin::CreateRenderDelegate(HdRenderSettingsMap const& settingsMap)
{
    return new HdUcrRenderDelegate(settingsMap);
}

void HdUcrRendererPlugin::DeleteRenderDelegate(HdRenderDelegate* renderDelegate)
{
    delete renderDelegate;
}

bool HdUcrRendererPlugin::IsSupported(HdRendererCreateArgsSchema const&, std::string*) const
{
    return true;
}

PXR_NAMESPACE_CLOSE_SCOPE
