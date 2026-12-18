#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/rendererPlugin.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcrRendererPlugin final : public HdRendererPlugin
{
public:
    HdUcrRendererPlugin() = default;
    ~HdUcrRendererPlugin() override = default;

    HdRenderDelegate* CreateRenderDelegate() override;
    HdRenderDelegate* CreateRenderDelegate(HdRenderSettingsMap const& settingsMap) override;
    void DeleteRenderDelegate(HdRenderDelegate* renderDelegate) override;

    // Always true: where Metal is missing the delegate falls back to the CPU backend.
    bool IsSupported(HdRendererCreateArgsSchema const& rendererCreateArgs,
                     std::string* reasonWhyNot = nullptr) const override;
};

PXR_NAMESPACE_CLOSE_SCOPE
