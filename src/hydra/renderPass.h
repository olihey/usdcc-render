#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/renderPass.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcrRenderDelegate;

class HdUcrRenderPass final : public HdRenderPass
{
public:
    HdUcrRenderPass(HdRenderIndex* index,
                    HdRprimCollection const& collection,
                    HdUcrRenderDelegate* renderDelegate);
    ~HdUcrRenderPass() override;

    bool IsConverged() const override { return _converged; }

protected:
    void _Execute(HdRenderPassStateSharedPtr const& renderPassState,
                  TfTokenVector const& renderTags) override;

private:
    HdUcrRenderDelegate* _renderDelegate;
    bool _converged = false;
};

PXR_NAMESPACE_CLOSE_SCOPE
