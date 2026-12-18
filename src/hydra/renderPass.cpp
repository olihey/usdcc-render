#include "hydra/renderPass.h"

#include "hydra/renderBuffer.h"
#include "hydra/renderDelegate.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/tokens.h>

PXR_NAMESPACE_OPEN_SCOPE

HdUcrRenderPass::HdUcrRenderPass(HdRenderIndex* index,
                                 HdRprimCollection const& collection,
                                 HdUcrRenderDelegate* renderDelegate)
    : HdRenderPass(index, collection)
    , _renderDelegate(renderDelegate)
{
}

HdUcrRenderPass::~HdUcrRenderPass() = default;

void HdUcrRenderPass::_Execute(HdRenderPassStateSharedPtr const& renderPassState,
                               TfTokenVector const&)
{
    _converged = false;

    // Every buffer is resolved from its binding; the frame size is the first buffer's.
    HdRenderPassAovBindingVector const& bindings = renderPassState->GetAovBindings();
    std::vector<HdUcrRenderBuffer*> buffers;
    buffers.reserve(bindings.size());
    int width = 0;
    int height = 0;
    for (HdRenderPassAovBinding const& binding : bindings)
    {
        HdRenderBuffer* buffer = binding.renderBuffer;
        if (!buffer)
            buffer = static_cast<HdRenderBuffer*>(GetRenderIndex()->GetBprim(
                HdPrimTypeTokens->renderBuffer, binding.renderBufferId));
        auto* ours = dynamic_cast<HdUcrRenderBuffer*>(buffer);
        buffers.push_back(ours);
        if (ours && width == 0)
        {
            width = int(ours->GetWidth());
            height = int(ours->GetHeight());
        }
    }
    if (width <= 0 || height <= 0)
        return;

    ucr::Device* device = _renderDelegate->AcquireDevice();
    const VtValue colorSetting = _renderDelegate->GetRenderSetting(HdUcrSettingsTokens->debugColor);
    const GfVec3f color =
        colorSetting.IsHolding<GfVec3f>() ? colorSetting.UncheckedGet<GfVec3f>() : GfVec3f(0.0f);

    ucr::FrameRequest request;
    request.width = width;
    request.height = height;
    request.clearColor[0] = color[0];
    request.clearColor[1] = color[1];
    request.clearColor[2] = color[2];
    request.clearColor[3] = 1.0f;
    if (!device->render(request))
    {
        TF_WARN("usdcc Render: the %s backend failed to render a frame",
                ucr::backendName(device->backend()));
        return;
    }
    const ucr::FilmView film = device->film();

    for (size_t i = 0; i < bindings.size(); ++i)
    {
        HdUcrRenderBuffer* buffer = buffers[i];
        if (!buffer)
            continue;
        TfToken const& aov = bindings[i].aovName;
        const bool sameSize = int(buffer->GetWidth()) == film.width &&
                              int(buffer->GetHeight()) == film.height;
        if (sameSize && aov == HdAovTokens->color)
            buffer->WriteFloats(film.color, film.width, film.height, 4);
        else if (sameSize && aov == HdAovTokens->depth)
            buffer->WriteFloats(film.depth, film.width, film.height, 1);
        else if (sameSize && aov == HdAovTokens->primId)
            buffer->WriteInts(film.primId, film.width, film.height);
        else if (aov == HdAovTokens->instanceId || aov == HdAovTokens->elementId)
            buffer->Fill(VtValue(-1));
        else
            buffer->Fill(bindings[i].clearValue);
        buffer->SetConverged(true);
    }
    _converged = true;
}

PXR_NAMESPACE_CLOSE_SCOPE
