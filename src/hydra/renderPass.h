#pragma once

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/imaging/hd/renderPass.h>

#include <cstdint>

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

    // What the samples in the film were rendered with; any change starts the image again.
    const void* _device = nullptr;
    uint64_t _sceneVersion = 0;
    unsigned int _settingsVersion = ~0u;
    GfMatrix4d _worldToClip;
    float _ndc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int _width = 0;
    int _height = 0;
    uint32_t _samples = 0;
    bool _allStopped = false;  // adaptive sampling stopped every pixel
    // Interactive frames: shown while something changes, and a few more after it stopped, for the
    // upscaler to settle; then the film takes over.
    int _settleFrames = 0;  // still to come
    uint32_t _interactiveFrames = 0;  // so far, for their samples and jitter
    bool _fadeFromInteractive = false;
    double _renderSeconds = 0.0;  // GPU-side time spent on the samples in the film
};

PXR_NAMESPACE_CLOSE_SCOPE
