#include "hydra/renderPass.h"

#include "hydra/renderBuffer.h"
#include "hydra/renderDelegate.h"

#include <pxr/base/gf/rect2i.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/tokens.h>

#include <algorithm>
#include <chrono>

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

    _renderDelegate->ApplySceneRenderSettings();
    ucr::Device* device = _renderDelegate->AcquireDevice();
    std::shared_ptr<const ucr::SceneDesc> scene = _renderDelegate->GetScene(GetRenderIndex());
    device->setScene(scene);

    // The projection maps the data window to NDC [-1, 1], as Storm's viewport does; film rows
    // run bottom-up, like the data window's.
    const CameraUtilFraming& framing = renderPassState->GetFraming();
    GfRect2i dataWindow(GfVec2i(0, 0), width, height);
    if (framing.IsValid())
        dataWindow = framing.dataWindow;
    const float ndc[4] = {2.0f / float(dataWindow.GetWidth()), 2.0f / float(dataWindow.GetHeight()),
                          -1.0f - 2.0f * float(dataWindow.GetMinX()) / float(dataWindow.GetWidth()),
                          -1.0f - 2.0f * float(dataWindow.GetMinY()) / float(dataWindow.GetHeight())};
    const GfMatrix4d worldToClip =
        renderPassState->GetWorldToViewMatrix() * renderPassState->GetProjectionMatrix();

    const unsigned int settingsVersion = _renderDelegate->GetRenderSettingsVersion();
    const bool restart = device != _device || scene->version != _sceneVersion ||
                         settingsVersion != _settingsVersion || worldToClip != _worldToClip ||
                         width != _width || height != _height ||
                         !std::equal(ndc, ndc + 4, _ndc);
    if (restart)
    {
        _device = device;
        _sceneVersion = scene->version;
        _settingsVersion = settingsVersion;
        _worldToClip = worldToClip;
        std::copy(ndc, ndc + 4, _ndc);
        _width = width;
        _height = height;
        _samples = 0;
        _allStopped = false;
        _renderSeconds = 0.0;
    }

    const uint32_t maxSamples =
        uint32_t(std::max(1, _renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->maxSamples, 256)));
    const uint32_t maxBounces =
        uint32_t(std::max(0, _renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->maxBounces, 8)));
    const int budgetMs = _renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->frameBudgetMs, 33);
    const float noiseThreshold = std::max(
        0.0f, _renderDelegate->GetRenderSetting<float>(HdUcrSettingsTokens->noiseThreshold, 0.01f));
    const uint32_t minSamples =
        uint32_t(std::max(1, _renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->minSamples, 16)));

    ucr::FrameRequest request;
    request.width = width;
    request.height = height;
    const GfMatrix4d clipToWorld = worldToClip.GetInverse();
    std::copy(worldToClip.data(), worldToClip.data() + 16, request.worldToClip);
    std::copy(clipToWorld.data(), clipToWorld.data() + 16, request.clipToWorld);
    request.ndcScale[0] = ndc[0];
    request.ndcScale[1] = ndc[1];
    request.ndcOffset[0] = ndc[2];
    request.ndcOffset[1] = ndc[3];
    request.maxBounces = maxBounces;
    request.clampIndirect = std::max(
        0.0f, _renderDelegate->GetRenderSetting<float>(HdUcrSettingsTokens->clampIndirect, 10.0f));
    request.pathGuiding = _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->pathGuiding, false);
    request.seed = uint32_t(std::max(0, _renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->seed, 0)));
    request.glossyFilter = std::clamp(
        _renderDelegate->GetRenderSetting<float>(HdUcrSettingsTokens->glossyFilter, 1.0f), 0.0f, 1.0f);
    request.noiseThreshold = noiseThreshold;
    request.minSamples = minSamples;
    request.maxSamples = maxSamples;
    request.domeVisibleToCamera = _renderDelegate->GetRenderSetting<bool>(
        HdRenderSettingsTokens->domeLightCameraVisibility, true);
    const std::string debugView =
        _renderDelegate->GetRenderSetting<std::string>(HdUcrSettingsTokens->debugView, "none");
    if (debugView == "shadingNormal")
        request.debugView = UCR_DEBUG_VIEW_SHADING_NORMAL;
    else if (debugView == "geometricNormal")
        request.debugView = UCR_DEBUG_VIEW_GEOMETRIC_NORMAL;
    else if (debugView == "baseColor")
        request.debugView = UCR_DEBUG_VIEW_BASE_COLOR;
    else if (debugView == "sampleCount")
        request.debugView = UCR_DEBUG_VIEW_SAMPLE_COUNT;

    // Samples until the time budget is spent, so the viewport stays responsive; at least one
    // per call, so the image always moves on.
    const auto start = std::chrono::steady_clock::now();
    bool rendered = false;
    while (_samples < maxSamples && !_allStopped)
    {
        request.sampleIndex = _samples;
        request.samplesPerPixel = 1;
        if (!device->render(request))
        {
            TF_WARN("usdcc Render: the %s backend failed to render a frame",
                    ucr::backendName(device->backend()));
            return;
        }
        rendered = true;
        _samples += request.samplesPerPixel;
        _allStopped = device->activePixels() == 0;
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >= budgetMs)
            break;
    }
    const bool wasConverged = _converged && !restart;
    _converged = _samples >= maxSamples || _allStopped;
    {
        HdUcrRenderDelegate::Progress progress;
        progress.samples = _samples;
        progress.maxSamples = maxSamples;
        progress.activePixels = device->activePixels();
        progress.pixels = int64_t(width) * height;
        progress.seconds = _renderSeconds + std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        progress.converged = _converged;
        _renderDelegate->SetProgress(progress);
    }
    _renderSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    if (verbose && _converged && !wasConverged)
        TF_STATUS("usdcc Render: %ux%u, %u samples in %.3f s, %.2f ms per sample, %lld pixels "
                  "still sampling",
                  unsigned(width), unsigned(height), _samples, _renderSeconds,
                  1000.0 * _renderSeconds / _samples,
                  (long long)(device->activePixels() < 0 ? int64_t(width) * height : device->activePixels()));
    if (!rendered && !restart)
        return;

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
        else if (sameSize && aov == HdAovTokens->instanceId)
            buffer->WriteInts(film.instanceId, film.width, film.height);
        else if (sameSize && aov == HdAovTokens->elementId)
            buffer->WriteInts(film.elementId, film.width, film.height);
        else
            buffer->Fill(bindings[i].clearValue);
        buffer->SetConverged(_converged);
    }
}

PXR_NAMESPACE_CLOSE_SCOPE
