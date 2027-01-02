#pragma once

#include "core/lpe.h"
#include "device/device.h"
#include "hydra/sceneObserver.h"
#include "hydra/shutter.h"
#include "output/viewport_denoiser.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/imaging/hd/renderPass.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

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
    // Fills _denoised from the finished film, and with all its light path AOVs.
    void _Denoise(ucr::FilmView const& film, std::vector<UcrAovChannel> const& channels, size_t albedo,
                  size_t normal, bool all);

    // Hands the film to the viewport's denoiser when it is time to, and takes what came out of it. True
    // when that is an image not shown yet.
    bool _DenoiseViewport(ucr::Device const& device, int width, int height, size_t channels, size_t albedo,
                          size_t normal, bool noisyGuides, float noiseThreshold, uint32_t minSamples, bool canFinish,
                          bool finished);

    HdUcrRenderDelegate* _renderDelegate;
    bool _converged = false;
    HdUcrView _lastView, _refinedView;  // of the last frame, and what surfaces are refined for

    // What the samples in the film were rendered with; any change starts the image again.
    const void* _device = nullptr;
    uint64_t _sceneVersion = 0;
    unsigned int _settingsVersion = ~0u;
    GfMatrix4d _worldToClip;
    HdUcrShutter _shutter;
    float _frame = 0.0f;
    float _lens[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // FrameRequest::lensNear and lensFar
    float _exposure = 1.0f;                     // FrameRequest::exposure
    std::vector<HdUcrBackPlate> _backPlates;    // the camera's, of the image now rendering
    HdUcrBackdrop _backdrop;                    // and what they show behind it
    std::vector<float> _cameraMotion;  // ucr::FrameRequest::cameraMotion
    float _ndc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    GfRect2i _region;  // of the buffers, that the film is
    uint32_t _samples = 0;
    uint32_t _batch = 1;          // the samples the last call asked the device for at once
    double _sampleSeconds = 0.0;  // what each of them took
    bool _allStopped = false;  // adaptive sampling stopped every pixel
    // Interactive frames: shown while something changes, and a few more after it stopped, for the
    // upscaler to settle; then the film takes over.
    int _settleFrames = 0;  // still to come
    uint32_t _interactiveFrames = 0;  // so far, for their samples and jitter
    bool _fadeFromInteractive = false;
    bool _fades = false;  // the film does, over it
    // Without them a change is shown in blocks of pixels, which halve until the film starts: the side
    // of the next, 1 once the film is what there is to render.
    int _block = 1;
    // The AOVs the film gathers besides colour, depth and ids, by name.
    std::vector<std::string> _filmAovs;
    std::vector<std::string> _lightGroups;  // the expressions were compiled for these
    std::shared_ptr<const ucr::LpeSet> _lpes;
    // Cryptomatte's manifests, of the scene version they were made from.
    std::shared_ptr<const VtDictionary> _aovMetadata;
    uint64_t _metadataVersion = 0;
    // The finished image denoised: the colour, then each channel of the film that was.
    std::vector<float> _denoised;
    std::vector<std::shared_ptr<const std::vector<float>>> _denoisedAovs;
    double _denoiseMs = 0.0;
    // The image denoised while it converges (docs/ARCHITECTURE.md §11.5).
    std::unique_ptr<ucr::ViewportDenoiser> _viewportDenoiser;  // once a viewport wants one
    uint64_t _image = 0;                // counts restarts, to tell their denoised images apart
    const float* _viewport = nullptr;   // the last that came out, null before the first
    uint32_t _viewportSamples = 0;      // it was made from
    ucr::Denoiser::Care _viewportCare = ucr::Denoiser::Care::Quick;
    uint32_t _submittedSamples = 0;     // handed over last
    ucr::Denoiser::Care _submittedCare = ucr::Denoiser::Care::Quick;
    bool _submittedFinished = false;
    bool _denoisedConverged = false;    // denoised viewport converged within noiseThreshold
    std::vector<float> _checkTone;      // tone-mapped RGB baseline for convergence check (survives 1s refreshes)
    uint32_t _checkSamples = 0;         // samples in _checkTone
    ucr::Denoiser::Care _checkCare = ucr::Denoiser::Care::Quick;
    std::chrono::steady_clock::time_point _submitted;
    double _renderSeconds = 0.0;  // GPU-side time spent on the samples in the film

    // Benchmarks (UCR_PROFILE, docs/BENCHMARKS.md): the time of every sample of the image, in
    // milliseconds. call is Device::render() as timed here; wall, encode and gpu are the device's own
    // (ucr::FrameTiming); passes are the GPU's passes of a frame, by name.
    struct _Bench
    {
        VtDoubleArray call, wall, encode, gpu;
        VtDoubleArray deepPaths;  // FrameTiming::deepPaths, not a time
        std::vector<std::pair<std::string, VtDoubleArray>> passes;
        uint64_t variant = 0;
        bool exactVariant = true;
        int inexactSamples = 0;  // samples a stand-in pipeline rendered
    };
    _Bench _bench;
};

PXR_NAMESPACE_CLOSE_SCOPE
