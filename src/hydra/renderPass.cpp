#include "hydra/renderPass.h"

#include "core/aov.h"
#include "hydra/renderBuffer.h"
#include "hydra/renderDelegate.h"
#include "output/cryptomatte.h"

#include <pxr/base/gf/rect2i.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/base/work/loops.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/tokens.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// What a benchmark reads from the render stats ("bench", docs/BENCHMARKS.md).
template <typename Bench>
std::shared_ptr<const VtDictionary> _BenchStats(Bench const& bench, ucr::Device* device, const ucr::SceneDesc* scene,
                                                uint32_t ablate)
{
    auto stats = std::make_shared<VtDictionary>();
    VtDictionary& d = *stats;
    d["sampleCallMs"] = VtValue(bench.call);
    d["sampleWallMs"] = VtValue(bench.wall);
    d["sampleEncodeMs"] = VtValue(bench.encode);
    d["sampleGpuMs"] = VtValue(bench.gpu);
    d["sampleDeepPaths"] = VtValue(bench.deepPaths);
    VtDictionary passes;
    for (const auto& [name, series] : bench.passes)
    {
        VtDoubleArray whole = series;
        whole.resize(bench.call.size());
        passes[name] = VtValue(whole);
    }
    d["passMs"] = VtValue(passes);
    d["pipelineVariant"] = VtValue(int64_t(bench.variant));
    d["pipelineExact"] = VtValue(bench.inexactSamples == 0);
    d["inexactSamples"] = VtValue(bench.inexactSamples);
    d["ablate"] = VtValue(int64_t(ablate));
    if (scene)
    {
        VtDictionary counts;
        size_t triangles = 0, curves = 0;
        for (const auto& mesh : scene->meshes)
        {
            triangles += mesh->triangles.size() / 3;
            curves += mesh->segments.size();
        }
        counts["meshes"] = VtValue(int64_t(scene->meshes.size()));
        counts["meshTriangles"] = VtValue(int64_t(triangles));
        counts["curveSegments"] = VtValue(int64_t(curves));
        counts["instances"] = VtValue(int64_t(scene->instances.size()));
        counts["materials"] = VtValue(int64_t(scene->materials.size()));
        counts["materialInstructions"] = VtValue(int64_t(scene->materialCode.size()));
        counts["textures"] = VtValue(int64_t(scene->textures.size()));
        counts["lights"] = VtValue(int64_t(scene->lights.size()));
        counts["emitters"] = VtValue(int64_t(scene->emitters.size()));
        counts["volumes"] = VtValue(int64_t(scene->volumeInstances.size()));
        counts["movingInstanceFloats"] = VtValue(int64_t(scene->motion.size()));
        d["scene"] = VtValue(counts);
    }
    UcrPathStats paths;
    if (device->pathStats(&paths))
    {
        const auto series = [](const uint64_t* values, size_t count) {
            VtInt64Array out(count);
            for (size_t i = 0; i < count; ++i)
                out[i] = int64_t(values[i]);
            return VtValue(out);
        };
        VtDictionary p;
        p["paths"] = VtValue(int64_t(paths.paths));
        p["raysByDepth"] = series(paths.rays, UCR_STAT_DEPTHS);
        p["passThroughRays"] = VtValue(int64_t(paths.passThroughRays));
        p["shadowRays"] = VtValue(int64_t(paths.shadowRays));
        p["shadowNearestRays"] = VtValue(int64_t(paths.shadowNearestRays));
        p["surfaceHitsByDepth"] = series(paths.surfaceHits, UCR_STAT_DEPTHS);
        p["materialPrograms"] = VtValue(int64_t(paths.materialPrograms));
        p["materialInstructions"] = VtValue(int64_t(paths.materialInstructions));
        p["opacityPrograms"] = VtValue(int64_t(paths.opacityPrograms));
        p["textureLookups"] = VtValue(int64_t(paths.textureLookups));
        p["lightSamples"] = VtValue(int64_t(paths.lightSamples));
        p["bsdfSamples"] = VtValue(int64_t(paths.bsdfSamples));
        p["hairSamples"] = VtValue(int64_t(paths.hairSamples));
        p["volumeScatters"] = VtValue(int64_t(paths.volumeScatters));
        p["subsurfaceScatters"] = VtValue(int64_t(paths.subsurfaceScatters));
        // miss, depth, roulette, absorbed, other (UCR_STAT_END_*); the paths in none of them ran
        // out of bounces inside a surface.
        p["ends"] = series(paths.ends, UCR_STAT_ENDS);
        p["lengths"] = series(paths.lengths, UCR_STAT_DEPTHS + 1u);
        d["paths"] = VtValue(p);
    }
    return stats;
}

}  // namespace

namespace {

// Interactive frames after the last change, and the film samples that fade in over them.
constexpr int kSettleFrames = 8;
constexpr uint32_t kFadeSamples = 32;

// The side of the blocks of pixels a change is first shown in (ucr:interactivePixelSize): the
// largest of 1, 2, 4, 8 and 16 that is not above the setting.
int PixelSize(int setting)
{
    int size = 1;
    while (size < 16 && size * 2 <= setting)
        size *= 2;
    return size;
}

// The denoised viewport: how long a frame may wait for its first and its last image, and when another
// is worth it: at so many times the samples, or so late. Either way denoising may take only a share of
// the time. Most of what it takes is waiting for the GPU: 14 ms alone are 90 beside the path tracer.
constexpr std::chrono::milliseconds kDenoiseWait(30);
constexpr double kDenoiseGrowth = 1.5, kDenoiseGrowthShare = 0.5;
constexpr double kDenoiseSeconds = 1.0, kDenoiseSecondsShare = 0.2;
// From so many samples on, and for images so far apart, noisy guides are cleaned first.
constexpr uint32_t kCarefulSamples = 8;
constexpr double kCarefulSeconds = 0.3;

void ToneMapRgb(const float* rgba, int width, int height, std::vector<float>& out)
{
    const size_t pixels = size_t(width) * size_t(height);
    out.resize(pixels * 3);
    WorkParallelForN(pixels, [&](size_t begin, size_t end) {
        for (size_t p = begin; p < end; ++p)
            for (size_t c = 0; c < 3; ++c)
            {
                const float x = rgba[p * 4 + c] > 0.0f ? rgba[p * 4 + c] : 0.0f;
                out[p * 3 + c] = x / (1.0f + x);
            }
    }, 4096);
}

// Compares a newly denoised viewport frame against the stored tone-mapped RGB baseline over
// 16x16 tiles, writing the new frame's tone-mapped RGB into currTone for the next checkpoint.
// Stopping only when both the whole-image RMS and the worst 16x16 tile RMS fall below scaled
// noiseThreshold prevents premature convergence when a small glossy/shadow patch is still noisy.
bool DenoisedImagesConverged(std::vector<float> const& prevTone, const float* currRgba, int width, int height,
                             float threshold, std::vector<float>& currTone)
{
    constexpr int kTile = 16;
    const int tilesX = (width + kTile - 1) / kTile;
    const int tilesY = (height + kTile - 1) / kTile;
    const size_t tileCount = size_t(tilesX) * size_t(tilesY);
    currTone.resize(size_t(width) * size_t(height) * 3);
    std::vector<double> tileSum(tileCount, 0.0);
    std::vector<double> tileMax(tileCount, 0.0);
    WorkParallelForN(tileCount, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t)
        {
            const int tx = int(t % size_t(tilesX)) * kTile;
            const int ty = int(t / size_t(tilesX)) * kTile;
            const int xEnd = std::min(tx + kTile, width);
            const int yEnd = std::min(ty + kTile, height);
            double sum = 0.0;
            size_t count = 0;
            for (int y = ty; y < yEnd; ++y)
                for (int x = tx; x < xEnd; ++x)
                {
                    const size_t p = size_t(y) * size_t(width) + size_t(x);
                    for (size_t c = 0; c < 3; ++c)
                    {
                        const float v = currRgba[p * 4 + c] > 0.0f ? currRgba[p * 4 + c] : 0.0f;
                        const float mapped = v / (1.0f + v);
                        currTone[p * 3 + c] = mapped;
                        const double d = double(mapped) - double(prevTone[p * 3 + c]);
                        sum += d * d;
                    }
                    ++count;
                }
            tileSum[t] = sum;
            tileMax[t] = count > 0 ? std::sqrt(sum / double(count * 3)) : 0.0;
        }
    }, 16);
    double totalSum = 0.0, worstTile = 0.0;
    for (size_t t = 0; t < tileCount; ++t)
    {
        totalSum += tileSum[t];
        worstTile = std::max(worstTile, tileMax[t]);
    }
    const double pixels = double(size_t(width) * size_t(height));
    const double imageRms = pixels > 0.0 ? std::sqrt(totalSum / (pixels * 3.0)) : 0.0;
    return imageRms < 0.15 * double(threshold) && worstTile < 0.6 * double(threshold);
}

bool IsAverage(uint32_t type)
{
    return !UCR_AOV_FIRST_SAMPLE_ONLY(type);
}

// One of the film's channels as an image, components floats a pixel.
std::vector<float> ReadChannel(ucr::FilmView const& film, uint32_t channel, uint32_t type, int components)
{
    const size_t pixels = size_t(film.width) * size_t(film.height);
    std::vector<float> image(pixels * size_t(components), 0.0f);
    WorkParallelForN(pixels, [&](size_t begin, size_t end) {
        for (size_t p = begin; p < end; ++p)
        {
            const float count = float(std::max(film.sampleCount(p), 1u));
            if (type == UCR_AOV_SAMPLE_COUNT)
            {
                image[p * size_t(components)] = count;
                continue;
            }
            const float scale = IsAverage(type) ? 1.0f / count : 1.0f;
            const float* from = film.aovs + (p * film.aovCount + channel) * 4;
            for (int c = 0; c < components; ++c)
                image[p * size_t(components) + size_t(c)] = from[c] * scale;
        }
    }, 4096);
    return image;
}

// Two ranks of a Cryptomatte layer: id and coverage, twice.
std::vector<float> ReadCrypto(ucr::FilmView const& film, uint32_t layer, uint32_t rank)
{
    const size_t pixels = size_t(film.width) * size_t(film.height);
    uint32_t layers = 0, place = 0;
    for (uint32_t k = 0; k < UCR_CRYPTO_LAYERS; ++k)
    {
        if (k == layer)
            place = layers;
        layers += film.cryptoMask >> k & 1u;
    }
    std::vector<float> image(pixels * 4, 0.0f);
    WorkParallelForN(pixels, [&](size_t begin, size_t end) {
        for (size_t p = begin; p < end; ++p)
        {
            UcrCryptoSlot slots[UCR_CRYPTO_SLOTS];
            const UcrCryptoSlot* from = film.crypto + (p * layers + place) * UCR_CRYPTO_SLOTS;
            std::copy(from, from + UCR_CRYPTO_SLOTS, slots);
            std::sort(slots, slots + UCR_CRYPTO_SLOTS, [](UcrCryptoSlot const& a, UcrCryptoSlot const& b) {
                return a.weight != b.weight ? a.weight > b.weight : a.id < b.id;
            });
            const float scale = 1.0f / float(std::max(film.sampleCount(p), 1u));
            for (uint32_t i = 0; i < 2u; ++i)
            {
                // An id is the float with the same bits.
                std::memcpy(&image[p * 4 + i * 2], &slots[rank + i].id, sizeof(float));
                image[p * 4 + i * 2 + 1] = slots[rank + i].weight * scale;
            }
        }
    }, 4096);
    return image;
}

}  // namespace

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
    int bufferWidth = 0;
    int bufferHeight = 0;
    for (HdRenderPassAovBinding const& binding : bindings)
    {
        HdRenderBuffer* buffer = binding.renderBuffer;
        if (!buffer)
            buffer = static_cast<HdRenderBuffer*>(GetRenderIndex()->GetBprim(
                HdPrimTypeTokens->renderBuffer, binding.renderBufferId));
        auto* ours = dynamic_cast<HdUcrRenderBuffer*>(buffer);
        buffers.push_back(ours);
        if (ours && bufferWidth == 0)
        {
            bufferWidth = int(ours->GetWidth());
            bufferHeight = int(ours->GetHeight());
        }
    }
    if (bufferWidth <= 0 || bufferHeight <= 0)
        return;

    // The film is the data window (a tile, a crop), in rows from the bottom, as the buffers
    // have them; the window counts its own from the top.
    const GfRect2i wholeBuffer(GfVec2i(0, 0), bufferWidth, bufferHeight);
    GfRect2i dataWindow = wholeBuffer;
    if (const CameraUtilFraming& framing = renderPassState->GetFraming(); framing.IsValid())
        dataWindow = GfRect2i(GfVec2i(framing.dataWindow.GetMinX(),
                                      bufferHeight - 1 - framing.dataWindow.GetMaxY()),
                              framing.dataWindow.GetWidth(), framing.dataWindow.GetHeight());
    const GfRect2i region = dataWindow.GetIntersection(wholeBuffer);
    if (region.IsEmpty())
        return;
    const int width = region.GetWidth();
    const int height = region.GetHeight();

    _renderDelegate->ApplySceneRenderSettings();
    const std::string denoise =
        _renderDelegate->GetRenderSetting<std::string>(HdUcrSettingsTokens->denoise, std::string("off"));
    const bool denoising = denoise == "color" || denoise == "all";

    // The AOVs the film has to gather, each once, and where each binding finds its own.
    std::vector<ucr::AovName> names;
    std::vector<std::string> filmAovs, expressions;
    std::vector<UcrAovChannel> channels;
    uint32_t cryptoMask = 0;
    bool asked = false;  // for more than an interactive frame has
    // An application may say that it can do without light paths while something moves.
    const bool pathsCanWait =
        _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->interactiveLightPaths, false);
    const auto channelOf = [&](ucr::AovName const& aov, std::string const& name) {
        const auto found = std::find(filmAovs.begin(), filmAovs.end(), name);
        if (found != filmAovs.end())
            return size_t(found - filmAovs.begin());
        if (channels.size() >= UCR_MAX_AOVS ||
            (aov.type == UCR_AOV_LPE && expressions.size() >= UCR_MAX_LPES))
            return size_t(UCR_MAX_AOVS);
        uint32_t param = 0;
        if (aov.type == UCR_AOV_PRIMVAR)
            param = ucr::primvarNameId(aov.text);
        else if (aov.type == UCR_AOV_LPE)
        {
            param = uint32_t(expressions.size());
            expressions.push_back(aov.text);
        }
        filmAovs.push_back(name);
        channels.push_back({aov.type, param});
        return channels.size() - 1;
    };
    std::vector<size_t> bindingChannels(bindings.size(), UCR_MAX_AOVS);
    for (size_t i = 0; i < bindings.size(); ++i)
    {
        const std::string& name = bindings[i].aovName.GetString();
        names.push_back(buffers[i] ? ucr::parseAovName(name) : ucr::AovName());
        if (names[i].kind == ucr::AovName::Kind::Channel)
        {
            bindingChannels[i] = channelOf(names[i], name);
            asked = asked || names[i].type != UCR_AOV_LPE || !pathsCanWait;
        }
        else if (names[i].kind == ucr::AovName::Kind::Crypto)
        {
            cryptoMask |= 1u << names[i].layer;
            asked = true;
        }
    }
    const std::string debugView =
        _renderDelegate->GetRenderSetting<std::string>(HdUcrSettingsTokens->debugView, "none");
    // For tests (parity_test): every change is one interactive frame, kept as traced
    // (FrameRequest::interactiveCapture), and the film takes no samples.
    const bool capture = _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->interactiveCapture, false);
    bool viewportDenoise =
        !capture && _renderDelegate->IsForViewport() && region == wholeBuffer && debugView == "none" &&
        _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->viewportDenoise, true) &&
        (!_viewportDenoiser || _viewportDenoiser->state() != ucr::ViewportDenoiser::State::Failed);
    if (!viewportDenoise)
        _viewport = nullptr;
    else if (!_viewportDenoiser)
        _viewportDenoiser = std::make_unique<ucr::ViewportDenoiser>(HdUcrRenderDelegate::GetResourceDirectory());
    const bool guided = denoising || viewportDenoise;
    const size_t albedoChannel = guided ? channelOf(ucr::parseAovName("denoiseAlbedo"), "denoiseAlbedo") : UCR_MAX_AOVS;
    const size_t normalChannel = guided ? channelOf(ucr::parseAovName("denoiseNormal"), "denoiseNormal") : UCR_MAX_AOVS;
    // No room for the guides among so many AOVs.
    if (std::max(albedoChannel, normalChannel) >= UCR_MAX_AOVS)
        viewportDenoise = false;
    // Left out of the film's list, but a change of them starts the image again all the same.
    std::vector<std::string> gathered = filmAovs;
    gathered.push_back("cryptomatte " + std::to_string(cryptoMask));

    // The device starts while the scene is read: neither needs the other.
    _renderDelegate->StartDevice();
    HdCamera const* camera = renderPassState->GetCamera();
    const HdUcrShutter shutter = _renderDelegate->GetShutter(camera);
    // The projection maps the data window to NDC [-1, 1], as Storm's viewport does.
    const float ndc[4] = {2.0f / float(dataWindow.GetWidth()), 2.0f / float(dataWindow.GetHeight()),
                          2.0f * float(region.GetMinX() - dataWindow.GetMinX()) / float(dataWindow.GetWidth()) - 1.0f,
                          2.0f * float(region.GetMinY() - dataWindow.GetMinY()) / float(dataWindow.GetHeight()) - 1.0f};
    const GfMatrix4d worldToClip =
        renderPassState->GetWorldToViewMatrix() * renderPassState->GetProjectionMatrix();
    // Surfaces are refined for a view once it stays, not for every one on the way there.
    HdUcrView view;
    view.worldToClip = worldToClip;
    view.ndcPerPixel = GfVec2f(ndc[0], ndc[1]);
    view.edgePixels = std::max(0.0f, _renderDelegate->GetRenderSetting<float>(HdUcrSettingsTokens->edgePixels, 0.0f));
    if (view == _lastView || view.edgePixels != _refinedView.edgePixels)
        _refinedView = view;
    _lastView = view;
    const auto sceneStart = std::chrono::steady_clock::now();
    const std::string workingColorSpace = _renderDelegate->GetRenderingColorSpace();
    std::shared_ptr<const ucr::SceneDesc> scene =
        _renderDelegate->GetScene(GetRenderIndex(), cryptoMask != 0u, shutter, _refinedView, workingColorSpace,
                                  _renderDelegate->GetRenderSetting<bool>(HdRenderSettingsTokens->enableInteractive, true));
    if (_renderDelegate->HoldScene(camera, shutter))
        return;
    const std::shared_ptr<ucr::Device> device = _renderDelegate->AcquireDevice();
    device->setScene(scene);
    const auto deviceStart = std::chrono::steady_clock::now();
    device->prepareScene();
    const double sceneUpdateMs = std::chrono::duration<double, std::milli>(deviceStart - sceneStart).count();
    const double deviceUpdateMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - deviceStart).count();

    const GfMatrix4d clipToWorld = worldToClip.GetInverse();
    std::vector<float> cameraMotion;
    if (shutter.Moves())
        for (GfMatrix4d const& moved : _renderDelegate->GetCameraMotion(camera->GetId(), shutter))
        {
            const GfMatrix4d there = clipToWorld * moved;
            for (int i = 0; i < 16; ++i)
                cameraMotion.push_back(float(there.data()[i]));
        }

    // A thin lens. At a distance d in front of it, a ray from its edge at radius r to the point in focus
    // at distance f is r * (1 - d / f) from the one through its centre, which is that over d times the
    // projection's scale in NDC.
    float lens[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (const double radius = _renderDelegate->GetLensRadius(camera); radius > 0.0)
    {
        const GfMatrix4d& toClip = renderPassState->GetProjectionMatrix();
        const GfMatrix4d fromClip = toClip.GetInverse();
        for (int plane = 0; plane < 2; ++plane)
        {
            const double d = -fromClip.Transform(GfVec3d(0.0, 0.0, plane == 0 ? -1.0 : 1.0))[2];
            for (int axis = 0; axis < 2; ++axis)
                lens[plane * 2 + axis] =
                    float(radius * toClip[axis][axis] * (1.0 / d - 1.0 / double(camera->GetFocusDistance())));
        }
    }

    // A debug view shows values, not light.
    const float exposure = debugView == "none" ? _renderDelegate->GetExposure(camera) : 1.0f;
    // The camera's back plates, behind the image. They are images already: nothing is traced for them, and
    // the exposure is not for them.
    const std::vector<HdUcrBackPlate> backPlates =
        debugView == "none" ? _renderDelegate->GetBackPlates(camera) : std::vector<HdUcrBackPlate>();

    if (!_lpes || _filmAovs != gathered || _lightGroups != scene->lightGroups)
    {
        std::vector<std::string> errors;
        _lpes = std::make_shared<const ucr::LpeSet>(ucr::compileLpes(expressions, scene->lightGroups, &errors));
        _lightGroups = scene->lightGroups;
        for (std::string const& error : errors)
            TF_WARN("usdcc Render: %s", error.c_str());
        for (size_t i = 0; i < bindings.size(); ++i)
            if (names[i].kind == ucr::AovName::Kind::Channel && bindingChannels[i] >= UCR_MAX_AOVS)
                TF_WARN("usdcc Render: %s is left empty: an image has at most %u AOVs, %u of them light path "
                        "expressions",
                        bindings[i].aovName.GetText(), UCR_MAX_AOVS, UCR_MAX_LPES);
    }
    if (cryptoMask == 0u)
        _aovMetadata = nullptr;
    else if (!_aovMetadata || _metadataVersion != scene->version || _filmAovs != gathered)
    {
        VtDictionary metadata;
        for (uint32_t layer = 0; layer < UCR_CRYPTO_LAYERS; ++layer)
            if (cryptoMask >> layer & 1u)
                for (auto const& [key, value] :
                     ucr::cryptoMetadata(ucr::cryptoLayerName(layer), scene->cryptoNames[layer]))
                    metadata[key] = VtValue(value);
        _aovMetadata = std::make_shared<const VtDictionary>(std::move(metadata));
        _metadataVersion = scene->version;
    }

    const unsigned int settingsVersion = _renderDelegate->GetRenderSettingsVersion();
    const float frame = _renderDelegate->GetCurrentFrame();
    const bool restart = device.get() != _device || scene->version != _sceneVersion ||
                         settingsVersion != _settingsVersion || worldToClip != _worldToClip ||
                         shutter != _shutter || frame != _frame || cameraMotion != _cameraMotion ||
                         !std::equal(lens, lens + 4, _lens) || exposure != _exposure || backPlates != _backPlates ||
                         region != _region || _filmAovs != gathered ||
                         !std::equal(ndc, ndc + 4, _ndc);
    // What changed is the view or the scene of an image already on screen: someone is working
    // on it. (A new size or setting, or the first image, goes to the film at once.)
    const bool edited = restart && device.get() == _device && settingsVersion == _settingsVersion &&
                        region == _region && _filmAovs == gathered;
    if (restart)
    {
        _device = device.get();
        _sceneVersion = scene->version;
        _settingsVersion = settingsVersion;
        _worldToClip = worldToClip;
        _shutter = shutter;
        _frame = frame;
        _cameraMotion = cameraMotion;
        std::copy(lens, lens + 4, _lens);
        _exposure = exposure;
        _backPlates = backPlates;
        std::copy(ndc, ndc + 4, _ndc);
        _region = region;
        _filmAovs = gathered;
        _denoised.clear();
        _denoisedAovs.clear();
        _denoiseMs = 0.0;
        ++_image;
        _viewport = nullptr;
        _viewportSamples = _submittedSamples = 0;
        _viewportCare = _submittedCare = ucr::Denoiser::Care::Quick;
        _submittedFinished = false;
        _denoisedConverged = false;
        _checkTone.clear();
        _checkSamples = 0;
        _checkCare = ucr::Denoiser::Care::Quick;
        _samples = 0;
        _batch = 1;
        _sampleSeconds = 0.0;
        _allStopped = false;
        _renderSeconds = 0.0;
        _settleFrames = 0;
        _fadeFromInteractive = false;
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
    std::copy(worldToClip.data(), worldToClip.data() + 16, request.worldToClip);
    std::copy(clipToWorld.data(), clipToWorld.data() + 16, request.clipToWorld);
    request.frameTime = shutter.Frame();
    request.frame = frame;
    request.cameraMotion = cameraMotion;
    std::copy(lens, lens + 2, request.lensNear);
    std::copy(lens + 2, lens + 4, request.lensFar);
    request.ndcScale[0] = ndc[0];
    request.ndcScale[1] = ndc[1];
    request.ndcOffset[0] = ndc[2];
    request.ndcOffset[1] = ndc[3];
    request.pixelOffset[0] = uint32_t(region.GetMinX());
    request.pixelOffset[1] = uint32_t(region.GetMinY());
    request.maxBounces = maxBounces;
    request.exposure = exposure;
    request.clampIndirect = std::max(
        0.0f, _renderDelegate->GetRenderSetting<float>(HdUcrSettingsTokens->clampIndirect, 10.0f));
    request.fireflyReweight =
        _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->fireflyReweight, false);
    request.pathGuiding = _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->pathGuiding, false);
    request.fastBsdf = _renderDelegate->GetRenderSetting<std::string>(
                           HdUcrSettingsTokens->bsdf, TfGetenv("UCR_BSDF", "fast")) == "fast";
    request.deepPass = _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->deepPass, true);
    static const int deepPassMin = TfGetenvInt("UCR_DEEP_PASS_MIN", int(request.deepPassMin));
    request.deepPassMin = uint32_t(std::max(0, deepPassMin));
    request.seed = uint32_t(std::max(0, _renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->seed, 0)));
    request.glossyFilter = std::clamp(
        _renderDelegate->GetRenderSetting<float>(HdUcrSettingsTokens->glossyFilter, 1.0f), 0.0f, 1.0f);
    request.noiseThreshold = noiseThreshold;
    request.minSamples = minSamples;
    request.maxSamples = maxSamples;
    request.aovs = channels;
    request.lpes = _lpes;
    request.cryptoMask = cryptoMask;
    const GfMatrix4d worldToView = renderPassState->GetWorldToViewMatrix();
    std::copy(worldToView.data(), worldToView.data() + 16, request.worldToView);
    // A plate is what is behind the scene for its camera, in a dome's place.
    request.domeVisibleToCamera = backPlates.empty() && _renderDelegate->GetRenderSetting<bool>(
                                                            HdRenderSettingsTokens->domeLightCameraVisibility, true);
    if (debugView == "shadingNormal")
        request.debugView = UCR_DEBUG_VIEW_SHADING_NORMAL;
    else if (debugView == "geometricNormal")
        request.debugView = UCR_DEBUG_VIEW_GEOMETRIC_NORMAL;
    else if (debugView == "baseColor")
        request.debugView = UCR_DEBUG_VIEW_BASE_COLOR;
    else if (debugView == "sampleCount")
        request.debugView = UCR_DEBUG_VIEW_SAMPLE_COUNT;

    // Interactive frames: on unless the application renders final frames (enableInteractive) or
    // the settings say otherwise. They are traced at one pixel for each block of the pixel size.
    const int pixelSize =
        PixelSize(_renderDelegate->GetRenderSetting<int>(HdUcrSettingsTokens->interactivePixelSize, 2));
    const float scale = 1.0f / float(pixelSize);
    const bool live = _renderDelegate->GetRenderSetting<bool>(HdRenderSettingsTokens->enableInteractive, true);
    const bool interactive =
        request.debugView == UCR_DEBUG_VIEW_NONE && !asked && live &&
        _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->interactiveDenoise, true);
    request.interactiveScale = scale;
    request.interactiveReuse = _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->interactiveReuse, true);
    request.interactiveCache = _renderDelegate->GetRenderSetting<bool>(HdUcrSettingsTokens->interactiveCache, false);
    // Asked for every time, so that they are ready before the first change comes. Until then
    // changes go to the film.
    request.interactiveCapture = capture;
    const bool ready = interactive && device->prepareInteractive(width, height, scale);
    if (capture)
        _settleFrames = restart ? 1 : _settleFrames;
    else if (ready && edited)
        _settleFrames = 1 + kSettleFrames;
    else if (!ready)
        _settleFrames = 0;
    const bool interactiveFrame = _settleFrames > 0;
    // Where a change has no such frames (no denoiser, or none wanted, or an AOV they do not have), the
    // film shows it in blocks of pixels first.
    if (restart)
        _block = edited && live && !capture && !interactiveFrame ? pixelSize : 1;

    // Samples until the time budget is spent, so the viewport stays responsive; at least one
    // per call, so the image always moves on.
    const auto start = std::chrono::steady_clock::now();
    const auto spent = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    bool rendered = false;
    // What the last frame left to be read is gone once the film moves on.
    const auto render = [&](const ucr::FrameRequest& frame) {
        if (!rendered)
            for (HdUcrRenderBuffer* buffer : buffers)
                if (buffer)
                    buffer->SetPending(nullptr);
        return device->render(frame);
    };
    if (interactiveFrame)
    {
        // One frame a call: what moves next is a frame away.
        request.interactive = true;
        request.sampleIndex = _interactiveFrames;
        const GfMatrix4d viewToClip = renderPassState->GetProjectionMatrix();
        std::copy(viewToClip.data(), viewToClip.data() + 16, request.viewToClip);
        if (!render(request))
        {
            // A capture has only this one frame to show: the next call tries again.
            if (capture)
                _converged = false;
            else
                TF_WARN("usdcc Render: the %s backend failed to render an interactive frame",
                        ucr::backendName(device->backend()));
            return;
        }
        ++_interactiveFrames;
        rendered = true;
        --_settleFrames;
        _fadeFromInteractive = true;
    }
    // Where the film is denoised from its first sample on, that image takes over at once. Else the film
    // fades in. The fade ends before any pixel can stop: the finished image is the film's alone.
    if (_samples == 0)
        _fades = _fadeFromInteractive && !(viewportDenoise && _viewportDenoiser->state() == ucr::ViewportDenoiser::State::Ready);
    request.blendSamples =
        _fades ? std::min({kFadeSamples, maxSamples, noiseThreshold > 0.0f ? minSamples : maxSamples}) : 0u;
    // Benchmarks, from the environment rather than the settings: no application should offer them.
    static const int profile = TfGetenvInt("UCR_PROFILE", 0);
    static const uint32_t ablate = uint32_t(TfGetenvInt("UCR_BENCH_ABLATE", 0));
    static const uint32_t featuresOn = uint32_t(TfGetenvInt("UCR_BENCH_FEATURES_ON", 0));
    static const uint32_t featuresOff = uint32_t(TfGetenvInt("UCR_BENCH_FEATURES_OFF", 0));
    static const bool countPaths = TfGetenvBool("UCR_BENCH_COUNT", false);
    static const bool exactPipeline = TfGetenvBool("UCR_BENCH_EXACT", profile > 0);
    static const std::string gpuTrace = TfGetenv("UCR_GPU_TRACE", "");
    static const int gpuTraceSample = TfGetenvInt("UCR_GPU_TRACE_SAMPLE", 8);
    request.profile = profile;
    request.ablate = ablate;
    request.featuresOn = featuresOn;
    request.featuresOff = featuresOff;
    request.countPaths = countPaths;
    request.exactPipeline = exactPipeline;
    if (profile > 0 && _samples == 0)
        _bench = _Bench{};
    // Blocks of pixels: one sample of a film that many times smaller, each of its pixels shown as a
    // block. Their side halves for as long as the frame has the time, the next taking four times
    // this one's, and from call to call once nothing changes; after the last the film starts.
    int shownBlock = 0;
    bool timeLeft = true;
    while (!interactiveFrame && _block > 1 && timeLeft)
    {
        ucr::FrameRequest coarse = request;
        coarse.width = (width + _block - 1) / _block;
        coarse.height = (height + _block - 1) / _block;
        coarse.ndcScale[0] *= float(_block);
        coarse.ndcScale[1] *= float(_block);
        coarse.sampleIndex = 0;
        coarse.samplesPerPixel = 1;
        coarse.blendSamples = 0;
        const double before = spent();
        if (!render(coarse))
        {
            TF_WARN("usdcc Render: the %s backend failed to render a frame", ucr::backendName(device->backend()));
            return;
        }
        rendered = true;
        shownBlock = _block;
        _block /= 2;
        const double after = spent();
        timeLeft = (after + 4.0 * (after - before)) * 1e3 <= double(budgetMs);
    }
    // What this call shows, unless the film itself still had the time.
    const int block = timeLeft ? 1 : shownBlock;
    const bool blockFrame = block > 1;
    while (!capture && !interactiveFrame && !blockFrame && _samples < maxSamples && !_allStopped &&
           !_denoisedConverged)
    {
        request.sampleIndex = _samples;
        // As many at once as the rest of the budget has room for, going by the last ones; not many
        // more than those, as the first samples say little about the next.
        const double before = spent();
        const double room = _sampleSeconds > 0.0 ? (budgetMs * 1e-3 - before) / _sampleSeconds : 1.0;
        const uint32_t most = std::min({device->samplesAtOnce(), _batch * 4u, maxSamples - _samples});
        _batch = uint32_t(std::clamp(room, 1.0, double(most)));
        request.samplesPerPixel = _batch;
        // One sample of the image, or its last where it has fewer.
        request.gpuTrace = !gpuTrace.empty() && int(_samples) == std::min(gpuTraceSample, int(maxSamples) - 1)
                               ? gpuTrace
                               : std::string();
        const auto callStart = std::chrono::steady_clock::now();
        if (!render(request))
        {
            TF_WARN("usdcc Render: the %s backend failed to render a frame",
                    ucr::backendName(device->backend()));
            return;
        }
        if (profile > 0)
        {
            // One entry a sample, also where a call renders several.
            const uint32_t took = std::max(device->samplesRendered(), 1u);
            const double call =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - callStart).count();
            for (uint32_t i = 0; i < took; ++i)
                _bench.call.push_back(call / took);
            if (const ucr::FrameTiming* timing = device->timing())
            {
                _bench.wall.push_back(timing->wallMs);
                _bench.encode.push_back(timing->encodeMs);
                _bench.gpu.push_back(timing->gpuMs);
                _bench.deepPaths.push_back(double(timing->deepPaths));
                _bench.variant = timing->variant;
                _bench.exactVariant = timing->exactVariant;
                _bench.inexactSamples += timing->exactVariant ? 0 : 1;
                for (const ucr::FrameTiming::Pass& pass : timing->passes)
                {
                    auto series = std::find_if(_bench.passes.begin(), _bench.passes.end(),
                                               [&](const auto& have) { return have.first == pass.name; });
                    if (series == _bench.passes.end())
                        series = _bench.passes.emplace(_bench.passes.end(), pass.name, VtDoubleArray());
                    // A pass that does not run with every sample has zeros for the others.
                    series->second.resize(_bench.call.size() - 1);
                    series->second.push_back(pass.ms);
                }
            }
        }
        rendered = true;
        _samples += device->samplesRendered();
        _allStopped = device->activePixels() == 0;
        const double after = spent();
        _sampleSeconds = (after - before) / double(std::max(device->samplesRendered(), 1u));
        if (after * 1e3 >= double(budgetMs))
            break;
    }
    const bool wasConverged = _converged && !restart;
    const bool canFinish = _refinedView == _lastView;
    const bool sampled = _samples >= maxSamples || _allStopped || _denoisedConverged;
    _converged = capture ? _settleFrames == 0 : sampled && canFinish;
    bool newlyDenoised = false;
    if (viewportDenoise && !interactiveFrame && !blockFrame && _samples >= request.blendSamples)
    {
        const bool noisyGuides = std::any_of(lens, lens + 4, [](float axis) { return axis != 0.0f; }) ||
                                 !scene->motion.empty() || !cameraMotion.empty() || !scene->volumeInstances.empty();
        newlyDenoised = _DenoiseViewport(*device, width, height, channels.size(), albedoChannel, normalChannel,
                                         noisyGuides, noiseThreshold, minSamples, canFinish && !denoising,
                                         _converged && !denoising);
        // The image is not finished before it has been denoised for good.
        if (!denoising && _viewportDenoiser->state() != ucr::ViewportDenoiser::State::Failed)
            _converged = (_samples >= maxSamples || _allStopped || _denoisedConverged) && canFinish &&
                         _submittedFinished && _viewport && _viewportSamples == _samples;
    }
    if (denoising && _converged && _denoised.empty() && !channels.empty() && request.debugView == UCR_DEBUG_VIEW_NONE)
        _Denoise(device->film(ucr::kFilmColor | ucr::kFilmAovs), channels, albedoChannel, normalChannel,
                 denoise == "all");
    {
        HdUcrRenderDelegate::Progress progress;
        progress.samples = _samples;
        progress.maxSamples = maxSamples;
        progress.pixels = int64_t(width) * height;
        // The film of a frame in blocks is not the image's: all of that is still to be sampled.
        progress.activePixels = blockFrame ? progress.pixels : device->activePixels();
        progress.seconds = _renderSeconds + spent();
        progress.converged = _converged;
        progress.sceneUpdateMs = sceneUpdateMs;
        progress.deviceUpdateMs = deviceUpdateMs;
        progress.backgroundWork = device->backgroundWork();
        progress.meshes = scene ? int64_t(scene->meshes.size()) : 0;
        progress.geometryBytes = int64_t(device->geometryBytes());
        progress.reshaped = scene ? int(std::count_if(scene->meshes.begin(), scene->meshes.end(),
                                                      [](auto const& mesh) { return mesh->frame != nullptr; }))
                                  : 0;
        progress.aovMetadata = _aovMetadata;
        progress.denoiseMs = _viewport && _denoiseMs == 0.0 ? _viewportDenoiser->milliseconds() : _denoiseMs;
        progress.denoisedSamples = !_denoised.empty() ? _samples : _viewport ? _viewportSamples : 0u;
        if (profile > 0 || countPaths)
            progress.bench = _BenchStats(_bench, device.get(), scene.get(), ablate);
        if (capture && _interactiveFrames > 0)
        {
            const ucr::InteractiveCaptureView kept = device->interactiveCapture();
            if (kept.samples)
            {
                const size_t pixels = size_t(kept.width) * size_t(kept.height);
                auto floats = std::make_shared<VtFloatArray>(pixels * UCR_INTERACTIVE_CAPTURE_FLOATS);
                static_assert(sizeof(UcrInteractiveCapture) == UCR_INTERACTIVE_CAPTURE_FLOATS * sizeof(float),
                              "the capture is floats and ids");
                for (size_t p = 0; p < pixels; ++p)
                {
                    const UcrInteractiveCapture& c = kept.samples[p];
                    float* to = floats->data() + p * UCR_INTERACTIVE_CAPTURE_FLOATS;
                    std::memcpy(to, &c, sizeof(c));
                    to[19] = float(c.primId);
                    to[20] = float(c.instanceId);
                    to[21] = float(c.elementId);
                }
                progress.capture = floats;
                progress.captureWidth = kept.width;
                progress.captureHeight = kept.height;
                progress.captureFrame = _interactiveFrames - 1;
            }
        }
        _renderDelegate->SetProgress(progress);
    }
    if (!interactiveFrame && !blockFrame)
        _renderSeconds += spent();
    static const bool verbose = TfGetenvBool("UCR_VERBOSE", false);
    if (verbose && _converged && !wasConverged)
        TF_STATUS("usdcc Render: %ux%u, %u samples in %.3f s, %.2f ms per sample, %lld pixels "
                  "still sampling",
                  unsigned(width), unsigned(height), _samples, _renderSeconds,
                  1000.0 * _renderSeconds / _samples,
                  (long long)(device->activePixels() < 0 ? int64_t(width) * height : device->activePixels()));
    if (!rendered && !restart && !newlyDenoised)
        return;
    // Before the first denoised image the one of the last interactive frame stays.
    const bool hold = viewportDenoise && !interactiveFrame && _fadeFromInteractive && !_fades && !_viewport &&
                      _viewportDenoiser->state() == ucr::ViewportDenoiser::State::Ready;

    // The film's own images are copied from the device when the buffer is read: most frames on the way to a
    // finished image never are. An interactive frame is for the screen, and its film goes on to be the next.
    // A frame in blocks has a film that many times smaller.
    const auto later = [&](HdUcrRenderBuffer* buffer, uint32_t parts, auto&& write) {
        const auto copy = [device, buffer, region, parts, block, write] {
            const ucr::FilmView film = device->film(parts);
            if (film.width == (region.GetWidth() + block - 1) / block &&
                film.height == (region.GetHeight() + block - 1) / block)
                write(film);
        };
        if (interactiveFrame)
            copy();
        else
            buffer->SetPending(copy);
    };
    const std::shared_ptr<const std::vector<float>> behind =
        _backdrop.Get(backPlates, renderPassState->GetWorldToViewMatrix(), renderPassState->GetProjectionMatrix(), ndc,
                      region.GetWidth(), region.GetHeight(), workingColorSpace);
    for (size_t i = 0; i < bindings.size(); ++i)
    {
        HdUcrRenderBuffer* buffer = buffers[i];
        if (!buffer)
            continue;
        TfToken const& aov = bindings[i].aovName;
        const bool sameSize = int(buffer->GetWidth()) == bufferWidth && int(buffer->GetHeight()) == bufferHeight;
        const bool color = sameSize && aov == HdAovTokens->color;
        const bool lightPath = sameSize && bindingChannels[i] < channels.size() &&
                               channels[bindingChannels[i]].type == UCR_AOV_LPE;
        if ((color || lightPath) && hold)
        {
            buffer->SetConverged(_converged);
            continue;
        }
        buffer->SetPending(nullptr);
        if (restart && region != wholeBuffer)
            buffer->Fill(bindings[i].clearValue);
        if (color && (!_denoised.empty() || _viewport))
            buffer->WriteFloats(!_denoised.empty() ? _denoised.data() : _viewport, region, 4, 1,
                                behind ? behind->data() : nullptr);
        else if (color)
            later(buffer, ucr::kFilmColor,
                  [buffer, region, block, behind](ucr::FilmView const& film) {
                      buffer->WriteFloats(film.color, region, 4, block, behind ? behind->data() : nullptr);
                  });
        else if (lightPath && interactiveFrame)
            buffer->Fill(VtValue(GfVec4f(0.0f)));  // no coverage either: nothing is known here
        else if (sameSize && aov == HdAovTokens->depth)
            later(buffer, ucr::kFilmIds,
                  [buffer, region, block](ucr::FilmView const& film) {
                      buffer->WriteFloats(film.depth, region, 1, block);
                  });
        else if (sameSize &&
                 (aov == HdAovTokens->primId || aov == HdAovTokens->instanceId || aov == HdAovTokens->elementId))
        {
            const auto ids = aov == HdAovTokens->primId       ? &ucr::FilmView::primId
                             : aov == HdAovTokens->instanceId ? &ucr::FilmView::instanceId
                                                              : &ucr::FilmView::elementId;
            later(buffer, ucr::kFilmIds, [buffer, region, ids, block](ucr::FilmView const& film) {
                buffer->WriteInts(film.*ids, region, block);
            });
        }
        else if (sameSize && bindingChannels[i] < channels.size())
        {
            const size_t channel = bindingChannels[i];
            const std::shared_ptr<const std::vector<float>> cleaned =
                channel < _denoisedAovs.size() ? _denoisedAovs[channel] : nullptr;
            const uint32_t type = channels[channel].type;
            const int components = names[i].components;
            if (cleaned)
                buffer->SetPending([buffer, region, cleaned] { buffer->WriteFloats(cleaned->data(), region, 4); });
            else
                later(buffer, ucr::kFilmAovs,
                      [buffer, region, channel, type, components, block](ucr::FilmView const& film) {
                          if (film.aovs && channel < film.aovCount)
                              buffer->WriteFloats(ReadChannel(film, uint32_t(channel), type, components).data(),
                                                  region, components, block);
                      });
        }
        else if (sameSize && names[i].kind == ucr::AovName::Kind::Crypto)
        {
            const uint32_t layer = names[i].layer, rank = names[i].rank;
            later(buffer, ucr::kFilmCrypto, [buffer, region, layer, rank, block](ucr::FilmView const& film) {
                if (film.crypto && (film.cryptoMask >> layer & 1u) != 0u)
                    buffer->WriteFloats(ReadCrypto(film, layer, rank).data(), region, 4, block);
            });
        }
        else
            buffer->Fill(bindings[i].clearValue);
        buffer->SetConverged(_converged);
    }
}

bool HdUcrRenderPass::_DenoiseViewport(ucr::Device const& device, int width, int height, size_t channels, size_t albedo,
                                       size_t normal, bool noisyGuides, float noiseThreshold, uint32_t minSamples,
                                       bool canFinish, bool finished)
{
    using State = ucr::ViewportDenoiser::State;
    using Care = ucr::Denoiser::Care;
    ucr::ViewportDenoiser& denoiser = *_viewportDenoiser;
    bool fresh = false;
    const auto take = [&] {
        const float* image = denoiser.take(_image);
        if (!image || image == _viewport)
            return;
        _viewport = image;
        _viewportSamples = _submittedSamples;
        _viewportCare = _submittedCare;
        fresh = true;
        // Stop early when the denoised image agrees with the last checkpoint across every 16x16
        // tile after at least a 1.4x sample jump. Keeping _checkTone separate from _viewport ensures
        // 1-second "late" refreshes on heavy scenes never reset the baseline before 1.4x is reached.
        if (!finished && !_denoisedConverged && canFinish && noiseThreshold > 0.0f &&
            _viewportCare != Care::Finished)
        {
            const size_t expectedSize = size_t(width) * size_t(height) * 3;
            if (_checkSamples == 0 || _checkCare != _viewportCare || _checkTone.size() != expectedSize)
            {
                if (_viewportSamples >= std::max(minSamples, 16u))
                {
                    ToneMapRgb(image, width, height, _checkTone);
                    _checkSamples = _viewportSamples;
                    _checkCare = _viewportCare;
                }
            }
            else if (_viewportSamples >= std::max(minSamples * 2u, 32u) &&
                     double(_viewportSamples) >= 1.4 * double(_checkSamples))
            {
                std::vector<float> currTone;
                if (DenoisedImagesConverged(_checkTone, image, width, height, noiseThreshold, currTone))
                {
                    _denoisedConverged = true;
                    finished = true;
                    _checkTone.clear();
                    _checkSamples = 0;
                }
                else
                {
                    _checkTone = std::move(currTone);
                    _checkSamples = _viewportSamples;
                }
            }
        }
    };
    // The first image is worth a short wait, and so is the last: there is nothing else to do then.
    const auto wait = [&] { return !_viewport || finished ? kDenoiseWait : std::chrono::milliseconds(0); };
    if (std::max(albedo, normal) >= channels || !denoiser.idle(wait()))
        return false;
    take();
    if (denoiser.state() != State::Ready)
    {
        static bool said = false;
        if (!std::exchange(said, true))
            TF_STATUS("usdcc Render: the viewport is not denoised: %s", denoiser.why().c_str());
        return fresh;
    }

    const auto now = std::chrono::steady_clock::now();
    const double since = std::chrono::duration<double>(now - _submitted).count();
    const double took = denoiser.milliseconds() * 1e-3;
    const bool grown = double(_samples) >= kDenoiseGrowth * double(_submittedSamples) && since * kDenoiseGrowthShare >= took;
    const bool late = _samples > _submittedSamples && since >= kDenoiseSeconds && since * kDenoiseSecondsShare >= took;
    const bool due = _submittedSamples == 0 || grown || late;
    // To clean the guides takes three times as long, so at first more samples gain more.
    const bool careful = _submittedSamples >= kCarefulSamples && since >= kCarefulSeconds;
    if (finished ? _submittedFinished : !due)
        return fresh;
    const ucr::FilmView film = device.film(ucr::kFilmColor | ucr::kFilmAovs);
    if (film.width != width || film.height != height || !film.color || !film.aovs)
        return fresh;
    const ucr::Denoiser::Images* images = denoiser.begin(width, height);
    if (!images)
        return fresh;
    WorkParallelForN(size_t(width) * size_t(height), [&](size_t begin, size_t end) {
        for (size_t p = begin; p < end; ++p)
        {
            const float scale = 1.0f / float(std::max(film.sampleCount(p), 1u));
            const float* aovs = film.aovs + p * film.aovCount * 4;
            for (size_t c = 0; c < 3; ++c)
            {
                images->color[p * 4 + c] = film.color[p * 4 + c];
                images->albedo[p * 4 + c] = aovs[albedo * 4 + c] * scale;
                images->normal[p * 4 + c] = aovs[normal * 4 + c] * scale;
            }
            images->output[p * 4 + 3] = film.color[p * 4 + 3];
        }
    }, 4096);
    _submittedSamples = _samples;
    _submittedFinished = finished;
    _submittedCare = finished ? Care::Finished : noisyGuides && careful ? Care::NoisyGuides : Care::Quick;
    _submitted = now;
    denoiser.submit(_image, _submittedCare);
    if (denoiser.idle(wait()))
        take();
    return fresh;
}

void HdUcrRenderPass::_Denoise(ucr::FilmView const& film, std::vector<UcrAovChannel> const& channels,
                               size_t albedo, size_t normal, bool all)
{
    ucr::Denoiser* denoiser = albedo < channels.size() && normal < channels.size()
                                  ? _renderDelegate->AcquireDenoiser()
                                  : nullptr;
    if (!denoiser || !film.color || !film.aovs)
        return;
    const auto start = std::chrono::steady_clock::now();
    const size_t values = size_t(film.width) * size_t(film.height) * 4;
    std::string why;
    bool ok = denoiser->setGuides(film.width, film.height,
                                  ReadChannel(film, uint32_t(albedo), UCR_AOV_ALBEDO, 4).data(),
                                  ReadChannel(film, uint32_t(normal), UCR_AOV_NORMAL, 4).data(), &why);
    std::vector<float> color(film.color, film.color + values);
    ok = ok && denoiser->denoise(color.data(), &why);
    std::vector<std::shared_ptr<const std::vector<float>>> aovs(channels.size());
    for (size_t c = 0; ok && all && c < channels.size(); ++c)
        if (channels[c].type == UCR_AOV_LPE)
        {
            std::vector<float> image = ReadChannel(film, uint32_t(c), UCR_AOV_LPE, 4);
            ok = denoiser->denoise(image.data(), &why);
            aovs[c] = std::make_shared<const std::vector<float>>(std::move(image));
        }
    if (!ok)
    {
        TF_WARN("usdcc Render: the image is not denoised: %s", why.c_str());
        return;
    }
    _denoised = std::move(color);
    _denoisedAovs = std::move(aovs);
    _denoiseMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

PXR_NAMESPACE_CLOSE_SCOPE
