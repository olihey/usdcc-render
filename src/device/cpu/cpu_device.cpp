#include "device/cpu/cpu_device.h"

#include "core/blue_noise.h"
#include "device/cpu/cpu_textures.h"
#include "device/cpu/embree_scene.h"
#include "device/scene_tables.h"
#include "kernel/film/film.h"
#include "kernel/integrator/interactive.h"

#include <tbb/blocked_range.h>
#include <tbb/blocked_range2d.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <cstring>
#include <thread>
#include <vector>

namespace ucr {
namespace {

struct CpuTracer
{
    const EmbreeScene* scene;
    float time;
    UcrPathStats* stats = nullptr;  // a benchmark's counts (kernel/util/bench.h)

    UcrHit intersect(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL)
    {
        const float o[3] = {origin.x, origin.y, origin.z}, d[3] = {direction.x, direction.y, direction.z};
        const RayHit from = scene->intersect(o, d, tMax, mask, time);
        UcrHit hit;
        hit.t = from.t;
        hit.u = from.u;
        hit.v = from.v;
        hit.instance = from.instance;
        hit.primitive = from.primitive;
        hit.hit = from.hit;
        return hit;
    }
    // For the steps of a walk inside a material: other backends sort threads by what they hit, here
    // there is nothing to sort.
    UcrHit intersectUnsorted(ucr_float3 origin, ucr_float3 direction, float tMax)
    {
        return intersect(origin, direction, tMax);
    }
    void sort(UcrHit&) {}
    bool occluded(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
    {
        const float o[3] = {origin.x, origin.y, origin.z}, d[3] = {direction.x, direction.y, direction.z};
        return scene->occluded(o, d, tMax, mask, time);
    }
};

class CpuDevice final : public Device
{
public:
    Backend backend() const override { return Backend::Cpu; }
    std::string description() const override
    {
        return "CPU, " + std::to_string(std::thread::hardware_concurrency()) + " threads, " + EmbreeScene::name();
    }

    void setScene(std::shared_ptr<const SceneDesc> scene) override
    {
        if (scene)
            _scene = std::move(scene);
    }
    bool prepareScene() override;
    bool render(const FrameRequest& request) override;
    FilmView film(uint32_t parts) const override;
    int64_t activePixels() const override { return _activePixels; }
    InteractiveCaptureView interactiveCapture() const override
    {
        return {_captureWidth, _captureHeight, _capture.empty() ? nullptr : _capture.data()};
    }
    size_t geometryBytes() const override
    {
        size_t bytes = _rays.bytes();
        for (const auto& mesh : _scene->meshes)
            bytes += mesh->blockSize + (mesh->frame ? mesh->frame->blockSize : 0);
        return bytes;
    }
    const FrameTiming* timing() const override { return _timed ? &_timing : nullptr; }
    bool pathStats(UcrPathStats* total) const override
    {
        if (!_counted)
            return false;
        *total = _stats;
        return true;
    }

private:
    void buildTextures();
    void resizeFilm(const FrameRequest& request);
    UcrSceneView sceneView(const UcrFrameParams& params) const;
    bool renderInteractive(const FrameRequest& request);

    std::shared_ptr<const SceneDesc> _scene = std::make_shared<SceneDesc>();
    uint64_t _builtVersion = ~0ull;
    std::shared_ptr<const SceneDesc> _built;  // what the tables point into
    EmbreeScene _rays;
    std::vector<UcrMeshGpu> _meshes;
    std::vector<std::vector<UcrPrimvarGpu>> _primvars;  // of each mesh
    std::vector<UcrInstanceGpu> _instances;
    std::vector<UcrMaterialGpu> _materials;
    std::vector<UcrVolumeGpu> _volumes;
    std::vector<UcrTextureGpu> _textureTable;
    std::vector<CpuTexture> _images;
    std::vector<uint32_t> _cryptoIds;
    SceneCounts _counts;

    int _width = 0;
    int _height = 0;
    std::vector<ucr_float4> _accum, _accumHalf, _color;
    std::vector<float> _depth;
    std::vector<int32_t> _primId, _instanceId, _elementId;
    std::vector<uint32_t> _pixelCount;
    std::vector<uint8_t> _below;
    std::vector<ucr_float4> _cascades;
    int64_t _activePixels = -1;
    std::vector<float> _aovs;
    std::vector<UcrCryptoSlot> _crypto;
    uint32_t _aovCount = 0;
    uint32_t _cryptoMask = 0;

    // Path guiding's grid (kernel/integrator/guiding.h), made the first time a frame asks for it.
    std::vector<uint32_t> _guideKeys;
    std::vector<float> _guideTrain, _guideCounts, _guideModel;

    // Interactive frames: what the frame before saw, for motion and reuse, as on the GPUs.
    bool _interactiveHistory = false;
    int _inputWidth = 0;
    int _inputHeight = 0;
    float _previousWorldToClip[16] = {};
    std::vector<UcrInstanceGpu> _previousInstances;
    uint64_t _previousShadingVersion = 0;
    std::vector<UcrReservoir> _reservoirs[2];  // this frame's and the last one's, by turns
    bool _reuseHistory = false;
    std::vector<UcrInteractiveSample> _traced;
    std::vector<UcrInteractiveCapture> _capture;
    int _captureWidth = 0;
    int _captureHeight = 0;

    // Benchmarks: the last render's time, and what the image's paths did so far.
    FrameTiming _timing;
    bool _timed = false;
    UcrPathStats _stats{};
    bool _counted = false;
    std::mutex _statsMutex;
};

void CpuDevice::buildTextures()
{
    std::vector<const TextureImage*> images;
    _textureTable = textureTable(*_scene, &images);
    _images.clear();
    std::vector<const TextureImage*> known;
    for (size_t i = 0; i < images.size(); ++i)
    {
        if (!images[i])
            continue;
        const size_t at = size_t(std::find(known.begin(), known.end(), images[i]) - known.begin());
        if (at == known.size())
        {
            known.push_back(images[i]);
            _images.push_back({images[i]->pixels(), images[i]->width, images[i]->height, images[i]->format,
                               buildTextureMipChain(*images[i])});
        }
        if (!_images[at].pixels)
            continue;
        _textureTable[i].handle = at;
        _textureTable[i].flags = UCR_TEXTURE_LOADED;
    }
}

bool CpuDevice::prepareScene()
{
    if (_scene->version == _builtVersion && _built)
        return true;
    const SceneDesc& scene = *_scene;
    std::string why;
    if (!_rays.build(scene, &why))
    {
        std::fprintf(stderr, "usdcc-render: %s\n", why.c_str());
#if UCR_HAS_EMBREE
        return false;
#endif
    }
    buildTextures();
    _materials = materialTable(scene);
    _meshes.clear();
    _primvars.assign(scene.meshes.size(), {});
    for (size_t i = 0; i < scene.meshes.size(); ++i)
    {
        const MeshDesc& mesh = *scene.meshes[i];
        for (const MeshDesc::Primvar& from : mesh.primvars)
        {
            UcrPrimvarGpu pv{};
            pv.data = from.data.data();
            pv.name = from.name;
            pv.width = from.width;
            pv.interpolation = from.interpolation;
            _primvars[i].push_back(pv);
        }
        UcrMeshGpu gpu = meshRecord(mesh);
        gpu.positions = mesh.positions.data();
        gpu.normals = mesh.normals.data();
        gpu.triangles = mesh.triangles.data();
        gpu.faceIds = mesh.faceIds.data();
        gpu.primvars = _primvars[i].data();
        gpu.segments = mesh.segments.data();
        gpu.controls = mesh.controls.data();
        _meshes.push_back(gpu);
    }
    _instances.clear();
    _cryptoIds.clear();
    for (const InstanceDesc& inst : scene.instances)
    {
        if (inst.mesh >= scene.meshes.size())
            continue;
        _instances.push_back(instanceRecord(inst, _materials.size()));
        _cryptoIds.insert(_cryptoIds.end(), inst.cryptoIds, inst.cryptoIds + UCR_CRYPTO_LAYERS);
    }
    _volumes.clear();
    for (const VolumeInstanceDesc& inst : scene.volumeInstances)
    {
        const VolumeDesc& volume = *scene.volumes[inst.volume];
        UcrVolumeGpu gpu;
        if (!volumeRecord(volume, inst, &gpu))
            continue;
        gpu.index = volume.index;
        gpu.majorants = volume.majorants;
        gpu.data = volume.data;
        _volumes.push_back(gpu);
    }
    _counts.instances = uint32_t(_instances.size());
    _counts.volumes = uint32_t(_volumes.size());
    _counts.textures = uint32_t(_textureTable.size());
    _counts.cutouts = sceneHasCutouts(_materials);
    _counts.nested = sceneHasPriorities(scene);
    _built = _scene;
    _builtVersion = scene.version;
    return true;
}

void CpuDevice::resizeFilm(const FrameRequest& request)
{
    if (request.width == _width && request.height == _height)
        return;
    _width = request.width;
    _height = request.height;
    const size_t pixels = size_t(_width) * size_t(_height);
    const ucr_float4 nothing(0.0f, 0.0f, 0.0f, 0.0f);
    _accum.assign(pixels, nothing);
    _accumHalf.assign(pixels, nothing);
    _color.assign(pixels, nothing);
    _depth.assign(pixels, 1.0f);
    _primId.assign(pixels, -1);
    _instanceId.assign(pixels, -1);
    _elementId.assign(pixels, -1);
    _pixelCount.assign(pixels, 0u);
    _below.assign(pixels, 0);
}

UcrSceneView CpuDevice::sceneView(const UcrFrameParams& params) const
{
    UcrSceneView scene{};
    scene.meshes = _meshes.data();
    scene.instances = _instances.data();
    scene.materials = _materials.data();
    scene.lights = _scene->lights.data();
    scene.lightData = _scene->lightData.data();
    scene.lightTree = _scene->lightTree.data();
    scene.emitters = _scene->emitters.data();
    scene.materialCode = _scene->materialCode.data();
    scene.materialConstants = _scene->materialConstants.data();
    scene.motion = _scene->motion.data();
    scene.volumes = _volumes.data();
    scene.blueNoise = sobolBlueNoiseTable();
    scene.time = params.frameTime;
    return scene;
}

// An interactive frame as Metal and OptiX trace it (kernel/integrator/interactive.h), with light
// samples reused as there; without a denoiser it is shown as traced, the nearest pixel of it.
bool CpuDevice::renderInteractive(const FrameRequest& request)
{
    resizeFilm(request);
    int inputWidth = 0, inputHeight = 0;
    interactiveSize(request.width, request.height, request.interactiveScale, &inputWidth, &inputHeight);
    if (inputWidth != _inputWidth || inputHeight != _inputHeight)
    {
        _inputWidth = inputWidth;
        _inputHeight = inputHeight;
        _interactiveHistory = _reuseHistory = false;
    }
    UcrFrameParams params = frameParams(request, _scene.get(), _counts);
    interactiveParams(params, inputWidth, inputHeight);
    if (request.interactiveCapture)
        params.flags |= UCR_FRAME_CAPTURE;
    else
        interactiveJitter(request.sampleIndex, params.jitter);
    if (!_interactiveHistory)
    {
        std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
        _previousInstances = _instances;
        _previousShadingVersion = _scene->shadingVersion;
    }
    const bool moved = _previousInstances.size() != _instances.size() ||
                       std::memcmp(_previousInstances.data(), _instances.data(),
                                   _instances.size() * sizeof(UcrInstanceGpu)) != 0;
    std::memcpy(params.previousWorldToClip, _previousWorldToClip, sizeof(_previousWorldToClip));
    params.previousInstanceCount = uint32_t(_previousInstances.size());
    if (_scene->shadingVersion != _previousShadingVersion)
        params.reactive = 0.9f;
    else if (moved)
        params.reactive = 0.3f;

    UcrSceneView scene = sceneView(params);
    scene.blueNoise = nullptr;
    const size_t traced = size_t(inputWidth) * size_t(inputHeight);
    const bool reuse = request.interactiveReuse && (_scene->infiniteLightCount > 0 || !_scene->emitters.empty());
    if (reuse)
    {
        for (std::vector<UcrReservoir>& r : _reservoirs)
            if (r.size() != traced)
            {
                r.assign(traced, UcrReservoir{});
                _reuseHistory = false;
            }
        scene.reuse.now = _reservoirs[0].data();
        scene.reuse.before = _reservoirs[1].data();
        scene.reuse.previousInstances = _previousInstances.data();
        // Samples name lights by their place in the scene, and their weights are for the lights as
        // they were.
        scene.reuse.history = _reuseHistory && _interactiveHistory && _scene->shadingVersion == _previousShadingVersion;
        scene.reuse.candidates = 4;
        scene.reuse.neighbours = 1;
        scene.reuse.radius = 16.0f;
        scene.reuse.countLimit = 20.0f;
    }

    _traced.resize(traced);
    const tbb::blocked_range2d<uint32_t> tiles(0, params.height, 16, 0, params.width, 16);
    tbb::parallel_for(tiles, [&](const tbb::blocked_range2d<uint32_t>& tile) {
        CpuTracer tracer{&_rays, params.frameTime};
        CpuTextures textures{_textureTable.data(), uint32_t(_textureTable.size()), _images.data()};
        UcrSceneView here = scene;
        for (uint32_t y = tile.rows().begin(); y != tile.rows().end(); ++y)
            for (uint32_t x = tile.cols().begin(); x != tile.cols().end(); ++x)
            {
                const uint32_t pixel = y * params.width + x;
                if (reuse)
                {
                    here.reuse.x = x;
                    here.reuse.y = y;
                    _reservoirs[0][pixel].count = 0.0f;  // until a surface has one
                }
                UcrAovPixel aov;
                aov.frame = nullptr;
                aov.pixel = pixel;
                _traced[pixel] = ucr_interactive_pixel(params, here, tracer, textures, aov, _previousInstances.data(), x, y);
            }
    });
    if (request.interactiveCapture)
    {
        _capture.resize(traced);
        for (size_t p = 0; p < traced; ++p)
            ucr_interactive_capture(&_capture[p], _traced[p]);
        _captureWidth = inputWidth;
        _captureHeight = inputHeight;
    }

    // Shown as traced: each pixel of the film takes the one it is in, without the frame's jitter.
    tbb::parallel_for(0, _height, [&](int y) {
        for (int x = 0; x < _width; ++x)
        {
            const float u = (float(x) + 0.5f) / float(_width) - params.jitter[0] / float(inputWidth);
            const float v = (float(y) + 0.5f) / float(_height) - params.jitter[1] / float(inputHeight);
            const int lx = std::clamp(int(u * float(inputWidth)), 0, inputWidth - 1);
            const int ly = std::clamp(int(v * float(inputHeight)), 0, inputHeight - 1);
            const UcrInteractiveSample& s = _traced[size_t(ly) * size_t(inputWidth) + size_t(lx)];
            const size_t pixel = size_t(y) * size_t(_width) + size_t(x);
            _color[pixel] = ucr_float4(std::max(s.color.x, 0.0f), std::max(s.color.y, 0.0f), std::max(s.color.z, 0.0f),
                                       s.color.w);
            _depth[pixel] = s.depth;
            _primId[pixel] = s.primId;
            _instanceId[pixel] = s.instanceId;
            _elementId[pixel] = s.elementId;
        }
    });

    if (reuse)
        std::swap(_reservoirs[0], _reservoirs[1]);
    _reuseHistory = reuse;
    _interactiveHistory = true;
    _previousShadingVersion = _scene->shadingVersion;
    std::memcpy(_previousWorldToClip, params.worldToClip, sizeof(_previousWorldToClip));
    if (moved)
        _previousInstances = _instances;
    _activePixels = -1;
    return true;
}

bool CpuDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0 || !prepareScene())
        return false;
    _timed = false;
    if (request.interactive)
        return renderInteractive(request);
    const auto renderStart = std::chrono::steady_clock::now();
    resizeFilm(request);
    const UcrFrameParams params = frameParams(request, _scene.get(), _counts);
    if (request.sampleIndex == 0)
    {
        _stats = UcrPathStats{};
        _counted = false;
    }
    const bool counting = request.countPaths;
    _counted = _counted || counting;

    UcrAovFrame aovs = aovFrame(request);
    const bool gathering = aovs.channelCount > 0u || aovs.cryptoLayers > 0u;
    const size_t pixels = size_t(_width) * size_t(_height);
    _aovs.resize(pixels * aovs.channelCount * 4);
    _crypto.resize(pixels * aovs.cryptoLayers * UCR_CRYPTO_SLOTS);
    _aovCount = aovs.channelCount;
    _cryptoMask = aovs.cryptoMask;
    aovs.film = _aovs.data();
    aovs.crypto = _crypto.data();
    aovs.cryptoIds = _cryptoIds.data();
    if (request.lpes)
    {
        aovs.lpeNext = request.lpes->next.data();
        aovs.lpeAccept = request.lpes->accept.data();
    }

    UcrSceneView scene = sceneView(params);
    if (request.pathGuiding)
    {
        const size_t cells = UCR_GUIDE_CELLS;
        _guideKeys.resize(cells);
        _guideTrain.resize(cells * UCR_GUIDE_STATS);
        _guideCounts.resize(cells * 2);
        _guideModel.resize(cells * UCR_GUIDE_MODEL);
        scene.guide.keys = _guideKeys.data();
        scene.guide.train = _guideTrain.data();
        scene.guide.counts = _guideCounts.data();
        scene.guide.model = _guideModel.data();
        const GuideStep step = guideStep(params);
        if (step == GuideStep::Clear)
        {
            std::fill(_guideKeys.begin(), _guideKeys.end(), 0u);
            std::fill(_guideTrain.begin(), _guideTrain.end(), 0.0f);
            std::fill(_guideCounts.begin(), _guideCounts.end(), 0.0f);
        }
        if (step != GuideStep::None)
            tbb::parallel_for(0u, UCR_GUIDE_CELLS, [&](uint32_t cell) {
                if (step == GuideStep::Clear)
                    ucr_guide_reset(_guideModel.data(), cell);
                else
                    ucr_guide_build(_guideKeys.data(), _guideTrain.data(), _guideCounts.data(), _guideModel.data(),
                                    cell);
            });
    }

    if (request.fireflyReweight)
        _cascades.resize(pixels * UCR_FIREFLY_CASCADES);
    UcrFilm film;
    film.accum = _accum.data();
    film.accumHalf = _accumHalf.data();
    film.color = _color.data();
    film.depth = _depth.data();
    film.primId = _primId.data();
    film.instanceId = _instanceId.data();
    film.elementId = _elementId.data();
    film.pixelCount = _pixelCount.data();
    film.cascades = request.fireflyReweight ? _cascades.data() : nullptr;
    const tbb::blocked_range2d<uint32_t> tiles(0, params.height, 16, 0, params.width, 16);
    tbb::parallel_for(tiles, [&](const tbb::blocked_range2d<uint32_t>& tile) {
        CpuTracer tracer{&_rays, params.frameTime};
        CpuTextures textures{_textureTable.data(), uint32_t(_textureTable.size()), _images.data()};
        // A benchmark's counts: each tile's own, added to the image's when the tile is done.
        UcrPathStats counts{};
        if (counting)
            tracer.stats = textures.stats = &counts;
        for (uint32_t y = tile.rows().begin(); y != tile.rows().end(); ++y)
            for (uint32_t x = tile.cols().begin(); x != tile.cols().end(); ++x)
            {
                UcrAovPixel aov;
                aov.frame = gathering ? &aovs : nullptr;
                aov.pixel = y * params.width + x;
                ucr_film_pixel(params, scene, tracer, textures, aov, film, x, y);
            }
        if (counting)
        {
            static_assert(sizeof(UcrPathStats) % sizeof(uint64_t) == 0, "the counts are all 64 bit");
            const std::lock_guard<std::mutex> lock(_statsMutex);
            const uint64_t* from = reinterpret_cast<const uint64_t*>(&counts);
            uint64_t* to = reinterpret_cast<uint64_t*>(&_stats);
            for (size_t i = 0; i < UCR_STAT_COUNTERS; ++i)
                to[i] += from[i];
        }
    });

    if (request.fireflyReweight && params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT)
        tbb::parallel_for(tiles, [&](const tbb::blocked_range2d<uint32_t>& tile) {
            for (uint32_t y = tile.rows().begin(); y != tile.rows().end(); ++y)
                for (uint32_t x = tile.cols().begin(); x != tile.cols().end(); ++x)
                    ucr_reweight_pixel(params, _accum.data(), _pixelCount.data(), _cascades.data(), _color.data(), x, y);
        });

    if (checksNoise(params))
    {
        tbb::parallel_for(size_t(0), pixels, [&](size_t p) {
            _below[p] = ucr_pixel_below(params, _accum[p], _accumHalf[p], _pixelCount[p]) ? 1 : 0;
        });
        std::atomic<int64_t> active{0};
        tbb::parallel_for(tiles, [&](const tbb::blocked_range2d<uint32_t>& tile) {
            int64_t here = 0;
            for (uint32_t y = tile.rows().begin(); y != tile.rows().end(); ++y)
                for (uint32_t x = tile.cols().begin(); x != tile.cols().end(); ++x)
                {
                    uint32_t& count = _pixelCount[size_t(y) * params.width + x];
                    if ((count & UCR_PIXEL_STOPPED) != 0u)
                        continue;
                    if (ucr_pixel_stops(params, _below.data(), x, y))
                        count |= UCR_PIXEL_STOPPED;
                    else
                        ++here;
                }
            active += here;
        });
        _activePixels = active;
    }
    else if (params.sampleIndex == 0)
        _activePixels = params.noiseThreshold > 0.0f ? int64_t(pixels) : -1;
    _timed = request.profile > 0;
    if (_timed)
    {
        _timing = FrameTiming{};
        _timing.wallMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - renderStart).count();
    }
    return true;
}

FilmView CpuDevice::film(uint32_t /*parts*/) const
{
    static_assert(sizeof(ucr_float4) == 4 * sizeof(float), "colours are four floats");
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.color = _color.empty() ? nullptr : &_color[0].x;
    view.depth = _depth.data();
    view.primId = _primId.data();
    view.instanceId = _instanceId.data();
    view.elementId = _elementId.data();
    view.pixelCount = _pixelCount.data();
    view.aovs = _aovCount > 0 ? _aovs.data() : nullptr;
    view.aovCount = _aovCount;
    view.crypto = _cryptoMask ? _crypto.data() : nullptr;
    view.cryptoMask = _cryptoMask;
    return view;
}

}  // namespace

std::unique_ptr<Device> createCpuDevice()
{
    return std::make_unique<CpuDevice>();
}

}  // namespace ucr
