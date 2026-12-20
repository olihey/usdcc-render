#include "device/cpu/cpu_device.h"

#include "core/blue_noise.h"
#include "device/cpu/embree_scene.h"
#include "device/scene_tables.h"
#include "kernel/film/film.h"
#include "kernel/scene/texture_lookup.h"

#include <tbb/blocked_range.h>
#include <tbb/blocked_range2d.h>
#include <tbb/parallel_for.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace ucr {
namespace {

struct CpuTracer
{
    const EmbreeScene* scene;
    float time;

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
    bool occluded(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
    {
        const float o[3] = {origin.x, origin.y, origin.z}, d[3] = {direction.x, direction.y, direction.z};
        return scene->occluded(o, d, tMax, mask, time);
    }
};

// The texels of a texture; UcrTextureGpu::handle is one's index.
struct CpuTexture
{
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    int width = 0;
    int height = 0;
    TextureImage::Format format = TextureImage::Format::Rgba8;

    // Four floats, as the GPU's formats read: grey as (g, g, g, 1), grey and alpha as (g, g, g, a).
    void fetch(int x, int y, float out[4]) const
    {
        static const std::array<float, 256> srgb = [] {
            std::array<float, 256> table;
            for (int i = 0; i < 256; ++i)
            {
                const float c = float(i) / 255.0f;
                table[size_t(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            }
            return table;
        }();
        const size_t texel = size_t(y) * size_t(width) + size_t(x);
        const uint8_t* bytes = pixels->data();
        const auto byte = [&](size_t i) { return float(bytes[i]) / 255.0f; };
        const auto half = [&](size_t i) {
            uint16_t h;
            std::memcpy(&h, bytes + i * 2, 2);
            return ucr_half(h);
        };
        const auto grey = [&](float g, float a) {
            out[0] = out[1] = out[2] = g;
            out[3] = a;
        };
        switch (format)
        {
        case TextureImage::Format::R8: return grey(byte(texel), 1.0f);
        case TextureImage::Format::R8Srgb: return grey(srgb[bytes[texel]], 1.0f);
        case TextureImage::Format::Rg8: return grey(byte(texel * 2), byte(texel * 2 + 1));
        case TextureImage::Format::R16Float: return grey(half(texel), 1.0f);
        case TextureImage::Format::Rg16Float: return grey(half(texel * 2), half(texel * 2 + 1));
        case TextureImage::Format::Rgba8:
            for (size_t c = 0; c < 4; ++c)
                out[c] = byte(texel * 4 + c);
            return;
        case TextureImage::Format::Rgba8Srgb:
            for (size_t c = 0; c < 3; ++c)
                out[c] = srgb[bytes[texel * 4 + c]];
            out[3] = byte(texel * 4 + 3);
            return;
        case TextureImage::Format::Rgba16Float:
            for (size_t c = 0; c < 4; ++c)
                out[c] = half(texel * 4 + c);
            return;
        case TextureImage::Format::Rgba32Float: std::memcpy(out, bytes + texel * 16, 16); return;
        }
    }
};

int wrapTexel(int64_t i, int size, uint32_t edges)
{
    if (edges == UCR_ADDRESS_PERIODIC)
        return int((i % size + size) % size);
    if (edges == UCR_ADDRESS_MIRROR)
    {
        const int64_t period = 2 * int64_t(size), m = (i % period + period) % period;
        return int(m < size ? m : period - 1 - m);
    }
    return int(std::min<int64_t>(std::max<int64_t>(i, 0), size - 1));
}

struct CpuTextures
{
    const UcrTextureGpu* table;
    uint32_t count;
    const CpuTexture* images;

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, float* out)
    {
        if (!(std::isfinite(u) && std::isfinite(v)) || !ucr_find_texels(table, count, id, u, v, addrU, addrV))
            return false;
        const uint32_t edges =
            addrU == addrV && (addrU == UCR_ADDRESS_PERIODIC || addrU == UCR_ADDRESS_MIRROR) ? addrU : UCR_ADDRESS_CLAMP;
        if (edges == UCR_ADDRESS_CLAMP)
        {
            u = ucr_wrap(u, addrU);
            v = ucr_wrap(v, addrV);
        }
        // Between the four texels round the point, whose centres are at half steps.
        const CpuTexture& image = images[table[id].handle];
        const float x = u * float(image.width) - 0.5f, y = v * float(image.height) - 0.5f;
        const float fx = x - std::floor(x), fy = y - std::floor(y);
        const int64_t x0 = int64_t(std::floor(x)), y0 = int64_t(std::floor(y));
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < 4; ++k)
        {
            const int right = k & 1, up = k >> 1;
            float texel[4];
            image.fetch(wrapTexel(x0 + right, image.width, edges), wrapTexel(y0 + up, image.height, edges), texel);
            const float w = (right ? fx : 1.0f - fx) * (up ? fy : 1.0f - fy);
            for (int c = 0; c < 4; ++c)
                sum[c] += texel[c] * w;
        }
        std::copy(sum, sum + 4, out);
        return true;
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
    FilmView film() const override;
    int64_t activePixels() const override { return _activePixels; }
    size_t geometryBytes() const override
    {
        size_t bytes = _rays.bytes();
        for (const auto& mesh : _scene->meshes)
            bytes += mesh->blockSize;
        return bytes;
    }

private:
    void buildTextures();
    void resizeFilm(const FrameRequest& request);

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
            _images.push_back({images[i]->pixels(), images[i]->width, images[i]->height, images[i]->format});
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

bool CpuDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0 || request.interactive || !prepareScene())
        return false;
    resizeFilm(request);
    const UcrFrameParams params = frameParams(request, _scene.get(), _counts);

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
        for (uint32_t y = tile.rows().begin(); y != tile.rows().end(); ++y)
            for (uint32_t x = tile.cols().begin(); x != tile.cols().end(); ++x)
            {
                UcrAovPixel aov;
                aov.frame = gathering ? &aovs : nullptr;
                aov.pixel = y * params.width + x;
                ucr_film_pixel(params, scene, tracer, textures, aov, film, x, y);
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
    return true;
}

FilmView CpuDevice::film() const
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
