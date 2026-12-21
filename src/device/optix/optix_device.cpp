#include "device/optix/optix_device.h"

#include "core/blue_noise.h"
#include "device/cpu/cpu_textures.h"
#include "device/optix/launch.h"
#include "device/scene_tables.h"

// OptiX's headers after the kernels': they bring windows.h.
#include "device/optix/optix_accel.h"
#include "device/optix/optix_common.h"
#include "device/optix/optix_pipeline.h"

#include <optix_function_table_definition.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <unordered_map>

namespace ucr {
namespace {

using namespace optix;

constexpr const char* kKernelFile = "ucr_kernels.ptx";
static_assert(sizeof(UcrOptixLaunch) <= 64 * 1024, "launch parameters live in constant memory");

bool verbose()
{
    static const bool on = [] {
        const char* value = std::getenv("UCR_VERBOSE");
        return value && *value && std::strcmp(value, "0") != 0;
    }();
    return on;
}

// Where an array that lives in a block of host memory is, once the block is copied whole to on.
template <typename T>
const T* inBlock(const void* block, size_t blockSize, const Buffer& on, const T* host)
{
    const char* base = static_cast<const char*>(block);
    const char* at = reinterpret_cast<const char*>(host);
    if (!host || !base || at < base || at >= base + blockSize)
        return nullptr;
    return devicePointer<const T>(on.ptr() + CUdeviceptr(at - base));
}

// A texture's levels on the GPU, kept while the scenes use them. The texels it was copied from are
// kept too, so that their address is not another's while this is.
struct TexelImage
{
    std::shared_ptr<const std::vector<uint8_t>> pixels;
    uint32_t format = 0;
    std::vector<Buffer> levels;
    std::vector<UcrTexelLevel> records;
};

// A volume's memory, copied whole like a mesh's.
struct VolumeMemory
{
    std::shared_ptr<const VolumeDesc> desc;
    Buffer block;
};

class OptixDevice final : public Device
{
public:
    ~OptixDevice() override;
    bool start(const DeviceOptions& options, std::string* why);

    Backend backend() const override { return Backend::Optix; }
    std::string description() const override { return _description; }
    void setScene(std::shared_ptr<const SceneDesc> scene) override
    {
        if (scene)
            _scene = std::move(scene);
    }
    bool prepareScene() override;
    bool render(const FrameRequest& request) override;
    FilmView film() const override;
    int64_t activePixels() const override { return _activePixels; }
    size_t geometryBytes() const override { return _geometry.bytes(); }

private:
    bool current() const { return _cuda.context && cuCtxSetCurrent(_cuda.context) == CUDA_SUCCESS; }
    bool buildScene(std::string* why);
    bool buildTextures(const SceneDesc& scene, std::string* why);
    bool buildVolumes(const SceneDesc& scene, std::string* why);
    bool resizeFilm(int width, int height, std::string* why);
    bool download(std::string* why) const;
    static void report(const std::string& why) { std::fprintf(stderr, "usdcc-render: OptiX: %s\n", why.c_str()); }

    // First, so that it goes last: what comes after frees its memory in this context.
    struct Context
    {
        CUdevice device = 0;
        CUcontext context = nullptr;
        OptixDeviceContext optix = nullptr;
        ~Context()
        {
            if (optix)
                optixDeviceContextDestroy(optix);
            if (context)
                cuDevicePrimaryCtxRelease(device);
        }
    } _cuda;

    std::string _description;
    std::vector<char> _kernels;
    std::unique_ptr<Pipeline> _still;   // for scenes that stand still while the shutter is open
    std::unique_ptr<Pipeline> _moving;  // and for those that do not, made when one comes

    std::shared_ptr<const SceneDesc> _scene = std::make_shared<SceneDesc>();
    std::shared_ptr<const SceneDesc> _built;
    uint64_t _builtVersion = ~0ull;
    bool _moves = false;
    SceneCounts _counts;
    Geometry _geometry;
    Buffer _meshTable, _instanceTable, _materialTable, _lights, _lightData, _lightTree, _emitters, _materialCode,
        _materialConstants, _motion, _cryptoIds, _volumeTable;
    std::unordered_map<const VolumeDesc*, std::shared_ptr<VolumeMemory>> _volumes;
    std::map<const std::vector<uint8_t>*, std::shared_ptr<TexelImage>> _texels;
    Buffer _textureTable, _texelImages, _texelLevels;
    uint32_t _textureCount = 0;
    Buffer _blueNoise, _srgb;
    std::shared_ptr<const LpeSet> _lpes;
    Buffer _lpeNext, _lpeAccept;

    int _width = 0;
    int _height = 0;
    Buffer _accum, _accumHalf, _color, _depth, _primId, _instanceId, _elementId, _pixelCount, _below, _counters,
        _cascades, _aovFilm, _crypto, _launch;
    Buffer _guideKeys, _guideTrain, _guideCounts, _guideModel;
    uint32_t _aovCount = 0;
    uint32_t _cryptoMask = 0;
    uint32_t _cryptoLayers = 0;
    int64_t _activePixels = -1;

    // What film() hands out: the GPU's film, copied when it has changed since.
    mutable bool _colorStale = false;
    mutable bool _idsStale = false;  // depth and ids, which only the first sample writes
    mutable std::vector<ucr_float4> _hostColor;
    mutable std::vector<float> _hostDepth;
    mutable std::vector<int32_t> _hostPrimId, _hostInstanceId, _hostElementId;
    mutable std::vector<uint32_t> _hostPixelCount;
    mutable std::vector<float> _hostAovs;
    mutable std::vector<UcrCryptoSlot> _hostCrypto;
};

OptixDevice::~OptixDevice()
{
    // The members free their memory after this; it is the context's, which has to be current then.
    if (current())
        cuCtxSynchronize();
}

bool OptixDevice::start(const DeviceOptions& options, std::string* why)
{
#if defined(_WIN32)
    // The CUDA driver comes with NVIDIA's display driver, not with this plugin, which loads it only
    // when it is called (CMakeLists.txt): without it there is no OptiX here.
    if (!LoadLibraryW(L"nvcuda.dll"))
    {
        *why = "there is no NVIDIA driver (nvcuda.dll)";
        return false;
    }
#endif
    if (!cudaOk(cuInit(0), "cuInit", why))
        return false;
    int count = 0;
    if (!cudaOk(cuDeviceGetCount(&count), "cuDeviceGetCount", why))
        return false;
    // The first GPU with RT cores: the kernels are compiled for them (UCR_CUDA_ARCH).
    bool found = false;
    for (int i = 0; i < count && !found; ++i)
    {
        CUdevice device = 0;
        int major = 0, minor = 0;
        if (cuDeviceGet(&device, i) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS)
            continue;
        if (major * 10 + minor >= 75)
        {
            _cuda.device = device;
            found = true;
        }
    }
    if (!found)
    {
        *why = count == 0 ? "there is no CUDA GPU" : "no GPU has RT cores (compute capability 7.5)";
        return false;
    }
    if (!cudaOk(cuDevicePrimaryCtxRetain(&_cuda.context, _cuda.device), "cuDevicePrimaryCtxRetain", why))
    {
        _cuda.context = nullptr;
        return false;
    }
    if (!current())
    {
        *why = "the GPU's CUDA context cannot be made current";
        return false;
    }
    if (!optixOk(optixInit(), "optixInit (OptiX needs NVIDIA driver 590 or newer)", why))
        return false;
    OptixDeviceContextOptions contextOptions{};
    contextOptions.logCallbackFunction = [](unsigned int level, const char* tag, const char* message, void*) {
        std::fprintf(stderr, "usdcc-render: OptiX %u %s: %s\n", level, tag, message);
    };
    // UCR_OPTIX_LOG=1 to 4 says how much OptiX tells (4: everything); errors only, or warnings with
    // UCR_VERBOSE, without it.
    const char* level = std::getenv("UCR_OPTIX_LOG");
    contextOptions.logCallbackLevel = level && *level ? std::atoi(level) : verbose() ? 3 : 2;
    const char* validation = std::getenv("UCR_OPTIX_VALIDATION");
    contextOptions.validationMode = validation && std::strcmp(validation, "1") == 0
                                        ? OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL
                                        : OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;
    if (!optixOk(optixDeviceContextCreate(_cuda.context, &contextOptions, &_cuda.optix), "optixDeviceContextCreate",
                 why))
        return false;

    if (options.kernelDirectory.empty())
    {
        *why = "the kernels' folder is not known";
        return false;
    }
    const std::string path = options.kernelDirectory + "/" + kKernelFile;
    std::ifstream file(path, std::ios::binary);
    _kernels.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    if (_kernels.empty())
    {
        *why = "the kernels are not in " + path;
        return false;
    }
    const auto begin = std::chrono::steady_clock::now();
    _still = std::make_unique<Pipeline>();
    if (!_still->create(_cuda.optix, _kernels, false, why))
        return false;
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX pipeline made in %.2f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());

    if (!_blueNoise.upload(sobolBlueNoiseTable(), kSobolBlueNoiseWords * sizeof(uint32_t), why) ||
        !_srgb.upload(CpuTexture::srgbTable(), 256 * sizeof(float), why) ||
        !_counters.reserve(2 * sizeof(uint32_t), why) || !_launch.reserve(sizeof(UcrOptixLaunch), why))
        return false;

    char name[256] = {};
    cuDeviceGetName(name, int(sizeof(name)), _cuda.device);
    int driver = 0;
    cuDriverGetVersion(&driver);
    _description = std::string("OptiX ") + std::to_string(OPTIX_VERSION / 10000) + "." +
                   std::to_string(OPTIX_VERSION / 100 % 100) + "." + std::to_string(OPTIX_VERSION % 100) + ", " + name +
                   ", CUDA driver " + std::to_string(driver / 1000) + "." + std::to_string(driver % 1000 / 10);
    return true;
}

bool OptixDevice::prepareScene()
{
    std::string why;
    if (!current())
        return false;
    if (buildScene(&why))
        return true;
    report(why);
    return false;
}

bool OptixDevice::buildScene(std::string* why)
{
    if (_scene->version == _builtVersion && _built)
        return true;
    const auto begin = std::chrono::steady_clock::now();
    const SceneDesc& scene = *_scene;
    const bool moves = sceneMoves(scene);
    if (moves && !_moving)
    {
        auto pipeline = std::make_unique<Pipeline>();
        if (!pipeline->create(_cuda.optix, _kernels, true, why))
            return false;
        _moving = std::move(pipeline);
    }

    const std::vector<UcrMaterialGpu> materials = materialTable(scene);
    std::vector<UcrInstanceGpu> instances;
    std::vector<uint32_t> cryptoIds;
    for (const InstanceDesc& inst : scene.instances)
    {
        if (inst.mesh >= scene.meshes.size())
            continue;
        instances.push_back(instanceRecord(inst, materials.size()));
        cryptoIds.insert(cryptoIds.end(), inst.cryptoIds, inst.cryptoIds + UCR_CRYPTO_LAYERS);
    }
    if (!_geometry.build(_cuda.optix, scene, instances, why))
        return false;
    std::vector<UcrMeshGpu> meshes;
    for (const auto& mesh : _geometry.meshes())
        meshes.push_back(mesh->record());

    if (!_meshTable.upload(meshes, why) || !_instanceTable.upload(instances, why) ||
        !_materialTable.upload(materials, why) || !_lights.upload(scene.lights, why) ||
        !_lightData.upload(scene.lightData, why) || !_lightTree.upload(scene.lightTree, why) ||
        !_emitters.upload(scene.emitters, why) || !_materialCode.upload(scene.materialCode, why) ||
        !_materialConstants.upload(scene.materialConstants, why) || !_motion.upload(scene.motion, why) ||
        !_cryptoIds.upload(cryptoIds, why) || !buildVolumes(scene, why) || !buildTextures(scene, why))
        return false;

    _counts.instances = uint32_t(instances.size());
    _counts.textures = _textureCount;
    _counts.cutouts = sceneHasCutouts(materials);
    _moves = moves;
    _built = _scene;
    _builtVersion = scene.version;
    if (verbose())
        std::fprintf(stderr, "usdcc-render: OptiX scene of %zu meshes, %zu instances built in %.3f s, %.1f MB\n",
                     scene.meshes.size(), instances.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count(),
                     double(_geometry.bytes()) / 1e6);
    return true;
}

bool OptixDevice::buildVolumes(const SceneDesc& scene, std::string* why)
{
    std::unordered_map<const VolumeDesc*, std::shared_ptr<VolumeMemory>> kept;
    std::vector<UcrVolumeGpu> volumes;
    for (const VolumeInstanceDesc& inst : scene.volumeInstances)
    {
        const std::shared_ptr<const VolumeDesc>& volume = scene.volumes[inst.volume];
        UcrVolumeGpu gpu;
        if (!volumeRecord(*volume, inst, &gpu))
            continue;
        std::shared_ptr<VolumeMemory>& memory = kept[volume.get()];
        if (!memory)
        {
            const auto found = _volumes.find(volume.get());
            if (found != _volumes.end())
                memory = found->second;
            else
            {
                memory = std::make_shared<VolumeMemory>();
                memory->desc = volume;
                if (!memory->block.upload(volume->block, volume->blockSize, why))
                    return false;
            }
        }
        gpu.index = inBlock(volume->block, volume->blockSize, memory->block, volume->index);
        gpu.majorants = inBlock(volume->block, volume->blockSize, memory->block, volume->majorants);
        gpu.data = inBlock(volume->block, volume->blockSize, memory->block, volume->data);
        volumes.push_back(gpu);
    }
    _volumes = std::move(kept);
    _counts.volumes = uint32_t(volumes.size());
    return _volumeTable.upload(volumes, why);
}

bool OptixDevice::buildTextures(const SceneDesc& scene, std::string* why)
{
    // As the CPU backend makes them (CpuDevice::buildTextures): one image for each texture that is
    // there more than once, the levels of buildTextureMipChain.
    std::vector<const TextureImage*> images;
    std::vector<UcrTextureGpu> table = textureTable(scene, &images);
    std::vector<const TextureImage*> known;
    std::vector<std::shared_ptr<TexelImage>> loaded;
    std::map<const std::vector<uint8_t>*, std::shared_ptr<TexelImage>> kept;
    for (size_t i = 0; i < images.size(); ++i)
    {
        if (!images[i])
            continue;
        const size_t at = size_t(std::find(known.begin(), known.end(), images[i]) - known.begin());
        if (at == known.size())
        {
            known.push_back(images[i]);
            std::shared_ptr<TexelImage> texels;
            if (std::shared_ptr<const std::vector<uint8_t>> pixels = images[i]->pixels())
            {
                const auto found = _texels.find(pixels.get());
                if (found != _texels.end())
                    texels = found->second;
                else
                {
                    texels = std::make_shared<TexelImage>();
                    texels->pixels = pixels;
                    texels->format = uint32_t(images[i]->format);
                    std::vector<TextureImage::MipLevel> mips = buildTextureMipChain(*images[i]);
                    const auto add = [&](const std::vector<uint8_t>& bytes, int width, int height) {
                        Buffer level;
                        if (!level.upload(bytes, why))
                            return false;
                        texels->records.push_back({level.as<const uint8_t>(), int32_t(width), int32_t(height)});
                        texels->levels.push_back(std::move(level));
                        return true;
                    };
                    if (!add(*pixels, images[i]->width, images[i]->height))
                        return false;
                    for (const TextureImage::MipLevel& mip : mips)
                        if (!add(mip.pixels, mip.width, mip.height))
                            return false;
                }
                kept[pixels.get()] = texels;
            }
            loaded.push_back(texels);
        }
        if (!loaded[at])
            continue;
        table[i].handle = at;
        table[i].flags = UCR_TEXTURE_LOADED;
    }
    _texels = std::move(kept);

    std::vector<UcrTexelLevel> levels;
    std::vector<size_t> first;
    for (const auto& texels : loaded)
    {
        first.push_back(levels.size());
        if (texels)
            levels.insert(levels.end(), texels->records.begin(), texels->records.end());
    }
    if (!_texelLevels.upload(levels, why))
        return false;
    std::vector<UcrTexelImage> gpuImages(loaded.size(), UcrTexelImage{});
    for (size_t i = 0; i < loaded.size(); ++i)
        if (loaded[i])
        {
            gpuImages[i].levels = _texelLevels.as<const UcrTexelLevel>() + first[i];
            gpuImages[i].format = loaded[i]->format;
            gpuImages[i].count = int32_t(loaded[i]->records.size());
        }
    _textureCount = uint32_t(table.size());
    return _texelImages.upload(gpuImages, why) && _textureTable.upload(table, why);
}

bool OptixDevice::resizeFilm(int width, int height, std::string* why)
{
    const size_t pixels = size_t(width) * size_t(height);
    const float one = 1.0f;
    unsigned int oneBits = 0;
    std::memcpy(&oneBits, &one, sizeof(oneBits));
    for (Buffer* b : {&_accum, &_accumHalf, &_color})
        if (!b->reserve(pixels * sizeof(ucr_float4), why) ||
            !cudaOk(cuMemsetD32(b->ptr(), 0u, pixels * 4), "cuMemsetD32", why))
            return false;
    for (Buffer* b : {&_depth, &_primId, &_instanceId, &_elementId, &_pixelCount})
        if (!b->reserve(pixels * sizeof(uint32_t), why) ||
            !cudaOk(cuMemsetD32(b->ptr(), b == &_depth ? oneBits : b == &_pixelCount ? 0u : 0xffffffffu, pixels),
                    "cuMemsetD32", why))
            return false;
    if (!_below.reserve(pixels, why) || !cudaOk(cuMemsetD8(_below.ptr(), 0, pixels), "cuMemsetD8", why))
        return false;
    _width = width;
    _height = height;
    _hostColor.assign(pixels, ucr_float4(0.0f, 0.0f, 0.0f, 0.0f));
    _hostDepth.assign(pixels, 1.0f);
    _hostPrimId.assign(pixels, -1);
    _hostInstanceId.assign(pixels, -1);
    _hostElementId.assign(pixels, -1);
    _hostPixelCount.assign(pixels, 0u);
    _colorStale = _idsStale = false;
    return true;
}

bool OptixDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0 || request.interactive || !current())
        return false;
    std::string why;
    const auto fail = [&] {
        report(why);
        return false;
    };
    if (!buildScene(&why))
        return fail();
    if ((request.width != _width || request.height != _height) && !resizeFilm(request.width, request.height, &why))
        return fail();
    const size_t pixels = size_t(_width) * size_t(_height);

    UcrOptixLaunch launch{};
    launch.frame = frameParams(request, _scene.get(), _counts);
    const UcrFrameParams& params = launch.frame;

    UcrAovFrame& aovs = launch.aovs;
    aovs = aovFrame(request);
    const bool gathering = aovs.channelCount > 0u || aovs.cryptoLayers > 0u;
    if (!_aovFilm.reserve(pixels * aovs.channelCount * 4 * sizeof(float), &why) ||
        !_crypto.reserve(pixels * aovs.cryptoLayers * UCR_CRYPTO_SLOTS * sizeof(UcrCryptoSlot), &why))
        return fail();
    _aovCount = aovs.channelCount;
    _cryptoMask = aovs.cryptoMask;
    _cryptoLayers = aovs.cryptoLayers;
    aovs.film = aovs.channelCount ? _aovFilm.as<float>() : nullptr;
    aovs.crypto = aovs.cryptoLayers ? _crypto.as<UcrCryptoSlot>() : nullptr;
    aovs.cryptoIds = _cryptoIds.as<const uint32_t>();
    if (request.lpes)
    {
        if (request.lpes != _lpes)
        {
            if (!_lpeNext.upload(request.lpes->next, &why) || !_lpeAccept.upload(request.lpes->accept, &why))
                return fail();
            _lpes = request.lpes;
        }
        aovs.lpeNext = _lpeNext.as<const uint16_t>();
        aovs.lpeAccept = _lpeAccept.as<const uint32_t>();
    }
    launch.gathering = gathering ? 1u : 0u;

    UcrSceneView& scene = launch.scene;
    scene.meshes = _meshTable.as<const UcrMeshGpu>();
    scene.instances = _instanceTable.as<const UcrInstanceGpu>();
    scene.materials = _materialTable.as<const UcrMaterialGpu>();
    scene.lights = _lights.as<const UcrLightGpu>();
    scene.lightData = _lightData.as<const float>();
    scene.lightTree = _lightTree.as<const UcrLightTreeNodeGpu>();
    scene.emitters = _emitters.as<const UcrEmitterGpu>();
    scene.materialCode = _materialCode.as<const UcrInstr>();
    scene.materialConstants = _materialConstants.as<const float>();
    scene.motion = _motion.as<const float>();
    scene.volumes = _volumeTable.as<const UcrVolumeGpu>();
    scene.blueNoise = _blueNoise.as<const uint32_t>();
    scene.time = params.frameTime;

    GuideStep step = GuideStep::None;
    if (request.pathGuiding)
    {
        const size_t cells = UCR_GUIDE_CELLS;
        if (!_guideKeys.reserve(cells * sizeof(uint32_t), &why) ||
            !_guideTrain.reserve(cells * UCR_GUIDE_STATS * sizeof(float), &why) ||
            !_guideCounts.reserve(cells * 2 * sizeof(float), &why) ||
            !_guideModel.reserve(cells * UCR_GUIDE_MODEL * sizeof(float), &why))
            return fail();
        scene.guide.keys = _guideKeys.as<uint32_t>();
        scene.guide.train = _guideTrain.as<float>();
        scene.guide.counts = _guideCounts.as<float>();
        scene.guide.model = _guideModel.as<const float>();
        step = guideStep(params);
    }

    if (request.fireflyReweight && !_cascades.reserve(pixels * UCR_FIREFLY_CASCADES * sizeof(ucr_float4), &why))
        return fail();
    UcrFilm& film = launch.film;
    film.accum = _accum.as<ucr_float4>();
    film.accumHalf = _accumHalf.as<ucr_float4>();
    film.color = _color.as<ucr_float4>();
    film.depth = _depth.as<float>();
    film.primId = _primId.as<int32_t>();
    film.instanceId = _instanceId.as<int32_t>();
    film.elementId = _elementId.as<int32_t>();
    film.pixelCount = _pixelCount.as<uint32_t>();
    film.cascades = request.fireflyReweight ? _cascades.as<ucr_float4>() : nullptr;

    launch.textures.table = _textureTable.as<const UcrTextureGpu>();
    launch.textures.count = _textureCount;
    launch.textures.images = _texelImages.as<const UcrTexelImage>();
    launch.textures.srgb = _srgb.as<const float>();
    launch.traversable = _geometry.handle();
    launch.solids = _geometry.solids();
    std::memcpy(launch.solidBounds, _geometry.solidBounds, sizeof(launch.solidBounds));
    launch.solidReach = _geometry.solidReach;
    launch.below = _below.as<uint8_t>();
    launch.active = _counters.as<uint32_t>();
    launch.linkAnyHit = _geometry.linkAnyHit;
    std::memcpy(launch.linkVisibility, _geometry.linkVisibility, sizeof(launch.linkVisibility));
    if (!cudaOk(cuMemcpyHtoD(_launch.ptr(), &launch, sizeof(launch)), "cuMemcpyHtoD", &why))
        return fail();

    const Pipeline& pipeline = _moves ? *_moving : *_still;
    const unsigned width = unsigned(_width), height = unsigned(_height);
    const auto run = [&](Program program, unsigned w, unsigned h) {
        return pipeline.launch(program, _launch.ptr(), sizeof(launch), w, h, &why);
    };
    if (step != GuideStep::None && !run(step == GuideStep::Clear ? kGuideClear : kGuideBuild, UCR_GUIDE_CELLS, 1))
        return fail();
    if (!run(kFilmPixel, width, height))
        return fail();
    if (request.fireflyReweight && params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT && !run(kReweight, width, height))
        return fail();
    if (checksNoise(params))
    {
        uint32_t active = 0;
        if (!cudaOk(cuMemsetD32(_counters.ptr(), 0u, 2), "cuMemsetD32", &why) || !run(kAdaptiveError, width, height) ||
            !run(kAdaptiveStop, width, height) ||
            !cudaOk(cuMemcpyDtoH(&active, _counters.ptr(), sizeof(active)), "cuMemcpyDtoH", &why))
            return fail();
        _activePixels = int64_t(active);
    }
    else if (params.sampleIndex == 0)
        _activePixels = params.noiseThreshold > 0.0f ? int64_t(pixels) : -1;
    if (!cudaOk(cuCtxSynchronize(), "the kernels", &why))
        return fail();
    _colorStale = true;
    if (params.sampleIndex == 0)
        _idsStale = true;
    return true;
}

bool OptixDevice::download(std::string* why) const
{
    const size_t pixels = size_t(_width) * size_t(_height);
    if (pixels == 0 || (!_colorStale && !_idsStale))
        return true;
    if (!current())
    {
        *why = "the GPU's CUDA context cannot be made current";
        return false;
    }
    const auto copy = [&](void* to, const Buffer& from, size_t bytes) {
        return bytes == 0 || cudaOk(cuMemcpyDtoH(to, from.ptr(), bytes), "cuMemcpyDtoH", why);
    };
    if (_colorStale)
    {
        _hostAovs.resize(pixels * _aovCount * 4);
        _hostCrypto.resize(pixels * _cryptoLayers * UCR_CRYPTO_SLOTS);
        if (!copy(_hostColor.data(), _color, pixels * sizeof(ucr_float4)) ||
            !copy(_hostPixelCount.data(), _pixelCount, pixels * sizeof(uint32_t)) ||
            !copy(_hostAovs.data(), _aovFilm, _hostAovs.size() * sizeof(float)) ||
            !copy(_hostCrypto.data(), _crypto, _hostCrypto.size() * sizeof(UcrCryptoSlot)))
            return false;
        _colorStale = false;
    }
    if (_idsStale)
    {
        if (!copy(_hostDepth.data(), _depth, pixels * sizeof(float)) ||
            !copy(_hostPrimId.data(), _primId, pixels * sizeof(int32_t)) ||
            !copy(_hostInstanceId.data(), _instanceId, pixels * sizeof(int32_t)) ||
            !copy(_hostElementId.data(), _elementId, pixels * sizeof(int32_t)))
            return false;
        _idsStale = false;
    }
    return true;
}

FilmView OptixDevice::film() const
{
    static_assert(sizeof(ucr_float4) == 4 * sizeof(float), "colours are four floats");
    std::string why;
    if (!download(&why))
        report(why);
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.color = _hostColor.empty() ? nullptr : &_hostColor[0].x;
    view.depth = _hostDepth.data();
    view.primId = _hostPrimId.data();
    view.instanceId = _hostInstanceId.data();
    view.elementId = _hostElementId.data();
    view.pixelCount = _hostPixelCount.data();
    view.aovs = _aovCount > 0 ? _hostAovs.data() : nullptr;
    view.aovCount = _aovCount;
    view.crypto = _cryptoMask ? _hostCrypto.data() : nullptr;
    view.cryptoMask = _cryptoMask;
    return view;
}

}  // namespace

std::unique_ptr<Device> createOptixDevice(const DeviceOptions& options, std::string* why)
{
    auto device = std::make_unique<OptixDevice>();
    std::string reason;
    if (!device->start(options, &reason))
    {
        if (why)
            *why = reason;
        return nullptr;
    }
    return device;
}

}  // namespace ucr
