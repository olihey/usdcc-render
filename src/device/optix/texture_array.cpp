#include "device/optix/texture_array.h"

#include "device/optix/optix_common.h"

#include <algorithm>

namespace ucr::optix {
namespace {

struct Layout
{
    CUarray_format format = CU_AD_FORMAT_UNSIGNED_INT8;
    unsigned channels = 4;
    size_t bytes = 1;  // of a channel
    bool srgb = false;
};

Layout layoutOf(TextureImage::Format format)
{
    switch (format)
    {
    case TextureImage::Format::R8: return {CU_AD_FORMAT_UNSIGNED_INT8, 1, 1, false};
    case TextureImage::Format::R8Srgb: return {CU_AD_FORMAT_UNSIGNED_INT8, 1, 1, true};
    case TextureImage::Format::Rg8: return {CU_AD_FORMAT_UNSIGNED_INT8, 2, 1, false};
    case TextureImage::Format::Rgba8: return {CU_AD_FORMAT_UNSIGNED_INT8, 4, 1, false};
    case TextureImage::Format::Rgba8Srgb: return {CU_AD_FORMAT_UNSIGNED_INT8, 4, 1, true};
    case TextureImage::Format::R16Float: return {CU_AD_FORMAT_HALF, 1, 2, false};
    case TextureImage::Format::Rg16Float: return {CU_AD_FORMAT_HALF, 2, 2, false};
    case TextureImage::Format::Rgba16Float: return {CU_AD_FORMAT_HALF, 4, 2, false};
    case TextureImage::Format::Rgba32Float: return {CU_AD_FORMAT_FLOAT, 4, 4, false};
    }
    return {};
}

}  // namespace

TextureArray::~TextureArray()
{
    for (const CUtexObject sampler : _samplers)
        if (sampler)
            cuTexObjectDestroy(sampler);
    if (_levels)
        cuMipmappedArrayDestroy(_levels);
}

bool TextureArray::create(const TextureImage& image, const std::vector<uint8_t>& texels, std::string* why)
{
    struct Level
    {
        const std::vector<uint8_t>* texels;
        int width, height;
    };
    const std::vector<TextureImage::MipLevel> mips = buildTextureMipChain(image);
    std::vector<Level> levels{{&texels, image.width, image.height}};
    for (const TextureImage::MipLevel& mip : mips)
        levels.push_back({&mip.pixels, mip.width, mip.height});

    // An image larger than a texture can be starts at the first level that fits.
    CUdevice device = 0;
    int maxWidth = 0, maxHeight = 0;
    if (!cudaOk(cuCtxGetDevice(&device), "cuCtxGetDevice", why) ||
        !cudaOk(cuDeviceGetAttribute(&maxWidth, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH, device),
                "cuDeviceGetAttribute", why) ||
        !cudaOk(cuDeviceGetAttribute(&maxHeight, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT, device),
                "cuDeviceGetAttribute", why))
        return false;
    while (levels.size() > 1 && (levels.front().width > maxWidth || levels.front().height > maxHeight))
        levels.erase(levels.begin());

    const Layout layout = layoutOf(image.format);
    _width = levels.front().width;
    _height = levels.front().height;
    _levelCount = int(levels.size());
    _channels = layout.channels;

    CUDA_ARRAY3D_DESCRIPTOR array{};
    array.Width = size_t(_width);
    array.Height = size_t(_height);
    array.Format = layout.format;
    array.NumChannels = layout.channels;
    if (!cudaOk(cuMipmappedArrayCreate(&_levels, &array, unsigned(_levelCount)), "cuMipmappedArrayCreate", why))
        return false;
    for (int i = 0; i < _levelCount; ++i)
    {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = levels[size_t(i)].texels->data();
        copy.srcPitch = copy.WidthInBytes = size_t(levels[size_t(i)].width) * layout.channels * layout.bytes;
        copy.Height = size_t(levels[size_t(i)].height);
        copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        if (!cudaOk(cuMipmappedArrayGetLevel(&copy.dstArray, _levels, unsigned(i)), "cuMipmappedArrayGetLevel", why) ||
            !cudaOk(cuMemcpy2D(&copy), "cuMemcpy2D", why))
            return false;
    }

    CUDA_RESOURCE_DESC resource{};
    resource.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
    resource.res.mipmap.hMipmappedArray = _levels;
    CUDA_TEXTURE_DESC sampler{};
    sampler.filterMode = CU_TR_FILTER_MODE_LINEAR;
    sampler.mipmapFilterMode = CU_TR_FILTER_MODE_LINEAR;
    sampler.maxMipmapLevelClamp = float(_levelCount - 1);
    sampler.maxAnisotropy = 1;
    sampler.flags = CU_TRSF_NORMALIZED_COORDINATES | (layout.srgb ? CU_TRSF_SRGB : 0);
    constexpr CUaddress_mode kEdges[UCR_SAMPLER_COUNT] = {CU_TR_ADDRESS_MODE_CLAMP, CU_TR_ADDRESS_MODE_WRAP,
                                                          CU_TR_ADDRESS_MODE_MIRROR};
    for (unsigned i = 0; i < UCR_SAMPLER_COUNT; ++i)
    {
        std::fill(std::begin(sampler.addressMode), std::end(sampler.addressMode), kEdges[i]);
        if (!cudaOk(cuTexObjectCreate(&_samplers[i], &resource, &sampler, nullptr), "cuTexObjectCreate", why))
            return false;
    }
    return true;
}

void TextureArray::describe(UcrTextureOptix* entry) const
{
    std::copy(std::begin(_samplers), std::end(_samplers), entry->sampler);
    entry->width = float(_width);
    entry->height = float(_height);
    entry->maxLevel = float(_levelCount - 1);
    entry->channels = _channels;
}

}  // namespace ucr::optix
