#include "core/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#ifdef _WIN32
#include <malloc.h>
#else
#include <unistd.h>
#endif

namespace ucr {

namespace {

// Whole pages, so that Metal may take the block as it is. The size is rounded up to pages. Elsewhere
// 4 KB will do: some arm64 Linux kernels have pages of 64 KB, which many small meshes would waste.
void* allocatePages(size_t* size)
{
#ifdef _WIN32
    const size_t page = 4096;
    *size = (*size + page - 1) / page * page;
    return _aligned_malloc(*size, page);
#else
#ifdef __APPLE__
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
#else
    const size_t page = 4096;
#endif
    *size = (*size + page - 1) / page * page;
    void* block = nullptr;
    return posix_memalign(&block, page, *size) == 0 ? block : nullptr;
#endif
}

void freePages(void* block)
{
#ifdef _WIN32
    _aligned_free(block);
#else
    std::free(block);
#endif
}

}  // namespace

UcrMaterialGpu defaultMaterial()
{
    UcrMaterialGpu m{};
    ucr_material_set_defaults(m.slots);
    for (int c = 0; c < 3; ++c)
        m.slots[UCR_SLOT_BASE_COLOR + c] = 0.18f;
    m.slots[UCR_SLOT_SPECULAR_ROUGHNESS] = 0.5f;
    return m;
}

MeshDesc::~MeshDesc()
{
    freePages(block);
}

std::shared_ptr<const MeshDesc> makeMesh(const MeshArrays& arrays)
{
    auto mesh = std::make_shared<MeshDesc>();
    mesh->normalsPerCorner = arrays.normalsPerCorner;
    mesh->doubleSided = arrays.doubleSided;
    mesh->keys = arrays.keys;
    mesh->spheres = arrays.spheres;
    mesh->segmentControls = arrays.segmentControls;
    mesh->primvars.resize(arrays.primvars.size());

    // Twice over the arrays: to add up their sizes, and to copy them.
    size_t offset = 0;
    const auto place = [&](const auto& from, auto* to) {
        const size_t bytes = from.size() * sizeof(from[0]);
        if (mesh->block)
        {
            char* at = static_cast<char*>(mesh->block) + offset;
            if (bytes > 0)
                std::memcpy(at, from.data(), bytes);
            to->first = reinterpret_cast<decltype(to->first)>(at);
            to->count = from.size();
        }
        offset += (bytes + 15) / 16 * 16;
    };
    const auto placeAll = [&] {
        offset = 0;
        place(arrays.positions, &mesh->positions);
        place(arrays.normals, &mesh->normals);
        place(arrays.triangles, &mesh->triangles);
        place(arrays.faceIds, &mesh->faceIds);
        place(arrays.controls, &mesh->controls);
        place(arrays.segments, &mesh->segments);
        for (size_t i = 0; i < arrays.primvars.size(); ++i)
        {
            const MeshArrays::Primvar& from = arrays.primvars[i];
            MeshDesc::Primvar& to = mesh->primvars[i];
            to.name = from.name;
            to.width = from.width;
            to.interpolation = from.interpolation;
            place(from.data, &to.data);
        }
    };
    placeAll();
    // At least 16 bytes past the arrays: an empty one at the end still has an address inside.
    mesh->blockSize = offset + 16;
    mesh->block = allocatePages(&mesh->blockSize);
    if (!mesh->block)
        return nullptr;
    placeAll();
    return mesh;
}

VolumeDesc::~VolumeDesc()
{
    freePages(block);
}

bool VolumeDesc::allocate()
{
    const size_t cells = size_t(bricks[0]) * bricks[1] * bricks[2];
    const size_t values = brickCount * channels() * UCR_VOLUME_BRICK_VALUES;
    blockSize = cells * (sizeof(uint32_t) + sizeof(float)) + values * sizeof(uint16_t) + 16;
    block = allocatePages(&blockSize);
    if (!block)
        return false;
    index = static_cast<uint32_t*>(block);
    majorants = reinterpret_cast<float*>(index + cells);
    data = reinterpret_cast<uint16_t*>(majorants + cells);
    return true;
}

uint32_t primvarNameId(const std::string& name)
{
    static std::mutex mutex;
    static std::unordered_map<std::string, uint32_t> ids = {{"st", UCR_PRIMVAR_ST}};
    std::lock_guard<std::mutex> lock(mutex);
    auto found = ids.find(name);
    if (found != ids.end())
        return found->second;
    const uint32_t id = uint32_t(ids.size());
    ids.emplace(name, id);
    return id;
}

namespace {

float srgbDecodeByte(uint8_t b)
{
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t;
        for (int i = 0; i < 256; ++i)
        {
            const float c = float(i) / 255.0f;
            t[size_t(i)] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        return t;
    }();
    return table[b];
}

uint8_t srgbEncodeByte(float c)
{
    c = std::clamp(c, 0.0f, 1.0f);
    const float s = c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::clamp(int(std::lround(s * 255.0f)), 0, 255));
}

uint8_t unormEncodeByte(float c)
{
    return uint8_t(std::clamp(int(std::lround(std::clamp(c, 0.0f, 1.0f) * 255.0f)), 0, 255));
}

uint16_t encodeHalf(float v)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = int((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0)
    {
        if (exp < -10)
            return uint16_t(sign);
        const uint32_t m = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((m + 0x1000u) >> 13));
    }
    if (exp >= 31)
        return uint16_t(sign | 0x7bffu);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

void readTexelLinear(TextureImage::Format fmt, const uint8_t* bytes, size_t idx, float out[4])
{
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    auto halfAt = [&](size_t i) {
        uint16_t h;
        std::memcpy(&h, bytes + i * 2, 2);
        return ucr_half(h);
    };
    switch (fmt)
    {
    case TextureImage::Format::R8: out[0] = float(bytes[idx]) / 255.0f; break;
    case TextureImage::Format::R8Srgb: out[0] = srgbDecodeByte(bytes[idx]); break;
    case TextureImage::Format::Rg8:
        out[0] = float(bytes[idx * 2]) / 255.0f;
        out[1] = float(bytes[idx * 2 + 1]) / 255.0f;
        break;
    case TextureImage::Format::Rgba8:
        for (int c = 0; c < 4; ++c)
            out[c] = float(bytes[idx * 4 + size_t(c)]) / 255.0f;
        break;
    case TextureImage::Format::Rgba8Srgb:
        for (int c = 0; c < 3; ++c)
            out[c] = srgbDecodeByte(bytes[idx * 4 + size_t(c)]);
        out[3] = float(bytes[idx * 4 + 3]) / 255.0f;
        break;
    case TextureImage::Format::R16Float: out[0] = halfAt(idx); break;
    case TextureImage::Format::Rg16Float:
        out[0] = halfAt(idx * 2);
        out[1] = halfAt(idx * 2 + 1);
        break;
    case TextureImage::Format::Rgba16Float:
        for (int c = 0; c < 4; ++c)
            out[c] = halfAt(idx * 4 + size_t(c));
        break;
    case TextureImage::Format::Rgba32Float: std::memcpy(out, bytes + idx * 16, 16); break;
    }
}

void writeTexelLinear(TextureImage::Format fmt, uint8_t* bytes, size_t idx, const float v[4])
{
    auto putHalf = [&](size_t i, float f) {
        const uint16_t h = encodeHalf(f);
        std::memcpy(bytes + i * 2, &h, 2);
    };
    switch (fmt)
    {
    case TextureImage::Format::R8: bytes[idx] = unormEncodeByte(v[0]); break;
    case TextureImage::Format::R8Srgb: bytes[idx] = srgbEncodeByte(v[0]); break;
    case TextureImage::Format::Rg8:
        bytes[idx * 2] = unormEncodeByte(v[0]);
        bytes[idx * 2 + 1] = unormEncodeByte(v[1]);
        break;
    case TextureImage::Format::Rgba8:
        for (int c = 0; c < 4; ++c)
            bytes[idx * 4 + size_t(c)] = unormEncodeByte(v[c]);
        break;
    case TextureImage::Format::Rgba8Srgb:
        for (int c = 0; c < 3; ++c)
            bytes[idx * 4 + size_t(c)] = srgbEncodeByte(v[c]);
        bytes[idx * 4 + 3] = unormEncodeByte(v[3]);
        break;
    case TextureImage::Format::R16Float: putHalf(idx, v[0]); break;
    case TextureImage::Format::Rg16Float:
        putHalf(idx * 2, v[0]);
        putHalf(idx * 2 + 1, v[1]);
        break;
    case TextureImage::Format::Rgba16Float:
        for (int c = 0; c < 4; ++c)
            putHalf(idx * 4 + size_t(c), v[c]);
        break;
    case TextureImage::Format::Rgba32Float: std::memcpy(bytes + idx * 16, v, 16); break;
    }
}

}  // namespace

std::vector<TextureImage::MipLevel> buildTextureMipChain(const TextureImage& image)
{
    std::vector<TextureImage::MipLevel> mips;
    if (image.width <= 0 || image.height <= 0 || (image.width == 1 && image.height == 1))
        return mips;
    const std::shared_ptr<const std::vector<uint8_t>> basePixels = image.pixels();
    if (!basePixels || basePixels->size() < size_t(image.width) * size_t(image.height) * image.bytesPerPixel())
        return mips;

    const size_t bpp = image.bytesPerPixel();
    int prevW = image.width, prevH = image.height;
    const uint8_t* prevData = basePixels->data();

    // Downsample in linear float space to avoid compounding 8-bit quantization across mip levels.
    std::vector<float> prevLin(size_t(prevW) * size_t(prevH) * 4);
    for (size_t i = 0; i < size_t(prevW) * size_t(prevH); ++i)
        readTexelLinear(image.format, prevData, i, prevLin.data() + i * 4);

    while (prevW > 1 || prevH > 1)
    {
        const int nextW = std::max(1, prevW / 2);
        const int nextH = std::max(1, prevH / 2);
        std::vector<float> nextLin(size_t(nextW) * size_t(nextH) * 4, 0.0f);
        TextureImage::MipLevel level;
        level.width = nextW;
        level.height = nextH;
        level.pixels.resize(size_t(nextW) * size_t(nextH) * bpp);

        for (int y = 0; y < nextH; ++y)
            for (int x = 0; x < nextW; ++x)
            {
                const int x0 = std::min(2 * x, prevW - 1);
                const int x1 = std::min(2 * x + 1, prevW - 1);
                const int y0 = std::min(2 * y, prevH - 1);
                const int y1 = std::min(2 * y + 1, prevH - 1);
                const float* p00 = prevLin.data() + (size_t(y0) * size_t(prevW) + size_t(x0)) * 4;
                const float* p10 = prevLin.data() + (size_t(y0) * size_t(prevW) + size_t(x1)) * 4;
                const float* p01 = prevLin.data() + (size_t(y1) * size_t(prevW) + size_t(x0)) * 4;
                const float* p11 = prevLin.data() + (size_t(y1) * size_t(prevW) + size_t(x1)) * 4;
                float avg[4];
                for (int c = 0; c < 4; ++c)
                    avg[c] = 0.25f * (p00[c] + p10[c] + p01[c] + p11[c]);
                const size_t dst = size_t(y) * size_t(nextW) + size_t(x);
                std::memcpy(nextLin.data() + dst * 4, avg, 16);
                writeTexelLinear(image.format, level.pixels.data(), dst, avg);
            }

        mips.push_back(std::move(level));
        prevLin = std::move(nextLin);
        prevW = nextW;
        prevH = nextH;
    }
    return mips;
}

}  // namespace ucr
