// Direct CPU vs Metal texture-sampler parity test:
// Compares production CpuTextures::sample (src/device/cpu/cpu_textures.h) directly against
// production UcrMetalTextures::sample (src/device/metal/metal_textures.h) on Metal hardware
// across all 9 TextureImage::Format types, all 4x4 address-mode combinations, UDIM tiles,
// half-texel boundaries, negative/wrapped UVs, and out-of-range constant borders.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "device/cpu/cpu_textures.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

struct TextureSampleJob
{
    uint32_t texId;
    uint32_t addrU;
    uint32_t addrV;
    uint32_t pad0;
    float u;
    float v;
    float dUvDx[2];
    float dUvDy[2];
    float lodBias;
    float pad1;
};

struct TextureSampleResult
{
    float rgba[4];
    uint32_t hit;
    uint32_t pad[3];
};

uint16_t floatToHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = int((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0)
        return uint16_t(sign);
    if (exp >= 31)
        return uint16_t(sign | 0x7c00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

struct FormatSpec
{
    ucr::TextureImage::Format format;
    const char* name;
    MTLPixelFormat metalFormat;
    int channels;
    float tol;
};

const FormatSpec kFormats[] = {
    {ucr::TextureImage::Format::R8, "R8", MTLPixelFormatR8Unorm, 1, 2e-3f},
    {ucr::TextureImage::Format::R8Srgb, "R8Srgb", MTLPixelFormatR8Unorm_sRGB, 1, 3e-3f},
    {ucr::TextureImage::Format::Rg8, "Rg8", MTLPixelFormatRG8Unorm, 2, 2e-3f},
    {ucr::TextureImage::Format::Rgba8, "Rgba8", MTLPixelFormatRGBA8Unorm, 4, 2e-3f},
    {ucr::TextureImage::Format::Rgba8Srgb, "Rgba8Srgb", MTLPixelFormatRGBA8Unorm_sRGB, 4, 3e-3f},
    {ucr::TextureImage::Format::R16Float, "R16Float", MTLPixelFormatR16Float, 1, 2e-3f},
    {ucr::TextureImage::Format::Rg16Float, "Rg16Float", MTLPixelFormatRG16Float, 2, 2e-3f},
    {ucr::TextureImage::Format::Rgba16Float, "Rgba16Float", MTLPixelFormatRGBA16Float, 4, 2e-3f},
    {ucr::TextureImage::Format::Rgba32Float, "Rgba32Float", MTLPixelFormatRGBA32Float, 4, 5e-4f},
};

const char* addrName(uint32_t m)
{
    switch (m)
    {
    case UCR_ADDRESS_PERIODIC: return "periodic";
    case UCR_ADDRESS_CLAMP: return "clamp";
    case UCR_ADDRESS_MIRROR: return "mirror";
    case UCR_ADDRESS_CONSTANT: return "constant";
    default: return "?";
    }
}

// Build a deterministic 8x8 texture with distinct texels per pixel & channel (4 mip levels: 8, 4, 2, 1).
std::shared_ptr<ucr::TextureImage> makeTestImage(const FormatSpec& spec, int seedOffset = 0)
{
    constexpr int W = 8, H = 8;
    auto img = std::make_shared<ucr::TextureImage>();
    img->width = W;
    img->height = H;
    img->format = spec.format;
    const size_t n = W * H;
    std::vector<uint8_t> bytes(n * img->bytesPerPixel(), 0);
    auto val01 = [&](int x, int y, int c) {
        const int idx = (y * W + x) * 4 + c + seedOffset * 7;
        // Include 0 and 1 endpoints plus varied intermediates.
        if (x == 0 && y == 0 && c == 0 && seedOffset == 0)
            return 0.0f;
        if (x == W - 1 && y == H - 1 && c == 0 && seedOffset == 0)
            return 1.0f;
        return float((idx * 37 + 19) % 256) / 255.0f;
    };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
        {
            const size_t p = size_t(y * W + x);
            switch (spec.format)
            {
            case ucr::TextureImage::Format::R8:
            case ucr::TextureImage::Format::R8Srgb:
                bytes[p] = uint8_t(std::lround(val01(x, y, 0) * 255.0f));
                break;
            case ucr::TextureImage::Format::Rg8:
                bytes[p * 2 + 0] = uint8_t(std::lround(val01(x, y, 0) * 255.0f));
                bytes[p * 2 + 1] = uint8_t(std::lround(val01(x, y, 1) * 255.0f));
                break;
            case ucr::TextureImage::Format::Rgba8:
            case ucr::TextureImage::Format::Rgba8Srgb:
                for (int c = 0; c < 4; ++c)
                    bytes[p * 4 + size_t(c)] = uint8_t(std::lround(val01(x, y, c) * 255.0f));
                break;
            case ucr::TextureImage::Format::R16Float:
            {
                const uint16_t h = floatToHalf(val01(x, y, 0) * 4.0f - 1.0f);
                std::memcpy(bytes.data() + p * 2, &h, 2);
                break;
            }
            case ucr::TextureImage::Format::Rg16Float:
            {
                const uint16_t h0 = floatToHalf(val01(x, y, 0) * 4.0f - 1.0f);
                const uint16_t h1 = floatToHalf(val01(x, y, 1));
                std::memcpy(bytes.data() + p * 4 + 0, &h0, 2);
                std::memcpy(bytes.data() + p * 4 + 2, &h1, 2);
                break;
            }
            case ucr::TextureImage::Format::Rgba16Float:
                for (int c = 0; c < 4; ++c)
                {
                    const uint16_t h = floatToHalf(val01(x, y, c) * 6.0f - 2.0f);
                    std::memcpy(bytes.data() + p * 8 + size_t(c) * 2, &h, 2);
                }
                break;
            case ucr::TextureImage::Format::Rgba32Float:
                for (int c = 0; c < 4; ++c)
                {
                    float f = val01(x, y, c) * 100.0f - 25.0f;
                    if (x == 2 && y == 1 && c == 0)
                        f = 80000.0f;  // > half max
                    std::memcpy(bytes.data() + p * 16 + size_t(c) * 4, &f, 4);
                }
                break;
            }
        }
    img->setPixels(std::move(bytes));
    return img;
}

id<MTLTexture> uploadMetalTexture(id<MTLDevice> device, const FormatSpec& spec, const ucr::TextureImage& img,
                                  const std::vector<ucr::TextureImage::MipLevel>& mips)
{
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:spec.metalFormat
                                                           width:NSUInteger(img.width)
                                                          height:NSUInteger(img.height)
                                                       mipmapped:!mips.empty()];
    desc.mipmapLevelCount = 1u + mips.size();
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    if (spec.channels == 1)
        desc.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleRed,
                                                     MTLTextureSwizzleRed, MTLTextureSwizzleOne);
    else if (spec.channels == 2)
        desc.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleRed,
                                                     MTLTextureSwizzleRed, MTLTextureSwizzleGreen);
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    auto px = img.pixels();
    [tex replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(img.width), NSUInteger(img.height))
           mipmapLevel:0
             withBytes:px->data()
           bytesPerRow:NSUInteger(img.width) * img.bytesPerPixel()];
    for (size_t lvl = 0; lvl < mips.size(); ++lvl)
    {
        const ucr::TextureImage::MipLevel& m = mips[lvl];
        [tex replaceRegion:MTLRegionMake2D(0, 0, NSUInteger(m.width), NSUInteger(m.height))
               mipmapLevel:lvl + 1u
                 withBytes:m.pixels.data()
               bytesPerRow:NSUInteger(m.width) * img.bytesPerPixel()];
    }
    return tex;
}

}  // namespace

int main(int argc, char** argv)
{
    @autoreleasepool
    {
        if (argc < 2)
        {
            std::fprintf(stderr, "usage: texture_parity_test <texture_parity_kernel.metallib>\n");
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device)
        {
            std::fprintf(stderr, "no Metal device available\n");
            return 2;
        }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
        if (!lib)
        {
            std::fprintf(stderr, "cannot load metallib: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"ucr_texture_parity_kernel"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso)
        {
            std::fprintf(stderr, "cannot create pipeline: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }

        // Build 9 format textures + 1 UDIM parent entry (index 9) pointing to 2 loaded tiles (10, 11)
        // + 1 missing tile (12) = 13 table entries total.
        std::vector<std::shared_ptr<ucr::TextureImage>> images;
        std::vector<ucr::CpuTexture> cpuTextures;
        std::vector<id<MTLTexture>> metalTextures;
        std::vector<UcrTextureGpu> cpuTable;
        std::vector<UcrTextureGpu> metalTable;
        std::vector<std::string> entryNames;
        std::vector<float> entryTols;

        auto addLoadedEntry = [&](const FormatSpec& spec, const std::string& label, int seed) {
            auto img = makeTestImage(spec, seed);
            std::vector<ucr::TextureImage::MipLevel> mips = ucr::buildTextureMipChain(*img);
            id<MTLTexture> mtex = uploadMetalTexture(device, spec, *img, mips);
            const uint64_t cpuIdx = uint64_t(cpuTextures.size());
            cpuTextures.push_back({img->pixels(), img->width, img->height, img->format, std::move(mips)});
            images.push_back(std::move(img));
            metalTextures.push_back(mtex);

            UcrTextureGpu ce{};
            ce.handle = cpuIdx;
            ce.flags = UCR_TEXTURE_LOADED;
            cpuTable.push_back(ce);

            UcrTextureGpu me{};
            const MTLResourceID rid = mtex.gpuResourceID;
            std::memcpy(&me.handle, &rid, sizeof(rid));
            me.flags = UCR_TEXTURE_LOADED;
            metalTable.push_back(me);
            entryNames.push_back(label);
            entryTols.push_back(spec.tol);
        };

        for (const FormatSpec& spec : kFormats)
            addLoadedEntry(spec, spec.name, 0);

        // UDIM parent at index 9, with 3 tiles starting at index 10 (1001 loaded, 1002 loaded, 1003 missing).
        const uint32_t udimId = uint32_t(cpuTable.size());
        {
            UcrTextureGpu u{};
            u.flags = UCR_TEXTURE_UDIM;
            u.udimFirst = udimId + 1;
            u.udimCount = 3;
            cpuTable.push_back(u);
            metalTable.push_back(u);
            entryNames.push_back("UDIM");
            entryTols.push_back(kFormats[3].tol);
        }
        addLoadedEntry(kFormats[3], "UDIM_1001", 1);
        addLoadedEntry(kFormats[3], "UDIM_1002", 2);
        {
            UcrTextureGpu missing{};
            cpuTable.push_back(missing);
            metalTable.push_back(missing);
            entryNames.push_back("UDIM_1003_missing");
            entryTols.push_back(0.0f);
        }

        // Tricky UV coordinates: texel centers, exact edges, half-texel steps, negative/wrapped.
        const std::vector<std::pair<float, float>> uvs = {
            {0.0f, 0.0f},       {0.125f, 0.125f},   {0.375f, 0.625f},  {0.875f, 0.875f},
            {1.0f, 1.0f},       {0.5f, 0.5f},       {0.25f, 0.75f},    {0.333f, 0.719f},
            {-0.001f, 0.5f},    {1.001f, 0.5f},     {0.5f, -0.001f},   {0.5f, 1.001f},
            {-0.25f, 0.625f},   {-1.37f, -0.42f},   {1.37f, 2.61f},    {2.0f, -0.5f},
        };
        const uint32_t modes[4] = {
            UCR_ADDRESS_PERIODIC, UCR_ADDRESS_CLAMP, UCR_ADDRESS_MIRROR, UCR_ADDRESS_CONSTANT};

        std::vector<TextureSampleJob> jobs;
        for (uint32_t tid = 0; tid < uint32_t(std::size(kFormats)); ++tid)
            for (uint32_t au : modes)
                for (uint32_t av : modes)
                    for (const auto& [u, v] : uvs)
                        jobs.push_back({tid, au, av, 0u, u, v, {0.0f, 0.0f}, {0.0f, 0.0f}, 0.0f, 0.0f});

        // Trilinear mipmap jobs across all 9 formats: integer and fractional LODs + lodBias.
        struct MipCase { float du; float dv; float bias; };
        const MipCase mipCases[] = {
            {0.125f, 0.0f, 0.0f},     // lod = 0.0 (1 texel)
            {0.17678f, 0.0f, 0.0f},   // lod = 0.5
            {0.25f, 0.0f, 0.0f},      // lod = 1.0 (2 texels)
            {0.0f, 0.33f, 0.0f},      // lod ~ 1.4
            {0.5f, 0.0f, 0.0f},       // lod = 2.0 (4 texels)
            {0.75f, 0.25f, 0.0f},     // lod ~ 2.66
            {1.5f, 0.0f, 0.0f},       // lod = 3.0 (clamped max mip)
            {0.125f, 0.0f, 1.5f},     // lod = 0.0 + 1.5 bias = 1.5
            {0.5f, 0.0f, -1.0f},      // lod = 2.0 - 1.0 bias = 1.0
        };
        const std::pair<float, float> mipUvs[] = {{0.31f, 0.67f}, {0.75f, 0.25f}, {-0.23f, 1.41f}};
        for (uint32_t tid = 0; tid < uint32_t(std::size(kFormats)); ++tid)
            for (const MipCase& mc : mipCases)
                for (const auto& [u, v] : mipUvs)
                    for (uint32_t m : {UCR_ADDRESS_PERIODIC, UCR_ADDRESS_CLAMP, UCR_ADDRESS_MIRROR})
                        jobs.push_back({tid, m, m, 0u, u, v, {mc.du, 0.0f}, {0.0f, mc.dv}, mc.bias, 0.0f});

        // UDIM queries: tile 1001, tile 1002, boundaries, missing tile 1003, out-of-range.
        const std::vector<std::pair<float, float>> udimUvs = {
            {0.35f, 0.65f}, {1.42f, 0.28f}, {0.999f, 0.5f}, {1.001f, 0.5f},
            {0.0f, 0.0f},   {1.0f, 0.5f},   {2.5f, 0.5f},   {-0.1f, 0.5f},
            {0.5f, 1.2f},   {10.2f, 0.5f},
        };
        for (const auto& [u, v] : udimUvs)
            jobs.push_back({udimId, UCR_ADDRESS_PERIODIC, UCR_ADDRESS_PERIODIC, 0u, u, v,
                            {0.0f, 0.0f}, {0.0f, 0.0f}, 0.0f, 0.0f});

        const uint32_t texCount = uint32_t(metalTable.size());
        const uint32_t jobCount = uint32_t(jobs.size());

        id<MTLBuffer> texBuf = [device newBufferWithBytes:metalTable.data()
                                                   length:metalTable.size() * sizeof(UcrTextureGpu)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> jobBuf = [device newBufferWithBytes:jobs.data()
                                                   length:jobs.size() * sizeof(TextureSampleJob)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf = [device newBufferWithLength:jobs.size() * sizeof(TextureSampleResult)
                                                   options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:texBuf offset:0 atIndex:0];
        [enc setBytes:&texCount length:sizeof(texCount) atIndex:1];
        [enc setBuffer:jobBuf offset:0 atIndex:2];
        [enc setBytes:&jobCount length:sizeof(jobCount) atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        for (id<MTLTexture> t : metalTextures)
            [enc useResource:t usage:MTLResourceUsageRead];
        const NSUInteger tg = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 64);
        [enc dispatchThreads:MTLSizeMake(jobCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        const auto* gpuResults = static_cast<const TextureSampleResult*>(outBuf.contents);
        ucr::CpuTextures cpuTex{cpuTable.data(), texCount, cpuTextures.data()};

        int failures = 0;
        float worstRel = 0.0f;
        for (uint32_t i = 0; i < jobCount; ++i)
        {
            const TextureSampleJob& job = jobs[i];
            float cpuRgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool cpuHit = cpuTex.sample(job.texId, job.u, job.v, job.addrU, job.addrV,
                                              ucr_make_float2(job.dUvDx[0], job.dUvDx[1]),
                                              ucr_make_float2(job.dUvDy[0], job.dUvDy[1]),
                                              job.lodBias, cpuRgba);
            const TextureSampleResult& gpu = gpuResults[i];
            const bool gpuHit = gpu.hit != 0u;

            if (cpuHit != gpuHit)
            {
                ++failures;
                if (failures <= 20)
                    std::printf("FAIL hit mismatch [%s %s/%s uv=(%g,%g)]: cpu=%d gpu=%d\n",
                                entryNames[job.texId].c_str(), addrName(job.addrU), addrName(job.addrV),
                                job.u, job.v, int(cpuHit), int(gpuHit));
                continue;
            }
            if (!cpuHit)
                continue;

            const float tol = entryTols[job.texId];
            // Apple GPU hardware trilinear filtering uses 8-bit sub-texel & mip blend weights (1/256),
            // so compute the exact local neighborhood span across active mip level(s) for tight bounds.
            float span[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            {
                uint32_t tid = job.texId, au = job.addrU, av = job.addrV;
                float lu = job.u, lv = job.v;
                if (ucr_find_texels(cpuTable.data(), texCount, tid, lu, lv, au, av))
                {
                    const uint32_t edges =
                        au == av && (au == UCR_ADDRESS_PERIODIC || au == UCR_ADDRESS_MIRROR) ? au : UCR_ADDRESS_CLAMP;
                    if (edges == UCR_ADDRESS_CLAMP)
                    {
                        lu = ucr_wrap(lu, au);
                        lv = ucr_wrap(lv, av);
                    }
                    const ucr::CpuTexture& im = cpuTextures[cpuTable[tid].handle];
                    const int maxLvl = im.levelCount() - 1;
                    float lod = 0.0f;
                    if (maxLvl > 0)
                    {
                        const float rx = job.dUvDx[0] * float(im.width), ry = job.dUvDx[1] * float(im.height);
                        const float sx = job.dUvDy[0] * float(im.width), sy = job.dUvDy[1] * float(im.height);
                        const float rho2 = std::max(rx * rx + ry * ry, sx * sx + sy * sy);
                        if (rho2 > 0.0f && std::isfinite(rho2))
                            lod = std::clamp(0.5f * std::log2(rho2) + job.lodBias, 0.0f, float(maxLvl));
                    }
                    const int l0 = std::min(int(std::floor(lod)), maxLvl);
                    const int l1 = std::min(l0 + 1, maxLvl);
                    float lo[4] = {1e30f, 1e30f, 1e30f, 1e30f}, hi[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    for (int lvl : {l0, l1})
                    {
                        const int lw = im.levelWidth(lvl), lh = im.levelHeight(lvl);
                        const int64_t x0 = int64_t(std::floor(lu * float(lw) - 0.5f));
                        const int64_t y0 = int64_t(std::floor(lv * float(lh) - 0.5f));
                        for (int k = 0; k < 4; ++k)
                        {
                            float t[4];
                            im.fetchLevel(lvl, ucr::wrapTexel(x0 + (k & 1), lw, edges),
                                          ucr::wrapTexel(y0 + (k >> 1), lh, edges), t);
                            for (int c = 0; c < 4; ++c)
                            {
                                lo[c] = std::min(lo[c], t[c]);
                                hi[c] = std::max(hi[c], t[c]);
                            }
                        }
                    }
                    for (int c = 0; c < 4; ++c)
                        span[c] = std::max(1.0f, hi[c] - lo[c]);
                }
            }
            float maxDiff = 0.0f;
            bool ok = true;
            for (int c = 0; c < 4; ++c)
            {
                const float scale = std::max(span[c], std::max(std::fabs(cpuRgba[c]), std::fabs(gpu.rgba[c])));
                const float rel = std::fabs(cpuRgba[c] - gpu.rgba[c]) / scale;
                maxDiff = std::max(maxDiff, rel);
                const float bound = std::max(tol, 0.0085f);
                if (!(rel <= bound))
                    ok = false;
            }
            worstRel = std::max(worstRel, maxDiff);
            if (!ok)
            {
                ++failures;
                if (failures <= 20)
                    std::printf("FAIL [%s %s/%s uv=(%g,%g) d=(%g,%g) bias=%g]: cpu=(%.5f,%.5f,%.5f,%.5f) gpu=(%.5f,%.5f,%.5f,%.5f) rel=%g\n",
                                entryNames[job.texId].c_str(), addrName(job.addrU), addrName(job.addrV),
                                job.u, job.v, job.dUvDx[0], job.dUvDy[1], job.lodBias,
                                cpuRgba[0], cpuRgba[1], cpuRgba[2], cpuRgba[3],
                                gpu.rgba[0], gpu.rgba[1], gpu.rgba[2], gpu.rgba[3], maxDiff);
            }
        }

        std::printf("texture_parity_test: %u lookups across %zu formats + UDIMs, max rel diff = %.6f, %d failures\n",
                    jobCount, std::size(kFormats), worstRel, failures);
        return failures == 0 ? 0 : 1;
    }
}
