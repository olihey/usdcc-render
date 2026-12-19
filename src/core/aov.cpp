#include "core/aov.h"

namespace ucr {
namespace {

uint32_t rotateLeft(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }

// MurmurHash3_x86_32 (Austin Appleby, public domain), seed 0.
uint32_t murmur3(const std::string& key)
{
    const auto* data = reinterpret_cast<const unsigned char*>(key.data());
    const size_t blocks = key.size() / 4;
    uint32_t h = 0;
    const auto mix = [](uint32_t k) { return rotateLeft(k * 0xcc9e2d51u, 15) * 0x1b873593u; };
    for (size_t i = 0; i < blocks; ++i)
    {
        const unsigned char* b = data + i * 4;
        h ^= mix(uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24);
        h = rotateLeft(h, 13) * 5u + 0xe6546b64u;
    }
    uint32_t tail = 0;
    for (size_t i = key.size(); i > blocks * 4; --i)
        tail = tail << 8 | data[i - 1];
    h ^= mix(tail);
    h ^= uint32_t(key.size());
    h = (h ^ (h >> 16)) * 0x85ebca6bu;
    h = (h ^ (h >> 13)) * 0xc2b2ae35u;
    return h ^ (h >> 16);
}

}  // namespace

const char* cryptoLayerName(uint32_t layer)
{
    static const char* const names[UCR_CRYPTO_LAYERS] = {"cryptoObject", "cryptoMaterial", "cryptoAsset"};
    return layer < UCR_CRYPTO_LAYERS ? names[layer] : "";
}

uint32_t cryptoHash(const std::string& name)
{
    const uint32_t hash = murmur3(name);
    // Denormals, infinities and NaNs do not survive every compositor.
    const uint32_t exponent = hash >> 23 & 255u;
    return exponent == 0u || exponent == 255u ? hash ^ 1u << 23 : hash;
}

AovName parseAovName(const std::string& name)
{
    AovName aov;
    const auto is = [&](const char* text) { return name == text; };
    const auto plain = [&](AovName::Kind kind, int components) {
        aov.kind = kind;
        aov.components = components;
        return aov;
    };
    if (is("color"))
        return plain(AovName::Kind::Color, 4);
    if (is("depth"))
        return plain(AovName::Kind::Depth, 1);
    if (is("primId"))
        return plain(AovName::Kind::PrimId, 1);
    if (is("instanceId"))
        return plain(AovName::Kind::InstanceId, 1);
    if (is("elementId"))
        return plain(AovName::Kind::ElementId, 1);

    static const struct
    {
        const char* name;
        uint32_t type;
        int components;
    } channels[] = {
        {"normal", UCR_AOV_NORMAL, 3},
        {"Neye", UCR_AOV_NEYE, 3},
        {"Peye", UCR_AOV_PEYE, 3},
        {"cameraDepth", UCR_AOV_CAMERA_DEPTH, 1},
        {"albedo", UCR_AOV_ALBEDO, 3},
        {"diffuseAlbedo", UCR_AOV_DIFFUSE_ALBEDO, 3},
        {"specularAlbedo", UCR_AOV_SPECULAR_ALBEDO, 3},
        {"roughness", UCR_AOV_ROUGHNESS, 1},
        {"sampleCount", UCR_AOV_SAMPLE_COUNT, 1},
        {"denoiseAlbedo", UCR_AOV_DENOISE_ALBEDO, 3},
        {"denoiseNormal", UCR_AOV_DENOISE_NORMAL, 3},
    };
    for (const auto& channel : channels)
        if (is(channel.name))
        {
            aov.type = channel.type;
            return plain(AovName::Kind::Channel, channel.components);
        }
    const struct
    {
        std::string prefix;
        uint32_t type;
    } texts[] = {{"lpe:", UCR_AOV_LPE}, {"primvars:", UCR_AOV_PRIMVAR}};
    for (const auto& text : texts)
        if (name.size() > text.prefix.size() && name.compare(0, text.prefix.size(), text.prefix) == 0)
        {
            aov.type = text.type;
            aov.text = name.substr(text.prefix.size());
            return plain(AovName::Kind::Channel, text.type == UCR_AOV_LPE ? 4 : 3);
        }
    for (uint32_t layer = 0; layer < UCR_CRYPTO_LAYERS; ++layer)
        for (uint32_t level = 0; level < UCR_CRYPTO_SLOTS / 2; ++level)
            if (name == std::string(cryptoLayerName(layer)) + "0" + std::to_string(level))
            {
                aov.layer = layer;
                aov.rank = level * 2;
                return plain(AovName::Kind::Crypto, 4);
            }
    return aov;
}

}  // namespace ucr
