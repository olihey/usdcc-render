#include "output/cryptomatte.h"

#include "core/aov.h"

#include <cstdio>

namespace ucr {
namespace {

std::string hex(uint32_t value)
{
    char text[9];
    std::snprintf(text, sizeof(text), "%08x", value);
    return text;
}

std::string quoted(const std::string& name)
{
    std::string out = "\"";
    for (const char c : name)
    {
        if (c == '"' || c == '\\')
            out += '\\';
        if (static_cast<unsigned char>(c) >= 0x20)
        {
            out += c;
            continue;
        }
        char escaped[8];
        std::snprintf(escaped, sizeof(escaped), "\\u%04x", unsigned(static_cast<unsigned char>(c)));
        out += escaped;
    }
    return out + "\"";
}

}  // namespace

std::map<std::string, std::string> cryptoMetadata(const std::string& layer,
                                                  const std::map<uint32_t, std::string>& names)
{
    std::string manifest = "{";
    for (const auto& [id, name] : names)
        manifest += (manifest.size() > 1 ? "," : "") + quoted(name) + ":\"" + hex(id) + "\"";
    manifest += "}";
    const std::string prefix = "cryptomatte/" + hex(cryptoHash(layer)).substr(0, 7) + "/";
    return {{prefix + "name", layer},
            {prefix + "hash", "MurmurHash3_32"},
            {prefix + "conversion", "uint32_to_float32"},
            {prefix + "manifest", manifest}};
}

}  // namespace ucr
