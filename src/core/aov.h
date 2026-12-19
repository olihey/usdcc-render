// What the renderer's AOVs are called (docs/ARCHITECTURE.md §9): Hydra's names, "lpe:" and
// "primvars:" ones, our own guides, and Cryptomatte's layers, two ranks an AOV.
#pragma once

#include "kernel/film/aov_types.h"

#include <cstdint>
#include <string>

namespace ucr {

struct AovName
{
    enum class Kind
    {
        None,     // not one of ours
        Color,
        Depth,
        PrimId,
        InstanceId,
        ElementId,
        Channel,  // UcrAovChannel: type, and text for a primvar's name or an expression
        Crypto,   // layer and rank
    };
    Kind kind = Kind::None;
    uint32_t type = 0;      // UCR_AOV_*
    std::string text;       // the primvar, the light path expression
    uint32_t layer = 0;     // Cryptomatte: 0 objects, 1 materials, 2 assets
    uint32_t rank = 0;      // and its first rank: "cryptoObject01" holds ranks 2 and 3
    int components = 4;     // floats an application gets, of the channel's four
};

AovName parseAovName(const std::string& name);

// Cryptomatte AOVs an image has when nothing says otherwise: six ranks, two an AOV.
constexpr uint32_t kCryptoLevels = 3;
// "cryptoObject", "cryptoMaterial", "cryptoAsset".
const char* cryptoLayerName(uint32_t layer);

// Cryptomatte's hash of a name: MurmurHash3, changed where its bits are no ordinary float.
uint32_t cryptoHash(const std::string& name);

}  // namespace ucr
