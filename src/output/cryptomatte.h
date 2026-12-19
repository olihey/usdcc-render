// Cryptomatte's file metadata (docs/ARCHITECTURE.md §9): what a compositor needs to turn the ids
// of a layer back into names, per the Cryptomatte specification 1.2.
#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace ucr {

// The header attributes of one layer ("cryptoObject"), names by their hash.
std::map<std::string, std::string> cryptoMetadata(const std::string& layer,
                                                  const std::map<uint32_t, std::string>& names);

}  // namespace ucr
