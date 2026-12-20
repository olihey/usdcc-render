// Pre-computed 256x256 OpenQMC blue-noise scrambling tables (keys followed by ranks) for
// Owen-scrambled Sobol sampling. Uploaded once per device and shared across frames.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ucr {

inline constexpr size_t kSobolBlueNoiseSize = 1u << 16;
inline constexpr size_t kSobolBlueNoiseWords = 2u * kSobolBlueNoiseSize;

// Contiguous array of kSobolBlueNoiseWords uint32_t:
//   [0 .. 65535]      key table
//   [65536 .. 131071] rank table
const uint32_t* sobolBlueNoiseTable();

}  // namespace ucr
