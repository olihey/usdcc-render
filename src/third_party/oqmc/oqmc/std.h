// usdcc-render: the C++ standard headers the sampler includes, or stand-ins for them in Metal
// Shading Language, which has none (see ../README.md).
#pragma once

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
namespace std
{
using ::int32_t;
using ::int64_t;
using ::size_t;
using ::uint16_t;
using ::uint32_t;
using ::uint64_t;
using ::uint8_t;
using metal::fmin;
}  // namespace std
// assert comes with metal_stdlib.
#else
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#endif
