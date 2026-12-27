// Builds the importance map the kernels sample a dome's texture by (kernel/light/dome.h,
// docs/ARCHITECTURE.md §7.2).
#pragma once

#include <cstdint>
#include <vector>

namespace ucr {

struct DomeMap
{
    uint32_t width = 0;  // 0: nothing to sample by, the image is black
    uint32_t height = 0;
    uint32_t parts = 0;  // UcrLightGpu::mapParts
    // As UcrLightGpu::dataOffset has it, whole groups of four.
    std::vector<float> data;
};

// weight: how likely each texel of a width x height grid is, row by row, to no particular scale.
DomeMap buildDomeMap(const std::vector<double>& weight, int width, int height);

}  // namespace ucr
