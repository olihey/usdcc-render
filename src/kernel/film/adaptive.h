// Adaptive sampling: when a pixel's noise is low enough to stop taking samples there.
//
// Every second sample is also added, doubled, to a half buffer; with the full sum I and that
// half sum A over n samples, the pixel's relative error is
//     (|I - A|_1 / n) / sqrt(|I|_1 / n)   (|v|_1: the sum of the channels' absolute values)
// (Cycles' measure, from Dammertz et al., "A hierarchical automatic stopping condition for
// Monte Carlo global illumination"). It is checked only at even sample counts, so both halves
// hold the same number of samples, and only from minSamples on. A pixel stops when every pixel
// of its 3x3 neighbourhood is below the threshold, so no lone pixel stops in a noisy region.
// Each pixel keeps its own sample count and is divided by it, so stopped pixels stay unbiased.
#pragma once

#include "kernel/compat/compat.h"

// The pixel count word: samples taken, and whether the pixel has stopped.
#define UCR_PIXEL_STOPPED 0x80000000u
#define UCR_PIXEL_COUNT_MASK 0x7fffffffu

ucr_device_fn float ucr_adaptive_error(ucr_float3 sum, ucr_float3 halfSum, float samples)
{
    const float inv = 1.0f / samples;
    const float difference = (fabs(sum.x - halfSum.x) + fabs(sum.y - halfSum.y) + fabs(sum.z - halfSum.z)) * inv;
    // Absolute values: a pattern can carry negative values, which must still be able to stop.
    const float level = sqrt((fabs(sum.x) + fabs(sum.y) + fabs(sum.z)) * inv);
    return difference / (0.0001f + level);
}
