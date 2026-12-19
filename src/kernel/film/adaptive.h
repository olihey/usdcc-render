// Adaptive sampling: when a pixel's noise is low enough to stop taking samples there.
//
// Every second sample is also added, doubled, to a half buffer; with the full sum I and that
// half sum A over n samples, the pixel's relative error is
//     (|I - A|_1 / n) / sqrt(|I|_1 / n)   (|v|_1: the sum of the channels' absolute values)
// (Cycles' measure, from Dammertz et al., "A hierarchical automatic stopping condition for
// Monte Carlo global illumination"). It is checked only at even sample counts, so both halves
// hold the same number of samples, and only from minSamples on. Each pixel keeps its own sample
// count and is divided by it.
//
// A pixel stops when the others of its 5x5 neighbourhood are all below the threshold. Its own
// error has no say: the samples that miss a bright light make a pixel dark and its error small
// at once, so a pixel that decided by its own samples would stop more often while it is too
// dark, and the image would darken (docs/ARCHITECTURE.md §7.3 has the numbers). What the
// neighbours say depends on their samples alone.
#pragma once

#include "kernel/compat/compat.h"

// The pixel count word: samples taken, and whether the pixel has stopped.
#define UCR_PIXEL_STOPPED 0x80000000u
#define UCR_PIXEL_COUNT_MASK 0x7fffffffu

// How far the neighbours reach that decide for a pixel.
#define UCR_ADAPTIVE_REACH 2

ucr_device_fn float ucr_adaptive_error(ucr_float3 sum, ucr_float3 halfSum, float samples)
{
    const float inv = 1.0f / samples;
    const float difference = (fabs(sum.x - halfSum.x) + fabs(sum.y - halfSum.y) + fabs(sum.z - halfSum.z)) * inv;
    // Absolute values: a pattern can carry negative values, which must still be able to stop.
    const float level = sqrt((fabs(sum.x) + fabs(sum.y) + fabs(sum.z)) * inv);
    return difference / (0.0001f + level);
}
