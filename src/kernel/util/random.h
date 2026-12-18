// Random numbers. M1 uses a hash per pixel, sample and dimension; M3 replaces it with
// OpenQMC's Owen-scrambled Sobol (docs/ARCHITECTURE.md §7.3).
#pragma once

#include "kernel/compat/compat.h"

ucr_device_fn uint32_t ucr_pcg_hash(uint32_t v)
{
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

struct UcrRng
{
    uint32_t state;
};

ucr_device_fn UcrRng ucr_rng_init(uint32_t pixel, uint32_t sample)
{
    UcrRng rng;
    rng.state = ucr_pcg_hash(pixel ^ ucr_pcg_hash(sample + 0x9e3779b9u));
    return rng;
}

// A float in [0, 1).
ucr_device_fn float ucr_rng_next(ucr_private UcrRng& rng)
{
    rng.state = rng.state * 747796405u + 2891336453u;
    const uint32_t word = ((rng.state >> ((rng.state >> 28u) + 4u)) ^ rng.state) * 277803737u;
    return float((word >> 22u) ^ word) * (1.0f / 4294967296.0f);
}
