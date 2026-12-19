// Random numbers: OpenQMC's Owen-scrambled Sobol sequence (third_party/oqmc), per pixel and
// sample (docs/ARCHITECTURE.md §7.3). Each draw takes a new domain of the pixel's sampler, so
// draws are independent of each other, while the values of one draw (2 or 3 of them) are
// stratified together across the pixel's samples: use ucr_rng_next2 and ucr_rng_next3 for
// the parts of one decision (a light sample's two coordinates, a BSDF sample's three).
#pragma once

#include "kernel/compat/compat.h"

#define OQMC_FORCE_SCALAR
#include "third_party/oqmc/oqmc/sobol.h"

struct UcrRng
{
    oqmc::SobolSampler sampler;
    uint32_t dimension;  // the domain of the next draw
};

// A pixel's sampler for one of its samples. OpenQMC's sequences are 2^16 samples long; later
// ones start another sequence (its "frame"), and each seed its own run of them.
ucr_device_fn UcrRng ucr_rng_init(uint32_t x, uint32_t y, uint32_t sample, uint32_t seed = 0u)
{
    UcrRng rng;
    rng.sampler = oqmc::SobolSampler(int(x), int(y), int((sample >> 16) + seed * 0x10000u), int(sample & 0xffffu), nullptr);
    rng.dimension = 0u;
    return rng;
}

// A float in [0, 1).
ucr_device_fn float ucr_rng_next(ucr_private UcrRng& rng)
{
    float v[1];
    rng.sampler.newDomain(int(rng.dimension++)).drawSample<1>(v);
    return v[0];
}

// A float in [0, 1) that leaves the draws after it as they were without it: for choices that must
// not change the image. Once between two other draws.
ucr_device_fn float ucr_rng_aside(ucr_private UcrRng& rng)
{
    float v[1];
    rng.sampler.newDomain(int(0x40000000u + rng.dimension)).drawSample<1>(v);
    return v[0];
}

// When in the shutter a path is, 0 to 1; it leaves the other draws as they were too.
ucr_device_fn float ucr_rng_time(ucr_private UcrRng& rng)
{
    float v[1];
    rng.sampler.newDomain(0x60000000).drawSample<1>(v);
    return v[0];
}

// Where on the lens a path starts, in the unit square; it leaves the other draws as they were too.
ucr_device_fn void ucr_rng_lens(ucr_private UcrRng& rng, ucr_private float& a, ucr_private float& b)
{
    float v[2];
    rng.sampler.newDomain(0x60000001).drawSample<2>(v);
    a = v[0];
    b = v[1];
}

ucr_device_fn void ucr_rng_next2(ucr_private UcrRng& rng, ucr_private float& a, ucr_private float& b)
{
    float v[2];
    rng.sampler.newDomain(int(rng.dimension++)).drawSample<2>(v);
    a = v[0];
    b = v[1];
}

ucr_device_fn void ucr_rng_next3(ucr_private UcrRng& rng, ucr_private float& a, ucr_private float& b,
                                 ucr_private float& c)
{
    float v[3];
    rng.sampler.newDomain(int(rng.dimension++)).drawSample<3>(v);
    a = v[0];
    b = v[1];
    c = v[2];
}
