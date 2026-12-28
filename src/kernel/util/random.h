// Random numbers: OpenQMC's Owen-scrambled Sobol sequence (third_party/oqmc), per pixel and
// sample (docs/ARCHITECTURE.md §7.3). When a 256x256 Sobol blue-noise table is supplied
// (progressive viewport and final frames), adjacent pixels receive blue-noise-dithered error
// (Heitz et al. 2019 / OpenQMC SobolBnSampler), which cleans up faster under OIDN at low sample
// counts. Interactive MetalFX frames pass nullptr to keep spatially independent white noise.
// Each draw takes an explicit or sequential domain so multi-component draws (2 or 3 values)
// stay stratified together across a pixel's samples.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/util/bench.h"

#define OQMC_FORCE_SCALAR
#include "third_party/oqmc/oqmc/float.h"
#include "third_party/oqmc/oqmc/owen.h"
#include "third_party/oqmc/oqmc/state.h"

#define UCR_BN_TABLE_SIZE 65536u

// OpenQMC's sobolReversedIndex, the same numbers: dimension D of the Sobol sequence, 16 bits, at an
// index whose 16 bits are reversed. Each bit of the index adds (by exclusive or) a column of the
// dimension's matrix. OpenQMC keeps the columns in local arrays and walks them in a loop with a
// branch, which on a GPU is a thread's stack memory and threads that part. Here the columns are
// constants in straight code; the matrices of the first two dimensions, the bits in reverse and
// Pascal's triangle modulo 2, take a few shifts.
#define UCR_SOBOL_BIT(bit, column) s ^= (0u - ((r >> bit) & 1u)) & column;
template <int D>
ucr_device_fn uint32_t ucr_sobol_reversed_index(uint32_t r)
{
    if (D == 0)
        return oqmc::reverseBits32(r) >> 16u;
    if (D == 1)
    {
        r ^= (r & 0x5555u) << 1u;
        r ^= (r & 0x3333u) << 2u;
        r ^= (r & 0x0f0fu) << 4u;
        r ^= (r & 0x00ffu) << 8u;
        return oqmc::reverseBits32(r) >> 16u;
    }
    uint32_t s = 0u;
    if (D == 2)
    {
        UCR_SOBOL_BIT(0u, 0xaa09u) UCR_SOBOL_BIT(1u, 0x7706u) UCR_SOBOL_BIT(2u, 0x3903u) UCR_SOBOL_BIT(3u, 0x1601u)
        UCR_SOBOL_BIT(4u, 0x09aau) UCR_SOBOL_BIT(5u, 0x0677u) UCR_SOBOL_BIT(6u, 0x0339u) UCR_SOBOL_BIT(7u, 0x0116u)
        UCR_SOBOL_BIT(8u, 0x00a3u) UCR_SOBOL_BIT(9u, 0x0071u) UCR_SOBOL_BIT(10u, 0x003au) UCR_SOBOL_BIT(11u, 0x0017u)
        UCR_SOBOL_BIT(12u, 0x0009u) UCR_SOBOL_BIT(13u, 0x0006u) UCR_SOBOL_BIT(14u, 0x0003u) UCR_SOBOL_BIT(15u, 0x0001u)
    }
    else
    {
        UCR_SOBOL_BIT(0u, 0xa0c3u) UCR_SOBOL_BIT(1u, 0x4041u) UCR_SOBOL_BIT(2u, 0x302du) UCR_SOBOL_BIT(3u, 0x101eu)
        UCR_SOBOL_BIT(4u, 0x0b67u) UCR_SOBOL_BIT(5u, 0x079au) UCR_SOBOL_BIT(6u, 0x02a4u) UCR_SOBOL_BIT(7u, 0x011bu)
        UCR_SOBOL_BIT(8u, 0x00c9u) UCR_SOBOL_BIT(9u, 0x0045u) UCR_SOBOL_BIT(10u, 0x002eu) UCR_SOBOL_BIT(11u, 0x001fu)
        UCR_SOBOL_BIT(12u, 0x000au) UCR_SOBOL_BIT(13u, 0x0004u) UCR_SOBOL_BIT(14u, 0x0003u) UCR_SOBOL_BIT(15u, 0x0001u)
    }
    return s;
}
#undef UCR_SOBOL_BIT

// OpenQMC's shuffledScrambledSobol over the function above: N dimensions, up to 4, of the
// Owen-scrambled sequence at an index, shuffled. tests/random_test.cpp holds the two together.
template <int N>
ucr_device_fn void ucr_scrambled_sobol(uint32_t index, uint32_t seed, ucr_private uint32_t* sample)
{
    const uint32_t r = oqmc::reverseAndShuffle(index, seed) >> 16u;
    sample[0] = oqmc::scrambleAndReverse(ucr_sobol_reversed_index<0>(r), seed);
    if (N > 1)
        sample[1] = oqmc::scrambleAndReverse(ucr_sobol_reversed_index<1>(r), oqmc::rotateBytes(seed, 1));
    if (N > 2)
        sample[2] = oqmc::scrambleAndReverse(ucr_sobol_reversed_index<2>(r), oqmc::rotateBytes(seed, 2));
    if (N > 3)
        sample[3] = oqmc::scrambleAndReverse(ucr_sobol_reversed_index<3>(r), oqmc::rotateBytes(seed, 3));
}

struct UcrRng
{
    oqmc::State64Bit state;
    ucr_global const uint32_t* bnTable;  // nullptr -> white-noise Sobol; non-null -> SobolBn
    uint32_t dimension;                  // default domain for sequential draws
};

// A pixel's sampler for one of its samples. OpenQMC's sequences are 2^16 samples long; later
// ones start another sequence (its "frame"), and each seed its own run of them.
ucr_device_fn UcrRng ucr_rng_init(uint32_t x, uint32_t y, uint32_t sample, uint32_t seed = 0u,
                                  ucr_global const uint32_t* bnTable = nullptr)
{
    UcrRng rng;
    rng.state = oqmc::State64Bit(int(x), int(y), int((sample >> 16) + seed * 0x10000u), int(sample & 0xffffu));
    rng.bnTable = bnTable;
    if (!bnTable)
        rng.state = rng.state.pixelDecorrelate();
    rng.dimension = 0u;
    return rng;
}

// Drops blue-noise table lookups for deeper bounces (>= 2), where neighbouring pixels have
// already diverged spatially: switches to zero-memory Owen-scrambled Sobol.
ucr_device_fn void ucr_rng_drop_blue_noise(ucr_private UcrRng& rng)
{
    if (!rng.bnTable)
        return;
    rng.state = rng.state.pixelDecorrelate();
    rng.bnTable = nullptr;
}

template <int N>
ucr_device_fn void ucr_rng_draw(ucr_private const UcrRng& rng, uint32_t domain, ucr_private float out[N])
{
    const oqmc::State64Bit d = rng.state.newDomain(int(domain));
    const uint32_t h = oqmc::pcg::output(d.patternId);
    uint32_t raw[N];
    if (ucr_ablated(UCR_ABLATE_HASH_SAMPLER))
    {
        // Benchmarks only (kernel/util/bench.h): white noise, one hash a value.
        uint32_t s = h ^ (uint32_t(d.sampleId) * 0x9e3779b9u) ^ (uint32_t(d.pixelId) * 0x85ebca6bu);
        for (int i = 0; i < N; ++i)
        {
            s = s * 747796405u + 2891336453u;
            const uint32_t word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
            raw[i] = (word >> 22u) ^ word;
        }
    }
    else if (rng.bnTable)
    {
        // Matches oqmc::SobolBnImpl::drawSample bit-for-bit: 2D toroidal shift into interleaved
        // (key, rank) pairs so each lookup touches a single cache line.
        const uint32_t px = uint32_t(d.pixelId) & 0xffu;
        const uint32_t py = (uint32_t(d.pixelId) >> 8u) & 0xffu;
        const uint32_t idx = ((px + (h & 0xffu)) & 0xffu) | (((py + ((h >> 8u) & 0xffu)) & 0xffu) << 8u);
        const uint32_t key = rng.bnTable[idx * 2u + 0u];
        const uint32_t rank = rng.bnTable[idx * 2u + 1u];
        ucr_scrambled_sobol<N>(uint32_t(d.sampleId) ^ rank, key, raw);
    }
    else
    {
        ucr_scrambled_sobol<N>(uint32_t(d.sampleId), h, raw);
    }
    for (int i = 0; i < N; ++i)
        out[i] = oqmc::uintToFloat(raw[i]);
}

// Explicit-domain draws: keep neighbouring pixels on the same domain across branches so blue-noise
// correlation and QMC stratification survive cutouts, volumes and varying materials.
ucr_device_fn float ucr_rng_at(ucr_private const UcrRng& rng, uint32_t domain)
{
    float v[1];
    ucr_rng_draw<1>(rng, domain, v);
    return v[0];
}

ucr_device_fn void ucr_rng_at2(ucr_private const UcrRng& rng, uint32_t domain, ucr_private float& a,
                               ucr_private float& b)
{
    float v[2];
    ucr_rng_draw<2>(rng, domain, v);
    a = v[0];
    b = v[1];
}

ucr_device_fn void ucr_rng_at3(ucr_private const UcrRng& rng, uint32_t domain, ucr_private float& a,
                               ucr_private float& b, ucr_private float& c)
{
    float v[3];
    ucr_rng_draw<3>(rng, domain, v);
    a = v[0];
    b = v[1];
    c = v[2];
}

ucr_device_fn void ucr_rng_at4(ucr_private const UcrRng& rng, uint32_t domain, ucr_private float& a,
                               ucr_private float& b, ucr_private float& c, ucr_private float& d)
{
    float v[4];
    ucr_rng_draw<4>(rng, domain, v);
    a = v[0];
    b = v[1];
    c = v[2];
    d = v[3];
}

// A float in [0, 1).
ucr_device_fn float ucr_rng_next(ucr_private UcrRng& rng)
{
    return ucr_rng_at(rng, rng.dimension++);
}

// A float in [0, 1) that leaves the draws after it as they were without it: for choices that must
// not change the image. Once between two other draws.
ucr_device_fn float ucr_rng_aside(ucr_private const UcrRng& rng)
{
    return ucr_rng_at(rng, 0x40000000u + rng.dimension);
}

// When in the shutter a path is, 0 to 1; it leaves the other draws as they were too.
ucr_device_fn float ucr_rng_time(ucr_private const UcrRng& rng)
{
    return ucr_rng_at(rng, 0x60000000u);
}

// Where on the lens a path starts, in the unit square; it leaves the other draws as they were too.
ucr_device_fn void ucr_rng_lens(ucr_private const UcrRng& rng, ucr_private float& a, ucr_private float& b)
{
    ucr_rng_at2(rng, 0x60000001u, a, b);
}

// Per-path stochastic RGB wavelength samples, in [0, 1)^3; independent of other path draws.
ucr_device_fn void ucr_rng_wavelengths(ucr_private const UcrRng& rng, ucr_private float& a, ucr_private float& b,
                                       ucr_private float& c)
{
    ucr_rng_at3(rng, 0x60000002u, a, b, c);
}

ucr_device_fn void ucr_rng_next2(ucr_private UcrRng& rng, ucr_private float& a, ucr_private float& b)
{
    ucr_rng_at2(rng, rng.dimension++, a, b);
}

ucr_device_fn void ucr_rng_next3(ucr_private UcrRng& rng, ucr_private float& a, ucr_private float& b,
                                 ucr_private float& c)
{
    ucr_rng_at3(rng, rng.dimension++, a, b, c);
}
