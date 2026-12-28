// The deep bounces in a dispatch of their own (ucr:deepPass, docs/ARCHITECTURE.md §7.1): a sample's
// first dispatch takes every path up to the ray of bounce UCR_SURVIVOR_BOUNCE and puts the ones
// still alive there in a list; the second has one thread for each entry of the list and finishes
// that path. Few paths get far, and in one dispatch the threads of the ones that ended wait for them.
//
// A path in the list has not written its pixel: what it has gathered by then goes with it, and the
// second dispatch writes the sample. A path that carries more than the list holds (inside a medium,
// in a cut-out, with wavelengths of its own, or whose denoising guides follow a mirror) is not
// listed and ends in the first. The image is the same to the bit.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/util/bench.h"

// Earlier, most paths are alive still and the sample takes longer than in one dispatch; and
// listing them again further on gains little (docs/BENCHMARKS.md).
#define UCR_SURVIVOR_BOUNCE 3u
// Entries in the list at most, 128 bytes each. An image with more pixels is traced in bands of at
// most this many, one after the other with the one list. A path is listed once at most, so it is
// never full: code for going on without a place in it made the first dispatch 2 to 7% slower.
#define UCR_SURVIVOR_CAPACITY (1u << 20u)

#define UCR_SURVIVOR_TWO_SIDED 0x1u
#define UCR_SURVIVOR_KIND_SHIFT 1u  // UCR_RESPONSE_*, two bits
#define UCR_SURVIVOR_LAMPS_SAMPLED 0x8u
#define UCR_SURVIVOR_PASS_SHIFT 4u  // cut-outs passed so far

// What ucr_path_trace carries from one bounce to the next, for a path that may be listed.
struct UcrSurvivor
{
    uint32_t pixel;
    uint32_t scatterMask;
    uint32_t flags;
    float alpha;
    float radiance[3];
    float scatterPdf;
    float throughput[3];
    float minRoughness;
    float origin[3];
    float coneWidth;
    float direction[3];
    float coneSpread;
    float scatterPoint[3];
    float pad0;
    float scatterNormal[3];
    float pad1;
    float responseDiffuse[3];
    float pad2;
};

// The numbers that go with the list. Between the two dispatches of a band a kernel of one thread
// (ucr_survivor_grid_kernel) makes the second one's grid of what the first listed.
#define UCR_SURVIVOR_LISTED 0u  // entries in the list, counted up by the threads
#define UCR_SURVIVOR_START 1u   // where the band starts: a row, or a tile where tiles are compacted
#define UCR_SURVIVOR_GRID 2u    // the second dispatch's MTLDispatchThreadsIndirectArguments, six numbers
#define UCR_SURVIVOR_STEP 8u    // from one band's start to the next's
#define UCR_SURVIVOR_TOTAL 9u   // entries of all the sample's bands
#define UCR_SURVIVOR_NUMBERS 10u

struct UcrSurvivorView
{
    ucr_global UcrSurvivor* list;
    ucr_global uint32_t* numbers;  // UCR_SURVIVOR_*
    uint32_t pixel;                // the thread's
    uint32_t entry;                // the one it goes on with, in the second dispatch
};

// A place in the list for one more.
#if defined(UCR_TARGET_METAL)
ucr_device_fn uint32_t ucr_survivor_slot(UcrSurvivorView view)
{
    return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(view.numbers + UCR_SURVIVOR_LISTED), 1u,
                                     memory_order_relaxed);
}
#else
ucr_device_fn uint32_t ucr_survivor_slot(UcrSurvivorView)
{
    return 0u;
}
#endif

#define UCR_SURVIVOR_PUT(to, v) \
    do \
    { \
        (to)[0] = (v).x; \
        (to)[1] = (v).y; \
        (to)[2] = (v).z; \
    } while (false)
#define UCR_SURVIVOR_GET(from) ucr_make_float3((from)[0], (from)[1], (from)[2])
