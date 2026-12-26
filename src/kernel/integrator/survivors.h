// A sample in several dispatches (UCR_BENCH_SURVIVORS of kernel/util/bench.h, docs/BENCHMARKS.md):
// the first takes every path up to its third bounce ray and puts the ones still alive there in a
// list, the next has one thread for each entry of the list and goes on with it. That one finishes
// its paths, or after a few bounces lists the ones it has left for a dispatch after it. Few paths
// get far, and in one dispatch the threads of the ones that ended wait for them.
//
// A path in the list has not written its pixel: what it has gathered by then goes with it, and the
// dispatch it ends in writes the sample. A path inside a medium, in a cut-out or with wavelengths
// of its own is not listed and goes on where it is.
#pragma once

#include "kernel/compat/compat.h"

#define UCR_SURVIVOR_TWO_SIDED 0x1u
#define UCR_SURVIVOR_KIND_SHIFT 1u  // UCR_RESPONSE_*, two bits
#define UCR_SURVIVOR_PASS_SHIFT 3u  // cut-outs passed so far

// What ucr_path_trace carries from one bounce to the next, for a path that is not in a medium.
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

// There are two lists of an entry a pixel: a dispatch reads one and fills the other. A dispatch
// lists a path once at most, so neither is ever full. (With one list that could be, a path must be
// able to go on where it is, and the code for that made the first dispatch 2 to 7% slower.)
//
// The numbers that go with them. Between two dispatches a kernel of one thread
// (ucr_survivor_grid_kernel) makes the next one's grid of what was listed.
#define UCR_SURVIVOR_LISTED 0u  // entries in the list being filled, counted up by the threads
#define UCR_SURVIVOR_TOTAL 1u   // entries in all the sample's lists, to be logged
#define UCR_SURVIVOR_GRID 2u    // the next dispatch's MTLDispatchThreadsIndirectArguments, six numbers
#define UCR_SURVIVOR_NUMBERS 8u

struct UcrSurvivorView
{
    ucr_global UcrSurvivor* from;  // the entry of the thread, in a dispatch that goes on with a list
    ucr_global UcrSurvivor* to;    // the list a dispatch fills
    ucr_global uint32_t* numbers;  // UCR_SURVIVOR_*
    uint32_t pixel;                // the thread's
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
