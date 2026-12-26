// Hooks for benchmarks (tools/bench, docs/BENCHMARKS.md): work that can be left out of the path
// tracer to see what it costs, and counts of what a path does. Renders that ask for neither run
// the code they ran before: an ablation is a compile-time constant of its own pipeline variant,
// and the counters exist on the CPU backend alone.
#pragma once

#include "kernel/compat/compat.h"

// What a benchmark may leave out (FrameRequest::ablate, UCR_BENCH_ABLATE). The image is wrong
// with any of them: only the time means something.
#define UCR_ABLATE_PRIMARY_ONLY 0x1u      // the camera ray's traversal and the film, nothing else
#define UCR_ABLATE_NO_MATERIAL_CODE 0x2u  // materials are their constants: no programs, no textures
#define UCR_ABLATE_NO_TEXTURES 0x4u       // programs run, texture lookups give mid grey
#define UCR_ABLATE_NO_NEE 0x8u            // no light sampling, so no shadow rays either
#define UCR_ABLATE_NO_SHADOW_RAYS 0x10u   // lights are sampled, every shadow ray counts as clear
#define UCR_ABLATE_LAMBERT 0x20u          // a Lambert surface of the base colour in OpenPBR's place
// A hash of the pixel, sample and domain in the Owen-scrambled Sobol sequence's place. The image is
// the scene's with more noise, and the paths go where they went on average: the time that goes
// is the sequence's.
#define UCR_ABLATE_HASH_SAMPLER 0x40u
// What a benchmark may have done twice instead, where leaving it out would send the paths
// elsewhere: the four calls of OpenPBR at a surface. The second call's result is the first's, so
// the image stays the scene's and the time added is that call's. Its arguments go through
// ucr_bench_one, which the compiler cannot know is 1: else it would share the work of the two.
#define UCR_TWICE_PREPARE 0x100u  // openpbr_prepare, with the inputs resolved again for it
#define UCR_TWICE_EVAL 0x200u     // openpbr_eval towards the light sample
#define UCR_TWICE_PDF 0x400u      // openpbr_pdf towards the light sample
#define UCR_TWICE_SAMPLE 0x800u   // openpbr_sample
// And the two things every hit has before its material: the nearest-hit ray that found it (camera
// rays and bounce rays, not shadow rays) and ucr_surface_at, which reads the triangle and makes the
// shading frame. Together they tell traversal from what is done with a hit.
#define UCR_TWICE_TRACE 0x2000u
#define UCR_TWICE_SURFACE 0x4000u
// With it the second calls are compiled in and never run: what their code alone costs a kernel,
// which on a GPU is not nothing. The rest of what a second call adds is its work.
#define UCR_TWICE_IDLE 0x1000u
// Not an ablation, and the image is the scene's: the paths still alive after their second bounce
// are put in a list, and a second dispatch finishes them (kernel/integrator/survivors.h). Plain
// colour renders of one sample a dispatch; others stay as they are.
#define UCR_BENCH_SURVIVORS 0x10000u
// The device's own, not a benchmark's to ask for: what one of those dispatches is. One that goes
// on with the paths of the list; one that lists the paths it has left in turn, for the next; the
// bounce it starts with, and the one it stops before to list them (4 bits each); and one that
// reads the first of the two lists and fills the second.
#define UCR_SURVIVORS_REST 0x20000u
#define UCR_SURVIVORS_HAND_ON 0x40000u
#define UCR_SURVIVORS_ODD 0x80000u
#define UCR_SURVIVORS_START_SHIFT 20u
#define UCR_SURVIVORS_STOP_SHIFT 24u
#define UCR_ABLATE_ALL 0x17f7fu

#if defined(UCR_TARGET_METAL)
// Beyond the feature bits (UCR_FEATURE_COUNT of material_types.h), which are constants 0 and up.
constant uint ucr_ablate_fc [[function_constant(32)]];
constant uint ucr_ablate = is_function_constant_defined(ucr_ablate_fc) ? ucr_ablate_fc : 0u;
#else
#define ucr_ablate 0u
#endif
#define ucr_ablated(what) ((ucr_ablate & (what)) != 0u)
#define ucr_survivors_start ((ucr_ablate >> UCR_SURVIVORS_START_SHIFT) & 15u)
#define ucr_survivors_stop ((ucr_ablate >> UCR_SURVIVORS_STOP_SHIFT) & 15u)
// 1 and true in every render, from frame parameters the compiler cannot see: two of them, so that
// one says nothing about the other.
#define ucr_bench_one(params) ((params).height != 0u ? 1.0f : 0.0f)
#define ucr_bench_always(params) ((params).width != 0u)
// 0 as an index's offset, likewise: what is read at index + 0 has to be read again.
#define ucr_bench_zero(params) ((params).height != 0u ? 0u : 1u)
// Whether a second call runs: always, or with UCR_TWICE_IDLE never, which again the compiler cannot know.
#define ucr_bench_runs(params) (!ucr_ablated(UCR_TWICE_IDLE) || (params).samplesPerPixel == 0u)

// How a path ended.
#define UCR_STAT_END_MISS 0u      // left the scene
#define UCR_STAT_END_DEPTH 1u     // reached maxBounces
#define UCR_STAT_END_ROULETTE 2u  // Russian roulette
#define UCR_STAT_END_ABSORBED 3u  // no direction to go on in, or no throughput left
#define UCR_STAT_END_OTHER 4u     // a debug view, the radiance cache, too many cut-outs
#define UCR_STAT_ENDS 5u
// Depths counted apart; deeper ones count as the last.
#define UCR_STAT_DEPTHS 16u

#if defined(UCR_TARGET_CPU)
// What the paths of a render did, summed over pixels and samples. "By depth" is by the number of
// scattering events before: index 0 is the camera ray and what it hits.
struct UcrPathStats
{
    uint64_t paths;
    uint64_t rays[UCR_STAT_DEPTHS];         // nearest-hit rays that continue a path
    uint64_t passThroughRays;               // of those, the ones that go on through a cut-out or hair
    uint64_t shadowRays;                    // any-hit rays to a light sample
    uint64_t shadowNearestRays;             // nearest-hit rays through cut-outs towards a light
    uint64_t surfaceHits[UCR_STAT_DEPTHS];  // surfaces shaded (their material read)
    uint64_t materialPrograms;              // of those, the ones whose material has a program
    uint64_t materialInstructions;          // and the instructions those programs have
    uint64_t opacityPrograms;               // programs run for a shadow ray's cut-out
    uint64_t textureLookups;
    uint64_t lightSamples;                  // next event estimation: lights sampled
    uint64_t bsdfSamples;                   // OpenPBR surfaces that sampled a direction
    uint64_t hairSamples;
    uint64_t volumeScatters;                // scattering in a Volume prim
    uint64_t subsurfaceScatters;            // scattering inside a surface's own medium
    uint64_t ends[UCR_STAT_ENDS];
    uint64_t lengths[UCR_STAT_DEPTHS + 1u]; // paths by the scattering events they had
};
#define UCR_STAT_COUNTERS (sizeof(UcrPathStats) / sizeof(uint64_t))
// The CPU backend's Tracer and Textures each carry a pointer to the counts, null unless a benchmark
// asked for them; the kernels reach them through whichever of the two they were given.
#define ucr_stats_of(carrier) ((carrier).stats)
#define UCR_STAT(stats, field) \
    do \
    { \
        if (stats) \
            ++(stats)->field; \
    } while (false)
#define UCR_STAT_ADD(stats, field, n) \
    do \
    { \
        if (stats) \
            (stats)->field += (n); \
    } while (false)
#define UCR_STAT_AT(stats, field, depth) \
    do \
    { \
        if (stats) \
            ++(stats)->field[(depth) < UCR_STAT_DEPTHS ? (depth) : UCR_STAT_DEPTHS - 1u]; \
    } while (false)
// A path that ends after `events` scattering events.
#define UCR_STAT_END(stats, how, events) \
    do \
    { \
        if (stats) \
        { \
            ++(stats)->ends[how]; \
            ++(stats)->lengths[(events) < UCR_STAT_DEPTHS ? (events) : UCR_STAT_DEPTHS]; \
        } \
    } while (false)
#else
#define UCR_STAT(stats, field)
#define UCR_STAT_ADD(stats, field, n)
#define UCR_STAT_AT(stats, field, depth)
#define UCR_STAT_END(stats, how, events)
#endif
