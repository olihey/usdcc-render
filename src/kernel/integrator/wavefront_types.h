// What the wavefront driver's stages (kernel/integrator/wavefront.h) keep in device memory between
// them, shared with the host, which allocates it. Plain scalars and arrays only, so the layout is the
// same on both sides.
#pragma once

#include "kernel/compat/compat.h"

// UcrWavefrontPath::flags
#define UCR_WF_PRIMARY 0x1u      // nothing has scattered the path yet (cut-outs pass it on unchanged)
#define UCR_WF_IN_VOLUME 0x2u    // inside a volumetric surface's homogeneous medium
#define UCR_WF_TWO_SIDED 0x4u    // where it last scattered, lights on both sides could be picked
#define UCR_WF_WAVELENGTHS 0x8u  // has its own RGB wavelengths (dispersion, thin film)
#define UCR_WF_FIRST 0x10u       // the pixel's first sample: through its centre, writes depth and ids

// A path between two stages: what ucr_path_trace keeps in registers from one bounce to the next.
// 116 bytes, read and written by every bounce. The pixel is the path's index; its random numbers
// are made again from pixel, sample and bounce, so none of the sampler's state is kept.
struct UcrWavefrontPath
{
    float origin[3];  // of the next ray
    float direction[3];
    float throughput[3];
    float radiance[3];
    float scatterPoint[3];  // where the path last scattered, and the normal lights were picked by there
    float scatterNormal[3];
    float segmentStart;  // how far along the ray this segment starts (cut-outs pass the ray on)
    float scatterPdf;    // of the BSDF sample, for MIS against lights the ray reaches; 0 for none
    float minRoughness;  // the glossy filter's
    float coneWidth;     // ray cone for mipmapping after the first bounce
    float coneSpread;
    float alpha;  // 1 once the camera ray hit something
    uint32_t sample;
    uint32_t bounce;
    uint32_t passThrough;  // cut-outs passed through
    uint32_t flags;        // UCR_WF_*
    uint32_t scatterMask;  // light linking categories of what scattered it last
};

// What few paths have: their own wavelengths, and the medium they are in. Read and written only
// with UCR_WF_WAVELENGTHS or UCR_WF_IN_VOLUME, so the others do not move these 40 bytes.
struct UcrWavefrontMedium
{
    float wavelengths[3];       // with UCR_WF_WAVELENGTHS
    float volumeExtinction[3];  // with UCR_WF_IN_VOLUME
    float volumeAlbedo[3];
    float volumeAnisotropy;
};
#define UCR_WF_MEDIUM (UCR_WF_WAVELENGTHS | UCR_WF_IN_VOLUME)

// The intersect stage's answer for a path: UcrHit, and the sort key of what it hit.
#define UCR_WF_MISS 0xffffffffu
struct UcrWavefrontHit
{
    float t;
    float u;
    float v;
    uint32_t instance;  // UCR_WF_MISS where the ray hit nothing
    uint32_t primitive;
    uint32_t key;  // the material, or the control's bucket count - 1 for a miss
};

// A shadow ray the shade stage asks for, and what it carries if the light is not blocked. One a
// path a bounce, so it is kept at the path's index.
struct UcrWavefrontShadow
{
    float origin[3];
    float direction[3];
    float contribution[3];
    float tMax;
    float clampLimit;  // ucr_clamp_indirect_scale's limit for what gets through
    uint32_t mask;     // instances that may shadow the light
};

// Counters of the queues, and the arguments of the dispatches that go over them. The prepare
// kernel turns counts into arguments between stages, so the host never waits for them.
struct UcrWavefrontControl
{
    uint32_t pathGroups[3];    // MTLDispatchThreadgroupsIndirectArguments over this bounce's paths
    uint32_t shadowGroups[3];  // and over its shadow rays
    uint32_t filmGroups[3];    // over the film's 8x8 tiles once no path is left, else none
    uint32_t queued[2];        // paths each path queue holds (atomically appended)
    uint32_t current;          // the queue of this bounce's paths, 0 or 1
    uint32_t paths;            // how many it has
    uint32_t shadowQueued;     // shadow rays queued by the shade stage (atomically appended)
    uint32_t shadows;          // how many the shadow stage goes over
    uint32_t buckets;          // sort keys: materials, and one for rays that hit nothing
    uint32_t sorted;           // whether the shade stage takes paths sorted by material
};

#define UCR_WF_GROUP 64u  // threads a group of the stages over queues

// Where a frame's wavefront memory is: the host fills it in with the buffers' GPU addresses.
struct UcrWavefrontFrame
{
    UCR_MUTABLE_PTR(UcrWavefrontPath) paths;      // one a pixel of the film
    UCR_MUTABLE_PTR(UcrWavefrontMedium) media;    // by path
    UCR_MUTABLE_PTR(UcrWavefrontHit) hits;        // by path
    UCR_MUTABLE_PTR(UcrWavefrontShadow) shadows;  // by path
    // Four queues of path indices, a pixel count each: the two path queues, the sorted one and
    // that of the shadow rays.
    UCR_MUTABLE_PTR(uint32_t) queues;
    UCR_MUTABLE_PTR(uint32_t) keys;     // the sort key of each queue position
    UCR_MUTABLE_PTR(uint32_t) buckets;  // the count of each sort key, then where its paths go
    UCR_MUTABLE_PTR(UcrWavefrontControl) control;
    uint32_t capacity;  // paths, the film's pixels
    uint32_t pad;
};
