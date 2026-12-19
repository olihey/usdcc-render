// Reservoirs of light samples, kept from one interactive frame to the next (ReSTIR DI,
// kernel/integrator/reuse.h): a record for each traced pixel.
#pragma once

#include "kernel/scene/scene_types.h"

// Of UcrReservoir::light: an infinite light's index rather than an emitter's, and no sample at all.
#define UCR_REUSE_INFINITE 0x80000000u
#define UCR_REUSE_NO_LIGHT 0xffffffffu

// A light sample is a light and two random numbers, as next event estimation makes one of them
// (ucr_sample_light): that space is the same wherever the sample is used.
struct UcrReservoir
{
    // The point it was chosen at, as far as ucr_reuse_target looks at it.
    float position[3];
    uint32_t normal;  // octahedral, 16 bits each
    uint32_t view;    // towards the viewer, as the normal
    float diffuse;    // luminances of the albedos
    float specular;
    float roughness;
    uint32_t linkMask;

    uint32_t light;
    float u0;
    float u1;
    float weight;  // the sample's unbiased reciprocal probability; 0 without one
    float target;  // ucr_reuse_target of the sample at this point
    float count;   // how many frames' candidates are behind it; 0: nothing here to reuse
    float pad;
};

// What the kernels of a frame read and write; behind a pointer as UcrAovFrame is.
struct UcrReuseFrame
{
    UCR_MUTABLE_PTR(UcrReservoir) now;
    UCR_PTR(UcrReservoir) before;
    uint32_t history;     // whether before has the frame before this one
    uint32_t candidates;  // new light samples for each pixel
    uint32_t neighbours;  // reservoirs reused besides the one of the same surface point
    float radius;         // how far they may be, in traced pixels
    float countLimit;     // the most a reservoir's count may be, so that old samples fade
    uint32_t pad;
};
