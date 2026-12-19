// The neural radiance cache of interactive frames (kernel/integrator/cache.h): sizes, and what the
// kernels of a frame share.
#pragma once

#include "kernel/scene/scene_types.h"

// Features of the surroundings: a hashed grid of three cell sizes, trained with the network.
#define UCR_CACHE_LEVELS 3u
#define UCR_CACHE_FEATURES 8u
#define UCR_CACHE_CELLS 65536u
#define UCR_CACHE_GRID (UCR_CACHE_CELLS * UCR_CACHE_FEATURES)
// Two hidden layers of UCR_CACHE_WIDTH behind as many inputs, three outputs; each with biases.
#define UCR_CACHE_WIDTH 32u
#define UCR_CACHE_LAYER (UCR_CACHE_WIDTH * (UCR_CACHE_WIDTH + 1u))
#define UCR_CACHE_NETWORK (2u * UCR_CACHE_LAYER + 3u * (UCR_CACHE_WIDTH + 1u))
#define UCR_CACHE_PARAMETERS (UCR_CACHE_GRID + UCR_CACHE_NETWORK)
// One pixel of each block of this many squared traces its whole path, for the network to learn from.
#define UCR_CACHE_BLOCK 4u

struct UcrCacheSample
{
    float position[3];
    float valid;
    float normal[3];
    float roughness;
    float view[3];
    float pad;
    float light[3];  // what left the point, over the surface's albedo
    float pad1;
};

struct UcrCacheFrame
{
    UCR_MUTABLE_PTR(float) parameters;  // the grid, then the layers
    UCR_MUTABLE_PTR(float) gradients;
    UCR_MUTABLE_PTR(float) moments;  // Adam's two for each parameter
    UCR_MUTABLE_PTR(UcrCacheSample) samples;
    float eye[3];
    uint32_t step;
    uint32_t sampleCount;
    uint32_t use;  // whether paths end at the cache yet
    float gridRate;
    float networkRate;
};
