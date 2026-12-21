// What a launch of the OptiX kernels reads: the frame, the scene's tables as device pointers and
// the film (device/optix/kernels.cu). The host fills one of these for every launch.
#pragma once

#include "kernel/film/film.h"
#include "kernel/scene/texture_sample.h"

struct UcrOptixLaunch
{
    UcrFrameParams frame;
    UcrSceneView scene;
    UcrFilm film;
    UcrAovFrame aovs;
    UcrBufferTextures textures;
    uint64_t traversable;  // OptixTraversableHandle of the instances
    uint32_t gathering;    // the frame has AOVs
    uint32_t pad0;
};
