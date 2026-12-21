// What a launch of the OptiX kernels reads: the frame, the scene's tables as device pointers and
// the film (device/optix/kernels.cu). The host fills one of these for every frame; every program
// of the frame reads the same one. Types alone: the host code that fills it in does not compile
// the kernels.
#pragma once

#include "kernel/film/aov_types.h"
#include "kernel/film/film_types.h"
#include "kernel/integrator/scene_view.h"
#include "kernel/scene/scene_types.h"
#include "kernel/scene/texture_sample.h"

struct UcrOptixLaunch
{
    UcrFrameParams frame;
    UcrSceneView scene;
    UcrFilm film;
    UcrAovFrame aovs;
    UcrBufferTextures textures;
    uint64_t traversable;  // OptixTraversableHandle of the instances; 0 when there are none
    // Of the points and curves that are solid, and a sphere around them (optix_accel.h); 0 when
    // there are none.
    uint64_t solids;
    float solidBounds[4];
    float solidReach;  // the longest way through one of them: a ray inside one leaves it before
    uint8_t* below;        // adaptive sampling: whether each pixel's own error is below the threshold
    uint32_t* active;      // and the pixels still taking samples, counted by the second pass
    uint32_t gathering;    // the frame has AOVs
    // OptiX has 8 bits of instance mask, the link masks 32. Where the scene's instances use at
    // most 8 of them, linkVisibility has the OptiX bits of each: a ray's are those of its mask's
    // bits. Where they use more, linkAnyHit is 1 and rays with a mask other than UCR_LINK_ALL ask
    // an any-hit program, which compares the instance's whole linkMask.
    uint32_t linkAnyHit;
    uint8_t linkVisibility[32];
};
