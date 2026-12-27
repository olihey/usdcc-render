// What a launch of the OptiX kernels reads: the frame, the scene's tables as device pointers and
// the film (device/optix/kernels.cu). The host fills one of these for every frame; every program
// of the frame reads the same one. Types alone: the host code that fills it in does not compile
// the kernels.
#pragma once

#include "device/optix/texture_objects.h"
#include "kernel/film/aov_types.h"
#include "kernel/film/film_types.h"
#include "kernel/integrator/interactive_types.h"
#include "kernel/integrator/scene_view.h"
#include "kernel/scene/scene_types.h"

// An interactive frame's own buffers (device/optix/optix_interactive.h): what it traces for the
// denoiser at the size it is traced at, and what the denoiser made of it at its own.
struct UcrOptixInteractive
{
    // The denoiser's layers, rows top-down, layerWidth x layerHeight: the frame at the top left,
    // its last row and column repeated to the size the denoiser takes (optix_interactive.h).
    uint32_t layerWidth;
    uint32_t layerHeight;
    ucr_float4* color;
    ucr_float4* albedo;
    float* normal;          // three floats a pixel, camera space
    float* flow;            // two: from where the point was in the frame before, in traced pixels
    float* trust;           // one: how far the flow is to be believed
    float* depth;           // and what the film shows of the frame besides colour
    int32_t* primId;
    int32_t* instanceId;
    int32_t* elementId;
    UcrInteractiveCapture* capture;  // for tests (FrameRequest::interactiveCapture)
    const UcrInstanceGpu* previousInstances;
    float worldToView[9];   // the camera's rotation, rows for row vectors
    const ucr_float4* denoised;  // the frame denoised, at the top left of rows of denoisedPitch
    uint32_t denoisedPitch;
    uint32_t denoisedWidth;
    uint32_t denoisedHeight;
    ucr_float4* shown;      // the last image presented, at the film's size, which the film fades in over
    UcrCacheFrame cache;    // the radiance cache, when the frame uses it
};

struct UcrOptixLaunch
{
    UcrFrameParams frame;
    UcrSceneView scene;
    UcrFilm film;
    UcrAovFrame aovs;
    UcrOptixTextures textures;
    uint64_t traversable;  // OptixTraversableHandle of the instances; 0 when there are none
    uint64_t solids;  // of the points and curves that are solid (optix_accel.h); 0 when there are none
    uint8_t* below;        // adaptive sampling: whether each pixel's own error is below the threshold
    uint32_t* active;      // and the pixels still taking samples, counted by the second pass
    uint32_t gathering;    // the frame has AOVs
    // OptiX has 8 bits of instance mask, the link masks 32. Where the scene's instances use at
    // most 8 of them, linkVisibility has the OptiX bits of each: a ray's are those of its mask's
    // bits. Where they use more, linkAnyHit is 1 and rays with a mask other than UCR_LINK_ALL ask
    // an any-hit program, which compares the instance's whole linkMask.
    uint32_t linkAnyHit;
    uint8_t linkVisibility[32];
    // The features (UCR_FEATURE_*) the pipeline launched is for: every one, or those of a scene and a
    // frame alone. The film's kernels for every scene read them here (UCR_OPTIX_BOUND_FEATURES in
    // kernels.cu), and a pipeline of theirs can have the value bound, a constant its module is
    // compiled for; kernels compiled for a scene (kernel_compiler.h) have it from the compiler
    // and read nothing.
    uint64_t features;
    // A launch is a thread for each pixel, or for each of several samples of each: the samples are then the
    // launch's third dimension, and are left in together, an image each, until they are added to the film in
    // their order (ucr_film_resolve of kernel/film/film.h). Null for one sample, which goes to the film.
    ucr_float4* together;
    uint32_t samples;
    UcrOptixInteractive interactive;
};
