// What the kernels read of the scene: its tables, where each backend has them. Apart from the
// path tracer (path_trace.h), so that a backend's host code can fill one in without compiling the
// kernels themselves.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/integrator/cache.h"
#include "kernel/integrator/guiding.h"
#include "kernel/integrator/reuse.h"
#include "kernel/integrator/survivors.h"
#include "kernel/material/material_types.h"
#include "kernel/scene/scene_types.h"

struct UcrSceneView
{
    ucr_global const UcrMeshGpu* meshes;
    ucr_global const UcrInstanceGpu* instances;
    ucr_global const UcrMaterialGpu* materials;
    ucr_global const UcrLightGpu* lights;
    ucr_global const float* lightData;  // dome importance maps and IES profiles
    ucr_global const UcrLightTreeNodeGpu* lightTree;
    ucr_global const UcrEmitterGpu* emitters;
    ucr_global const UcrInstr* materialCode;
    ucr_global const float* materialConstants;
    UcrGuideView guide;  // path guiding, with the UCR_FEATURE_GUIDING variant
    UcrCacheView cache;  // with the UCR_FEATURE_CACHE variant; elsewhere where parameters is not null
    // Light samples of the frame before, with the UCR_FEATURE_REUSE variant; elsewhere where now is
    // not null.
    UcrReuseView reuse;
    // With the UCR_FEATURE_MOTION variant: the places of moving instances (SceneDesc::motion), and
    // when in the shutter the path is, 0 to 1.
    ucr_global const float* motion;
    float time;
    ucr_global const UcrVolumeGpu* volumes;  // UcrFrameParams::volumeCount of them
    ucr_global const uint32_t* blueNoise;    // 256x256 SobolBn keys + ranks (nullptr for interactive)
    UcrSurvivorView survivors;               // where a sample has two dispatches alone
};
