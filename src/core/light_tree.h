// Builds the light tree the kernels sample lights by (kernel/light/light_tree.h,
// docs/ARCHITECTURE.md §7.2): local lights and emissive triangles, one per leaf.
#pragma once

#include "kernel/scene/scene_types.h"

#include <cstdint>
#include <vector>

namespace ucr {

// What the tree knows of one emitter.
struct LightBounds
{
    float bboxMin[3];
    float bboxMax[3];
    float axis[3];   // the normal it emits round
    float thetaO;    // spread of normals round axis: pi for lights that emit all round
    float thetaE;    // how far past its normal it emits: pi/2 for a surface
    float energy;    // its power
};

struct LightTree
{
    std::vector<UcrLightTreeNodeGpu> nodes;  // the root first
    std::vector<uint32_t> trails;            // per emitter, the way down to its leaf
};

// The emitters' leaves hold their index into bounds. The first localLights of them are lights,
// the rest emissive triangles.
LightTree buildLightTree(const std::vector<LightBounds>& bounds, uint32_t localLights);

}  // namespace ucr
