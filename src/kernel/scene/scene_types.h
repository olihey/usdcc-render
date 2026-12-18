// Scene data as the kernels read it, shared by the host and every backend. Plain scalars and
// arrays only, so the layout is the same in MSL and C++ (kernel/compat/compat.h).
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"

// Mesh flags.
#define UCR_MESH_NORMALS_PER_CORNER 0x1u  // three normals per triangle instead of one per vertex
#define UCR_MESH_HAS_NORMALS 0x2u          // else the geometric normal is used

// How a primvar's values map onto a mesh's triangles.
#define UCR_PRIMVAR_CONSTANT 0u  // one value
#define UCR_PRIMVAR_UNIFORM 1u   // one value per triangle
#define UCR_PRIMVAR_VERTEX 2u    // one value per vertex
#define UCR_PRIMVAR_CORNER 3u    // one value per triangle corner (face-varying)

// The primvar name id of "st", the first texture coordinate set; its derivatives give the
// surface's tangent.
#define UCR_PRIMVAR_ST 0u

struct UcrPrimvarGpu
{
    UCR_PTR(float) data;  // width floats per value
    uint32_t name;        // a process-wide name id (ucr::primvarNameId)
    uint32_t width;       // 1 to 4
    uint32_t interpolation;
    uint32_t pad0;
};

// A texture of the scene: a texture2d<float> handle (MTLResourceID on Metal) and whether it
// holds texels at all.
#define UCR_TEXTURE_LOADED 0x1u
#define UCR_TEXTURE_UDIM 0x2u  // a UDIM set: its tiles are entries udimFirst + index

struct UcrTextureGpu
{
    uint64_t handle;
    uint32_t flags;
    uint32_t udimFirst;
    uint32_t udimCount;  // tile indices 0 .. udimCount - 1 (tile number - 1001)
    uint32_t pad0;
};

// A triangle mesh in object space. The pointers are GPU addresses on Metal and host addresses
// on the CPU; the acceleration structure has its own copy of the positions.
struct UcrMeshGpu
{
    UCR_PTR(float) positions;  // xyz per vertex
    UCR_PTR(float) normals;    // xyz per vertex, or per triangle corner
    UCR_PTR(uint32_t) triangles;  // three vertex indices per triangle
    UCR_PTR(int32_t) faceIds;  // authored face of each triangle, for the elementId AOV
    UCR_PTR(UcrPrimvarGpu) primvars;
    uint32_t triangleCount;
    uint32_t flags;
    uint32_t primvarCount;
    uint32_t pad0;
};

// One placed copy of a mesh. Its index is the instance's index in the acceleration structure.
struct UcrInstanceGpu
{
    // Object to world, rows of a 3x4 matrix for column vectors: p' = M * (p, 1).
    float objectToWorld[12];
    // Transforms object-space normals to world space (inverse transpose of the 3x3 part).
    float normalToWorld[9];
    uint32_t mesh;
    uint32_t material;
    int32_t primId;
    int32_t instanceId;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

// A distant light as a direction towards the light and the irradiance it gives a surface
// facing it. M1 treats it as a delta light; angle is kept for later.
struct UcrDistantLightGpu
{
    float direction[3];
    float cosHalfAngle;
    float irradiance[3];
    float pad0;
};

// What the colour AOV shows instead of the rendered image, for checking the scene.
#define UCR_DEBUG_VIEW_NONE 0u
#define UCR_DEBUG_VIEW_SHADING_NORMAL 1u
#define UCR_DEBUG_VIEW_GEOMETRIC_NORMAL 2u
#define UCR_DEBUG_VIEW_BASE_COLOR 3u
#define UCR_DEBUG_VIEW_SAMPLE_COUNT 4u  // samples taken, as a fraction of maxSamples

// Camera rays that miss show the dome.
#define UCR_FRAME_DOME_VISIBLE_TO_CAMERA 0x1u

struct UcrFrameParams
{
    // Hydra's matrices for row vectors (p' = p * M), row-major.
    float clipToWorld[16];
    float worldToClip[16];

    // Pixel (x, y) of the film maps to NDC as ndc = (pixel + jitter) * ndcScale + ndcOffset.
    float ndcScale[2];
    float ndcOffset[2];

    float domeRadiance[3];
    uint32_t distantLightCount;

    uint32_t width;
    uint32_t height;
    uint32_t sampleIndex;      // index of the first sample of this dispatch
    uint32_t samplesPerPixel;  // samples taken in this dispatch

    uint32_t maxBounces;
    uint32_t instanceCount;
    uint32_t debugView;  // UCR_DEBUG_VIEW_*
    uint32_t flags;      // UCR_FRAME_*

    uint32_t textureCount;
    float noiseThreshold;  // adaptive sampling: 0 is off (kernel/film/adaptive.h)
    uint32_t minSamples;   // and the samples every pixel takes before it may stop
    uint32_t maxSamples;
};
