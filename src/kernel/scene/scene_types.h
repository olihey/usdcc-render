// Scene data as the kernels read it, shared by the host and every backend. Plain scalars and
// arrays only, so the layout is the same in MSL and C++ (kernel/compat/compat.h).
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"

// Mesh flags.
#define UCR_MESH_NORMALS_PER_CORNER 0x1u  // three normals per triangle instead of one per vertex
#define UCR_MESH_HAS_NORMALS 0x2u          // else the geometric normal is used
#define UCR_MESH_CURVES 0x4u               // round curves: segments and controls, no positions
#define UCR_MESH_SPHERES 0x8u              // of which each segment is a sphere
#define UCR_MESH_STRAIGHT 0x10u            // of which each segment has two control points, not four
#define UCR_MESH_RIBBONS 0x20u             // triangles that are curves with normals, as MeshArrays::ribbons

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
    // Curves: straight or cubic Bezier segments, the first control point of each, and the control
    // points as xyz and radius. triangles has the vertices of a segment's ends, the second one twice.
    UCR_PTR(uint32_t) segments;
    UCR_PTR(float) controls;
    uint32_t triangleCount;
    uint32_t flags;
    uint32_t primvarCount;
    // A mesh that changes shape has its positions, normals and controls this many times over, at
    // even times of the shutter, and as many of them a time.
    uint32_t keys;
    uint32_t keyPositions;
    uint32_t keyNormals;
    uint32_t keyControls;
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
    // The light tree emitter of its first triangle when its material's emission is sampled
    // (triangle t is emitter emitterOffset + t); UCR_NO_EMITTER otherwise.
    uint32_t emitterOffset;
    // Bit 0, and a bit for each light or shadow linking category it is in (UCR_LINK_*); its instance
    // mask in the acceleration structure is made of it.
    uint32_t linkMask;
    // Its transforms over the shutter (UcrSceneView::motion); 1 when it stays where it is.
    uint32_t motionKeys;
    uint32_t motionOffset;
    uint32_t flags;  // UCR_INSTANCE_*
};

// What it covers of the camera's view is a hole in the image: no colour, alpha 0 (a render pass's
// matte). All else meets it as it is. Volumes have it too (UcrVolumeGpu::flags).
#define UCR_INSTANCE_MATTE 0x1u
// Nested dielectrics (docs/ARCHITECTURE.md §7.2): its prim says a priority, which is the 16 bits from
// UCR_INSTANCE_PRIORITY_SHIFT on, more for what wins. Where things that let light in overlap, only the one
// of the highest priority is there. One that says none has priority 0.
#define UCR_INSTANCE_RANKED 0x2u
#define UCR_INSTANCE_PRIORITY_SHIFT 16u
#define UCR_INSTANCE_PRIORITY_ZERO 0x8000  // what a priority of 0 is stored as

// Light linking: an instance's linkMask has UCR_LINK_EVERYONE and the bits of its categories;
// a light reaches it, or it shadows a light, when their masks share a bit.
#define UCR_LINK_EVERYONE 0x1u
#define UCR_LINK_ALL 0xffffffffu  // a light without a collection

#define UCR_NO_EMITTER 0xffffffffu

// A UsdLux light (kernel/light/light.h). Directions and sizes are in world space.
#define UCR_LIGHT_DISTANT 0u
#define UCR_LIGHT_RECT 1u
#define UCR_LIGHT_DISK 2u
#define UCR_LIGHT_SPHERE 3u  // a point light when its radius is 0
#define UCR_LIGHT_CYLINDER 4u  // a line light when its radius is 0
#define UCR_LIGHT_DOME 5u  // a lat-long environment, or a constant colour without a texture

#define UCR_LIGHT_NO_TEXTURE 0xffffffffu

#define UCR_LIGHT_SHAPED 0x1u  // focus, cone or IES shaping applies
#define UCR_LIGHT_IES 0x2u     // an IES profile in the light data (core/ies.h)
#define UCR_LIGHT_CAMERA_HIDDEN 0x4u  // a dome camera rays do not see
#define UCR_LIGHT_TEXTURED 0x8u       // a rect light whose texture scales its radiance at each point
// Its shadows are not what is in the way makes them (UsdLux's ShadowAPI): shadowColor, shadowDistance and
// shadowFalloff say what they are. Such a light is sampled at a surface and not found by the rays
// that pass it, as one whose shadows are linked: those rays stop at all that is in the way.
#define UCR_LIGHT_SHADOW_CONTROLS 0x10u

struct UcrLightGpu
{
    float position[3];  // centre
    uint32_t type;      // UCR_LIGHT_*
    // The emission axis, the light's -Z (shaping goes by it); for a distant light, the
    // direction towards the light.
    float normal[3];
    uint32_t flags;  // UCR_LIGHT_*
    float axisU[3];  // local X: rect width, disk and cylinder axis; the dome's X
    float halfU;     // half width, disk radius along X, half cylinder length, sphere radius
    float axisV[3];  // local Y
    float halfV;     // half height, disk radius along Y, cylinder radius
    float radiance[3];
    float area;          // of the emitting surface
    float focusTint[3];
    float focus;         // 0 is off
    float coneAngle;        // radians
    float coneSmoothStart;  // where the cone starts to fade; pi or more: there is no cone
    float oneMinusCosHalfAngle;  // distant lights: 0 is a delta direction
    float power;         // a measure of the light's power for picking among lights
    // Domes: the lat-long texture and its importance map in the light data buffer, at
    // dataOffset, each part of it from a multiple of four on (core/dome_map.h):
    //   - each texel's probability in raster order (count);
    //   - for each step of a Hilbert curve over the texels, the CDF before and after it, its texel
    //     (as an exact float) and that texel's probability (4 x count);
    //   - for each of mapParts equal parts of [0, 1), a power of two of them, and for 1 itself, the
    //     step whose interval of the CDF holds where it starts (mapParts + 1, as exact floats).
    // IES lights: the profile at dataOffset, mapHeight rows of theta over [0, pi] inclusive by
    // mapWidth columns of phi over [0, 2 pi).
    // Rect lights with UCR_LIGHT_TEXTURED: the texture alone, sampled as the light is.
    uint32_t texture;  // domes: UCR_LIGHT_NO_TEXTURE is a constant colour
    uint32_t dataOffset;
    uint32_t mapWidth;
    uint32_t mapHeight;
    uint32_t emitter;  // its light tree emitter; UCR_NO_EMITTER for distant lights and domes
    float iesAngleScale;  // UsdLux shaping:ies:angleScale
    uint32_t lightLinkMask;   // the instances it lights (UCR_LINK_ALL, or one category's bit)
    uint32_t shadowLinkMask;  // the instances that shadow it
    uint32_t group;  // its light group, for light path expressions; 0 is none
    // UsdLux's multipliers of what surfaces reflect of it by their diffuse and their other lobes.
    float diffuse;
    float specular;
    uint32_t mapParts;  // domes
    // With UCR_LIGHT_SHADOW_CONTROLS. The share of the light that still arrives where it is shadowed. How
    // far from a surface something shadows it: 1e30 for any distance, 0 for no shadows at all. And the
    // last part of that distance, over which shadows fade out by the power of a gamma; 0 for none.
    float shadowColor[3];
    float shadowDistance;
    float shadowFalloff;
    float shadowFalloffGamma;
};

// The light tree (kernel/light/light_tree.h) over local lights and emissive triangles: a binary
// tree with one emitter per leaf. A node bounds its emitters' positions, the directions they
// emit in (a cone of normals round axis spread by thetaO, each emitting up to thetaE past its
// normal; kept as cosines and sines) and their power.
#define UCR_TREE_LEAF 0x80000000u
#define UCR_TREE_END 0xffffffffu
// More local lights than this are found through the light tree's bounds by the rays that pass
// them; up to it, testing each costs less than the walk.
#define UCR_LIGHTS_TESTED_IN_TURN 8u
// From UCR_LIGHTS_WEIGHED_FROM emitters up to this many, next event estimation weighs each by itself, not the nodes above
// them (ucr_few_emitters): a node is judged by a sphere round all it holds, by which a large light close to
// a surface is hardly ever picked.
#define UCR_LIGHTS_WEIGHED_FROM 3u
#define UCR_LIGHTS_WEIGHED_IN_TURN 8u

struct UcrLightTreeNodeGpu
{
    float centre[3];  // of the bounding box
    float radius2;    // half its diagonal, squared
    float axis[3];
    float energy;
    float cosThetaO;
    float sinThetaO;
    float cosThetaE;
    uint32_t child;  // internal: the left child, the right one follows; leaf: UCR_TREE_LEAF | emitter
    // For the rays that look for the lights they pass (ucr_lights_along_ray): the node to go on with
    // when this one's bounds are missed or its subtree is done, UCR_TREE_END after the last; and
    // how many local lights (not triangles, which are geometry) are below it.
    uint32_t skip;
    uint32_t lights;
};

// What a leaf holds: a light, or a triangle of an emissive mesh with its emitted radiance.
struct UcrEmitterGpu
{
    uint32_t light;      // index into the lights; UCR_NO_EMITTER for a triangle
    uint32_t instance;
    uint32_t primitive;
    uint32_t trail;      // the way down from the root: bit k set is the right child at depth k
    float radiance[3];   // a triangle's emission (both sides)
    float pad0;
};

// A volume (kernel/volume/volume.h): a grid of bricks of 8 voxels a side, kept where there is
// something. A brick has 9 values a side for each channel, those of its neighbours' first voxels
// too, so that what is between voxels is read from one brick.
#define UCR_VOLUME_BRICK_VALUES 729u
#define UCR_VOLUME_EMPTY 0xffffffffu

struct UcrVolumeGpu
{
    UCR_PTR(uint32_t) index;     // each brick's place in data, or UCR_VOLUME_EMPTY
    UCR_PTR(float) majorants;    // the most extinction in each brick, over all colours
    UCR_PTR(uint16_t) data;      // 16-bit floats
    float worldToGrid[12];       // rows of a 3x4 matrix for column vectors, to voxels
    uint32_t bricks[3];
    uint32_t channels;           // of a brick: extinction's, then scattering's, then emission's
    uint32_t extinctionChannels;  // 3, or 1 times extinction
    uint32_t scatteringChannels;  // 3, or 0: albedo times the extinction
    uint32_t emissionChannels;    // 3, 1 times emission, or 0
    float anisotropy;
    float extinction[3];
    float albedo[3];
    float emission[3];
    int32_t primId;
    int32_t instanceId;
    uint32_t linkMask;
    uint32_t flags;  // UCR_INSTANCE_*
    uint32_t pad0;
};

// What the colour AOV shows instead of the rendered image, for checking the scene.
#define UCR_DEBUG_VIEW_NONE 0u
#define UCR_DEBUG_VIEW_SHADING_NORMAL 1u
#define UCR_DEBUG_VIEW_GEOMETRIC_NORMAL 2u
#define UCR_DEBUG_VIEW_BASE_COLOR 3u
#define UCR_DEBUG_VIEW_SAMPLE_COUNT 4u  // samples taken, as a fraction of maxSamples

// Camera rays that miss show the dome.
#define UCR_FRAME_DOME_VISIBLE_TO_CAMERA 0x1u
// Some material is a cut-out: shadow rays look for them instead of stopping at any hit.
#define UCR_FRAME_HAS_CUTOUTS 0x2u
// Dispatch covers only active 8x8 tiles listed in activeTiles (packed tileX | (tileY << 16)).
#define UCR_FRAME_COMPACT_TILES 0x4u
// An interactive frame (kernel/integrator/interactive.h). Metal knows from its pipeline variant;
// the other backends, which have none, from this.
#define UCR_FRAME_INTERACTIVE 0x8u
// Each pixel of an interactive frame takes the film's random place in it rather than the frame's
// jitter: for denoisers that are not told the jitter (OptiX's).
#define UCR_FRAME_PIXEL_JITTER 0x10u
// And its samples are kept for tests too (FrameRequest::interactiveCapture).
#define UCR_FRAME_CAPTURE 0x20u
// The path of a pixel's centre through the middle of an open lens, for depth and ids, and no sample
// (kernel/film/film.h): for kernels that trace one path a call.
#define UCR_FRAME_LENS_CENTRE 0x100u
// Surfaces are shaded by the fast BSDF, not the reference one (kernel/closure/bsdf.h): the render
// setting ucr:bsdf. For kernels that have both.
#define UCR_FRAME_FAST_BSDF 0x80u
// Something is hidden from the camera: its rays only meet what has UCR_LINK_EVERYONE.
#define UCR_FRAME_CAMERA_MASK 0x40u
// There is a choice between lights for next event estimation: more than one, or a dome with an image,
// whose directions are as good as many.
#define UCR_FRAME_LIGHT_CHOICE 0x200u
// Some instance says a priority (UCR_INSTANCE_RANKED): paths keep track of what they are inside of.
#define UCR_FRAME_NESTED 0x400u

// The path guiding grid (kernel/integrator/guiding.h): cells of the hash table and the
// direction bins of each (16 x 16 over the sphere).
#define UCR_GUIDE_CELL_BITS 15u
#define UCR_GUIDE_CELLS (1u << UCR_GUIDE_CELL_BITS)
// Each cell's distribution is a mixture of this many von Mises-Fisher lobes (guiding.h):
// its statistics take 4 floats a lobe, its model 8.
#define UCR_GUIDE_LOBES 8u
#define UCR_GUIDE_STATS (UCR_GUIDE_LOBES * 4u)
#define UCR_GUIDE_MODEL (UCR_GUIDE_LOBES * 8u)
// Paths train the guiding grid during this many samples of an image; later samples use the
// distributions as they are then, which spares them the grid's atomics and rebuilds.
#define UCR_GUIDE_TRAIN_SAMPLES 256u

// Places of the camera over the shutter.
#define UCR_MAX_CAMERA_KEYS 9u

struct UcrFrameParams
{
    // Hydra's matrices for row vectors (p' = p * M), row-major.
    float clipToWorld[16];
    float worldToClip[16];

    // Pixel (x, y) of the film maps to NDC as ndc = (pixel + jitter) * ndcScale + ndcOffset.
    float ndcScale[2];
    float ndcOffset[2];

    uint32_t lightCount;
    // Next event estimation picks among the first sampledLightCount lights; the rest (domes of
    // a constant colour, which BSDF sampling finds as well as anything) only BSDF rays reach. A constant
    // dome whose shadows are linked or have controls is among the first: its shadow rays are its own.
    uint32_t sampledLightCount;
    // The first infiniteLightCount lights (distant lights and the domes that are sampled) are picked against
    // the light tree; the rest up to sampledLightCount are in it.
    uint32_t infiniteLightCount;
    uint32_t emitterCount;  // 0: no tree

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

    float clampIndirect;  // 0 is off; the largest channel one indirect contribution may have
    float glossyFilter;   // 0 is off; the share of a bounce's roughness later glossy bounces keep
    uint32_t seed;        // picks another set of the sampler's sequences (kernel/util/random.h)

    // Interactive frames (UCR_FEATURE_INTERACTIVE): width and height are the lower resolution
    // they are traced at, output the film's. Every pixel of a frame has the same jitter.
    uint32_t outputWidth;
    uint32_t outputHeight;
    float jitter[2];  // from the pixel centre
    uint32_t previousInstanceCount;
    float blend;  // the film's share of the image, against the last interactive frame
    float previousWorldToClip[16];
    float reactive;  // how far to distrust the frames before this one, 0 to 1

    // Where the film is in the whole image: a region samples as the whole image does there.
    uint32_t pixelOffsetX;
    uint32_t pixelOffsetY;

    // Motion blur. Times run from 0, where the shutter opens, to 1, where it closes; frameTime is
    // the one of the frame itself, which guides and interactive frames show. cameraMotion is
    // clipToWorld at even times, cameraKeys of them, or 0 when the camera stands still.
    float frameTime;
    uint32_t cameraKeys;
    uint32_t volumeCount;
    float cameraMotion[UCR_MAX_CAMERA_KEYS * 16u];

    // Depth of field. A ray through a point of the lens meets the near and the far plane this far, in
    // NDC, from where the one through its centre does, for the edge of the lens in x and in y; all 0
    // for a pinhole.
    float lensNear[2];
    float lensFar[2];

    // Current scene frame number (USD timeCode / MaterialX frame and time nodes).
    float frame;

    // A sphere around the points and curves that are solid, and the longest way through one of
    // them; solidReach 0 when there are none (kernel/integrator/solids.h).
    float solidBounds[4];
    float solidReach;

    // The camera's exposure: what a path brings to the image is scaled by it, and so are its light
    // path AOVs. clampIndirect is of what a path carries, before that.
    float exposure;
};
