// Metal entry points. The work is in the shared kernel headers; these map threads to pixels,
// bind buffers and supply the Tracer. Buffer indices are the argument table's slots in
// metal_device.mm.
#include <metal_raytracing>

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"

// What a scene and a frame use beyond the features that are a function constant each (UCR_FEATURE_*
// from UCR_FEATURE_COUNT on): the types of its lights, whether any is shaped, linked or has multipliers,
// hair, media, points and curves to start inside, a lens, a debug view. One number, whose bits they are.
// Ahead of every header of the kernels: each has its own switch where none is defined yet, as the OptiX
// device's kernels have (device/optix/kernels.cu). Code a scene never runs is not free where it is
// compiled in: without these a sample of a scene lit by a dome takes a quarter longer
// (docs/BENCHMARKS.md).
constant uint ucr_more_features_fc [[function_constant(UCR_METAL_CONSTANT_MORE)]];
constant uint ucr_more_features =
    is_function_constant_defined(ucr_more_features_fc) ? ucr_more_features_fc : 0xffffffffu;
#define UCR_METAL_HAS(bits) ((ucr_more_features & uint((bits) >> UCR_FEATURE_COUNT)) != 0u)
#define ucr_feature_light_type(type) UCR_METAL_HAS(UCR_FEATURE_LIGHT_TYPE(type))
#define ucr_feature_light_shaping UCR_METAL_HAS(UCR_FEATURE_LIGHT_SHAPING)
#define ucr_feature_light_links UCR_METAL_HAS(UCR_FEATURE_LIGHT_LINKS)
#define ucr_feature_camera_visibility UCR_METAL_HAS(UCR_FEATURE_LIGHT_LINKS)
#define ucr_feature_light_response UCR_METAL_HAS(UCR_FEATURE_LIGHT_RESPONSE)
#define ucr_feature_solids UCR_METAL_HAS(UCR_FEATURE_SOLIDS)
#define ucr_feature_hair UCR_METAL_HAS(UCR_FEATURE_HAIR)
#define ucr_feature_medium UCR_METAL_HAS(UCR_FEATURE_MEDIUM)
#define ucr_feature_lens UCR_METAL_HAS(UCR_FEATURE_LENS)
#define ucr_feature_light_choice UCR_METAL_HAS(UCR_FEATURE_LIGHT_CHOICE)
#define ucr_feature_few_emitters UCR_METAL_HAS(UCR_FEATURE_FEW_EMITTERS)
#define ucr_feature_debug_views UCR_METAL_HAS(UCR_FEATURE_DEBUG_VIEWS)
#define ucr_feature_composites UCR_METAL_HAS(UCR_FEATURE_COMPOSITES)
#define ucr_feature_nested UCR_METAL_HAS(UCR_FEATURE_NESTED)

#include "device/metal/link_masks.h"
#include "device/metal/metal_textures.h"
#include "kernel/film/film.h"
#include "kernel/integrator/interactive.h"
#include "kernel/integrator/solids.h"

using namespace metal::raytracing;

// Hardware ray tracing through the instance acceleration structure. The intersector object,
// not an intersection query, keeps the GPU's reordering of hits (docs/ARCHITECTURE.md §6).
// Curves are all round, straight or cubic Bezier ones (hydra/curves.h); telling the intersector the
// basis would not make it faster. A scene without any leaves them out.
using UcrTriangleIntersector = intersector<triangle_data, instancing>;
using UcrCurveIntersector = intersector<triangle_data, curve_data, instancing>;
// A scene that moves has an acceleration structure of another kind, and rays have a time.
using UcrMovingAccel = acceleration_structure<instancing, primitive_motion, instance_motion>;
using UcrMovingTriangleIntersector = intersector<triangle_data, instancing, primitive_motion, instance_motion>;
using UcrMovingCurveIntersector =
    intersector<triangle_data, curve_data, instancing, primitive_motion, instance_motion>;
constant bool ucr_feature_still = !ucr_feature_motion;
// And one with more shadow linking collections than an instance mask has bits has several of them.
struct UcrAccelEntry
{
    instance_acceleration_structure accel;
};
struct UcrMovingAccelEntry
{
    UcrMovingAccel accel;
};
constant bool ucr_feature_shadow_groups_fc [[function_constant(17)]];
constant bool ucr_feature_shadow_groups =
    is_function_constant_defined(ucr_feature_shadow_groups_fc) ? ucr_feature_shadow_groups_fc : false;
constant bool ucr_accel_still = ucr_feature_still && !ucr_feature_shadow_groups;
constant bool ucr_accel_moving = ucr_feature_motion && !ucr_feature_shadow_groups;
constant bool ucr_accels_still = ucr_feature_still && ucr_feature_shadow_groups;
constant bool ucr_accels_moving = ucr_feature_motion && ucr_feature_shadow_groups;
constant bool ucr_feature_film = !ucr_feature_interactive;

template <typename Intersector>
void ucr_set_up(thread Intersector& isect, bool curves)
{
    isect.force_opacity(forced_opacity::opaque);
    isect.assume_geometry_type(curves ? geometry_type::triangle | geometry_type::curve : geometry_type::triangle);
    if (curves)
        isect.assume_curve_type(curve_type::round);
}

struct UcrMetalTracer
{
    instance_acceleration_structure accel;
    UcrMovingAccel movingAccel;
    // One for each group of shadow linking collections, in place of the above; the first is theirs.
    device const UcrAccelEntry* accels;
    device const UcrMovingAccelEntry* movingAccels;
    float time;
    bool empty;
    // The points and curves that are solid (kernel/integrator/solids.h): a sphere around them and
    // the longest way through one; solidReach 0 when there are none.
    float3 solidCentre;
    float solidRadius;
    float solidReach;

    UcrHit intersect(float3 origin, float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL) thread
    {
        UcrHit hit;
        hit.hit = false;
        if (empty)
            return hit;
        trace(ray(origin, direction, 0.0f, tMax), mask, false, hit);
        // Metal's points and curves report no hit to a ray that starts just inside one, Embree's
        // do: the wall it leaves through, which a ray coming the other way enters (solids.h). The
        // search is of the whole scene, but the forward one has found every triangle and every
        // wall entered before its hit; it skips the surface it starts on.
        const float far = ucr_feature_solids ? ucr_solid_search_from(solidCentre, solidRadius, solidReach, origin,
                                                                     direction, hit.hit ? hit.t : tMax)
                                             : 0.0f;
        if (far > 0.0f)
        {
            const float3 start = origin + direction * far;
            const float skip = ucr_solid_search_skip(start);
            if (far > skip)
            {
                UcrHit back;
                back.hit = false;
                trace(ray(start, -direction, skip, far), mask, false, back);
                if (back.hit && ucr_solid_wall_nearer(hit.hit, hit.t, far, back.t))
                {
                    hit = back;
                    hit.t = max(far - back.t, 0.0f);
                }
            }
        }
        return hit;
    }

    // For the steps of a walk inside a material: other backends sort threads by what they hit, here
    // there is nothing to sort.
    UcrHit intersectUnsorted(float3 origin, float3 direction, float tMax) thread
    {
        return intersect(origin, direction, tMax);
    }
    void sort(thread UcrHit&) thread {}

    bool occluded(float3 origin, float3 direction, float tMax, uint32_t mask) thread
    {
        UcrHit hit;
        hit.hit = false;
        if (empty)
            return false;
        trace(ray(origin, direction, 0.0f, tMax), mask, true, hit);
        if (hit.hit)
            return true;
        if (!ucr_feature_solids)
            return false;
        const float far = ucr_solid_search_from(solidCentre, solidRadius, solidReach, origin, direction, tMax);
        if (!(far > 0.0f))
            return false;
        const float3 start = origin + direction * far;
        const float skip = ucr_solid_search_skip(start);
        if (far <= skip)
            return false;
        trace(ray(start, -direction, skip, far), mask, true, hit);
        return hit.hit;
    }

private:
    void trace(ray r, uint32_t mask, bool any, thread UcrHit& hit) thread
    {
        if (ucr_feature_shadow_groups)
        {
            // Other than all, a mask is one category's bit.
            uint32_t group = 0u;
            if (mask != UCR_LINK_ALL && mask > UCR_LINK_EVERYONE)
            {
                group = (ctz(mask) - 1u) / UCR_SHADOW_GROUP_BITS;
                mask = ucr_shadow_group_mask(mask, group);
            }
            if (ucr_feature_motion)
                movingAccel = movingAccels[group].accel;
            else
                accel = accels[group].accel;
        }
        if (ucr_feature_motion && ucr_feature_curves)
        {
            UcrMovingCurveIntersector isect;
            ucr_set_up(isect, true);
            isect.accept_any_intersection(any);
            readCurves(isect.intersect(r, movingAccel, mask, time), hit);
        }
        else if (ucr_feature_motion)
        {
            UcrMovingTriangleIntersector isect;
            ucr_set_up(isect, false);
            isect.accept_any_intersection(any);
            read(isect.intersect(r, movingAccel, mask, time), hit);
        }
        else if (ucr_feature_curves)
        {
            UcrCurveIntersector isect;
            ucr_set_up(isect, true);
            isect.accept_any_intersection(any);
            readCurves(isect.intersect(r, accel, mask), hit);
        }
        else
        {
            UcrTriangleIntersector isect;
            ucr_set_up(isect, false);
            isect.accept_any_intersection(any);
            read(isect.intersect(r, accel, mask), hit);
        }
    }

    template <typename Result>
    static void read(Result result, thread UcrHit& hit)
    {
        if (result.type == intersection_type::none)
            return;
        hit.hit = true;
        hit.t = result.distance;
        hit.u = result.triangle_barycentric_coord.x;
        hit.v = result.triangle_barycentric_coord.y;
        hit.instance = result.instance_id;
        hit.primitive = result.primitive_id;
    }

    template <typename Result>
    static void readCurves(Result result, thread UcrHit& hit)
    {
        read(result, hit);
        if (result.type != intersection_type::curve)
            return;
        hit.u = result.curve_parameter;
        hit.v = 0.0f;
    }
};

// The textures an interactive frame writes for the denoised upscaler; the other variants do not
// have them.
#define UCR_INTERACTIVE_TEXTURE(name, slot) \
    texture2d<float, access::write> name [[texture(slot), function_constant(ucr_feature_interactive_fc)]]

kernel void ucr_path_trace_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                  device const UcrMeshGpu* meshes [[buffer(1)]],
                                  device const UcrInstanceGpu* instances [[buffer(2)]],
                                  device const UcrMaterialGpu* materials [[buffer(3)]],
                                  device const UcrLightGpu* lights [[buffer(4)]],
                                  instance_acceleration_structure accel [[buffer(5), function_constant(ucr_accel_still)]],
                                  UcrMovingAccel movingAccel [[buffer(5), function_constant(ucr_accel_moving)]],
                                  device const UcrAccelEntry* accels [[buffer(5), function_constant(ucr_accels_still)]],
                                  device const UcrMovingAccelEntry* movingAccels [[buffer(5), function_constant(ucr_accels_moving)]],
                                  device float4* accum [[buffer(6)]],
                                  device float4* color [[buffer(7)]],
                                  device float* depth [[buffer(8)]],
                                  device int32_t* primId [[buffer(9)]],
                                  device int32_t* instanceId [[buffer(10)]],
                                  device int32_t* elementId [[buffer(11)]],
                                  device const UcrInstr* materialCode [[buffer(12)]],
                                  device const float* materialConstants [[buffer(13)]],
                                  device const UcrTextureMetal* textureTable [[buffer(14)]],
                                  device float4* accumHalf [[buffer(15)]],
                                  device uint32_t* pixelCount [[buffer(16)]],
                                  device const float* lightData [[buffer(19)]],
                                  device const UcrLightTreeNodeGpu* lightTree [[buffer(20)]],
                                  device const UcrEmitterGpu* emitters [[buffer(21)]],
                                  device uint32_t* guideKeys [[buffer(22)]],
                                  device float* guideTrain [[buffer(23)]],
                                  device float* guideCounts [[buffer(24)]],
                                  device const float* guideModel [[buffer(25)]],
                                  device const UcrInstanceGpu* previousInstances [[buffer(26), function_constant(ucr_feature_interactive_fc)]],
                                  device UcrInteractiveCapture* capture [[buffer(18), function_constant(ucr_feature_interactive_fc)]],
                                  device const uint32_t* activeTiles [[buffer(26), function_constant(ucr_feature_film)]],
                                  constant UcrAovFrame& aovFrame [[buffer(27)]],
                                  device const float* motionKeys [[buffer(28)]],
                                  device const UcrVolumeGpu* volumes [[buffer(29)]],
                                  constant UcrCacheFrame& cacheFrame [[buffer(17), function_constant(ucr_feature_cache)]],
                                  constant UcrReuseFrame& reuseFrame [[buffer(30), function_constant(ucr_feature_reuse)]],
                                  device const uint32_t* blueNoise [[buffer(30), function_constant(ucr_feature_film)]],
                                  UCR_INTERACTIVE_TEXTURE(colorOut, 0),
                                  UCR_INTERACTIVE_TEXTURE(depthOut, 1),
                                  UCR_INTERACTIVE_TEXTURE(motionOut, 2),
                                  UCR_INTERACTIVE_TEXTURE(diffuseOut, 3),
                                  UCR_INTERACTIVE_TEXTURE(specularOut, 4),
                                  UCR_INTERACTIVE_TEXTURE(normalOut, 5),
                                  UCR_INTERACTIVE_TEXTURE(roughnessOut, 6),
                                  UCR_INTERACTIVE_TEXTURE(hitDistanceOut, 7),
                                  UCR_INTERACTIVE_TEXTURE(reactiveOut, 8),
                                  UCR_INTERACTIVE_TEXTURE(noiseFreeOut, 9),
                                  uint2 threadPos [[thread_position_in_grid]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint2 tid [[thread_position_in_threadgroup]])
{
    uint2 gid = threadPos;
    // The first of two dispatches takes a band of the image (kernel/integrator/survivors.h).
    const uint32_t start = ucr_ablated(UCR_SURVIVORS_LIST) ? aovFrame.survivorNumbers[UCR_SURVIVOR_START] : 0u;
    if (ucr_ablated(UCR_SURVIVORS_REST))
    {
        // One thread for each path the first listed.
        const uint32_t at = aovFrame.survivors[threadPos.x].pixel;
        gid = uint2(at % params.width, at / params.width);
    }
    else if (ucr_feature_film && (params.flags & UCR_FRAME_COMPACT_TILES) != 0u)
    {
        const uint32_t packed = activeTiles[start + tgid.x];
        gid = uint2((packed & 0xffffu) * 8u + tid.x, (packed >> 16u) * 8u + tid.y);
    }
    else if (ucr_ablated(UCR_SURVIVORS_LIST))
        gid.y += start;
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;
    // Already looked at here, before anything is set up for a pixel that has stopped.
    if (!ucr_feature_interactive && params.sampleIndex != 0 && (pixelCount[pixel] & UCR_PIXEL_STOPPED) != 0u)
        return;

    UcrSceneView scene;
    scene.meshes = meshes;
    scene.instances = instances;
    scene.materials = materials;
    scene.lights = lights;
    scene.lightData = lightData;
    scene.lightTree = lightTree;
    scene.emitters = emitters;
    scene.materialCode = materialCode;
    scene.materialConstants = materialConstants;
    scene.guide.keys = guideKeys;
    scene.guide.train = guideTrain;
    scene.guide.counts = guideCounts;
    scene.guide.model = guideModel;
    UcrMetalTextures textures;
    textures.table = textureTable;
    textures.count = params.textureCount;

    UcrMetalTracer tracer;
    if (ucr_accels_moving)
        tracer.movingAccels = movingAccels;
    else if (ucr_accels_still)
        tracer.accels = accels;
    else if (ucr_feature_motion)
        tracer.movingAccel = movingAccel;
    else
        tracer.accel = accel;
    scene.motion = motionKeys;
    scene.volumes = volumes;
    scene.blueNoise = ucr_feature_film ? blueNoise : nullptr;
    if (ucr_ablated(UCR_SURVIVORS_LIST | UCR_SURVIVORS_REST))
    {
        scene.survivors.list = aovFrame.survivors;
        scene.survivors.numbers = aovFrame.survivorNumbers;
        scene.survivors.pixel = pixel;
        scene.survivors.entry = threadPos.x;
    }
    scene.time = tracer.time = params.frameTime;
    tracer.empty = params.instanceCount == 0;
    tracer.solidCentre = float3(params.solidBounds[0], params.solidBounds[1], params.solidBounds[2]);
    tracer.solidRadius = params.solidBounds[3];
    tracer.solidReach = params.solidReach;

    if (ucr_feature_cache)
    {
        scene.cache.parameters = cacheFrame.parameters;
        scene.cache.samples = cacheFrame.samples;
        scene.cache.eye = float3(cacheFrame.eye[0], cacheFrame.eye[1], cacheFrame.eye[2]);
        scene.cache.use = cacheFrame.use;
        // Another pixel of each block every frame.
        const uint2 block = gid / UCR_CACHE_BLOCK;
        scene.cache.sample = block.y * (params.width / UCR_CACHE_BLOCK) + block.x;
        const uint32_t turn = ucr_cache_mix(scene.cache.sample * 7919u + params.sampleIndex) % (UCR_CACHE_BLOCK * UCR_CACHE_BLOCK);
        const uint2 in = gid % UCR_CACHE_BLOCK;
        scene.cache.trains = in.y * UCR_CACHE_BLOCK + in.x == turn && block.x < params.width / UCR_CACHE_BLOCK &&
                             block.y < params.height / UCR_CACHE_BLOCK;
        if (scene.cache.trains)
            cacheFrame.samples[scene.cache.sample].valid = 0.0f;
    }
    if (ucr_feature_reuse)
    {
        scene.reuse.now = reuseFrame.now;
        scene.reuse.before = reuseFrame.before;
        scene.reuse.previousInstances = previousInstances;
        scene.reuse.history = reuseFrame.history;
        scene.reuse.candidates = reuseFrame.candidates;
        scene.reuse.neighbours = reuseFrame.neighbours;
        scene.reuse.radius = reuseFrame.radius;
        scene.reuse.countLimit = reuseFrame.countLimit;
        scene.reuse.x = gid.x;
        scene.reuse.y = gid.y;
        reuseFrame.now[pixel].count = 0.0f;  // until a surface has one
    }

    UcrAovPixel aov;
    aov.frame = &aovFrame;
    aov.pixel = pixel;

    if (ucr_feature_interactive)
    {
        const UcrInteractiveSample s =
            ucr_interactive_pixel(params, scene, tracer, textures, aov, previousInstances, gid.x, gid.y);
        // MetalFX has its rows top-down, the film bottom-up.
        const uint2 at = uint2(gid.x, params.height - 1u - gid.y);
        colorOut.write(s.color, at);
        depthOut.write(float4(s.depth), at);
        motionOut.write(float4(s.motionX, -s.motionY, 0.0f, 0.0f), at);
        diffuseOut.write(float4(s.diffuseAlbedo, 1.0f), at);
        specularOut.write(float4(s.specularAlbedo, 1.0f), at);
        normalOut.write(float4(s.normal, 0.0f), at);
        roughnessOut.write(float4(s.roughness), at);
        hitDistanceOut.write(float4(s.hitDistance), at);
        reactiveOut.write(float4(params.reactive), at);
        noiseFreeOut.write(float4(s.noiseFree), at);
        depth[pixel] = s.depth;
        primId[pixel] = s.primId;
        instanceId[pixel] = s.instanceId;
        elementId[pixel] = s.elementId;
        if ((params.flags & UCR_FRAME_CAPTURE) != 0u)
            ucr_interactive_capture(capture + pixel, s);
        return;
    }

    UcrFilm film;
    film.accum = accum;
    film.accumHalf = accumHalf;
    film.color = color;
    film.depth = depth;
    film.primId = primId;
    film.instanceId = instanceId;
    film.elementId = elementId;
    film.pixelCount = pixelCount;
    film.cascades = aovFrame.cascades;
    ucr_film_pixel(params, scene, tracer, textures, aov, film, gid.x, gid.y);
}

// Between a sample's two dispatches (kernel/integrator/survivors.h): the grid of the second, one
// thread for each path the first listed, and the start of the next band. The numbers are
// UCR_SURVIVOR_*, after the two that adaptive sampling counts in.
kernel void ucr_survivor_grid_kernel(device uint32_t* counters [[buffer(18)]])
{
    device uint32_t* numbers = counters + 2;
    const uint32_t listed = numbers[UCR_SURVIVOR_LISTED];
    numbers[UCR_SURVIVOR_LISTED] = 0u;
    numbers[UCR_SURVIVOR_START] += numbers[UCR_SURVIVOR_STEP];
    numbers[UCR_SURVIVOR_TOTAL] += listed;
    numbers[UCR_SURVIVOR_GRID + 0u] = listed;
    numbers[UCR_SURVIVOR_GRID + 1u] = 1u;
    numbers[UCR_SURVIVOR_GRID + 2u] = 1u;
    numbers[UCR_SURVIVOR_GRID + 3u] = 64u;
    numbers[UCR_SURVIVOR_GRID + 4u] = 1u;
    numbers[UCR_SURVIVOR_GRID + 5u] = 1u;
}

// Path guiding (kernel/integrator/guiding.h): the grid emptied when the image starts again,
// one thread per cell.
kernel void ucr_guide_clear_kernel(device uint32_t* keys [[buffer(22)]],
                                   device float* train [[buffer(23)]],
                                   device float* counts [[buffer(24)]],
                                   device float* model [[buffer(25)]],
                                   uint gid [[thread_position_in_grid]])
{
    if (gid >= UCR_GUIDE_CELLS)
        return;
    keys[gid] = 0u;
    counts[gid * 2u] = 0.0f;
    counts[gid * 2u + 1u] = 0.0f;
    for (uint32_t i = 0; i < UCR_GUIDE_STATS; ++i)
        train[gid * UCR_GUIDE_STATS + i] = 0.0f;
    ucr_guide_reset(model, gid);
}

// And every cell's model refitted to what the paths so far brought back, one thread per cell.
kernel void ucr_guide_build_kernel(device const uint32_t* keys [[buffer(22)]],
                                   device float* train [[buffer(23)]],
                                   device const float* counts [[buffer(24)]],
                                   device float* model [[buffer(25)]],
                                   uint gid [[thread_position_in_grid]])
{
    if (gid < UCR_GUIDE_CELLS)
        ucr_guide_build(keys, train, counts, model, gid);
}

// Adaptive sampling, first pass: whether each pixel's own error is below the threshold.
kernel void ucr_adaptive_error_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                      device const float4* accum [[buffer(6)]],
                                      device const float4* accumHalf [[buffer(15)]],
                                      device const uint32_t* pixelCount [[buffer(16)]],
                                      device uint8_t* below [[buffer(17)]],
                                      uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;
    below[pixel] = ucr_pixel_below(params, accum[pixel], accumHalf[pixel], pixelCount[pixel]) ? 1 : 0;
}

// Second pass: a pixel stops when its neighbours are all below the threshold, whatever its own
// error (kernel/film/adaptive.h says why); active pixels and 8x8 tiles are compacted for the next
// dispatches so fully converged tiles are skipped without losing 2D SIMD coherence.
kernel void ucr_adaptive_stop_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                     device uint32_t* pixelCount [[buffer(16)]],
                                     device const uint8_t* below [[buffer(17)]],
                                     device atomic_uint* active [[buffer(18)]],
                                     device uint32_t* activeTiles [[buffer(26)]],
                                     uint2 gid [[thread_position_in_grid]],
                                     uint2 tgid [[threadgroup_position_in_grid]],
                                     uint2 tid [[thread_position_in_threadgroup]])
{
    threadgroup atomic_uint tileActive;
    if (tid.x == 0u && tid.y == 0u)
        atomic_store_explicit(&tileActive, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x < params.width && gid.y < params.height)
    {
        const uint32_t pixel = gid.y * params.width + gid.x;
        if ((pixelCount[pixel] & UCR_PIXEL_STOPPED) == 0u)
        {
            if (ucr_pixel_stops(params, below, gid.x, gid.y))
                pixelCount[pixel] |= UCR_PIXEL_STOPPED;
            else
                atomic_fetch_add_explicit(&tileActive, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.x == 0u && tid.y == 0u)
    {
        const uint32_t n = atomic_load_explicit(&tileActive, memory_order_relaxed);
        if (n > 0u)
        {
            atomic_fetch_add_explicit(active, n, memory_order_relaxed);
            const uint32_t slot = atomic_fetch_add_explicit(active + 1u, 1u, memory_order_relaxed);
            activeTiles[slot] = (tgid.x & 0xffffu) | (tgid.y << 16u);
        }
    }
}

// An interactive frame to the film's images: the upscaled colour (rows top-down), its alpha from
// the frame it was made from, and the nearest depth and ids.
kernel void ucr_present_kernel(constant UcrFrameParams& params [[buffer(0)]],
                               device float4* color [[buffer(1)]],
                               device float4* shown [[buffer(2)]],
                               device float* depth [[buffer(3)]],
                               device int32_t* primId [[buffer(4)]],
                               device int32_t* instanceId [[buffer(5)]],
                               device int32_t* elementId [[buffer(6)]],
                               device const float* lowDepth [[buffer(7)]],
                               device const int32_t* lowPrimId [[buffer(8)]],
                               device const int32_t* lowInstanceId [[buffer(9)]],
                               device const int32_t* lowElementId [[buffer(10)]],
                               texture2d<float> upscaled [[texture(0)]],
                               texture2d<float> traced [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.outputWidth || gid.y >= params.outputHeight)
        return;
    constexpr sampler linear(filter::linear, address::clamp_to_edge);
    const uint32_t pixel = gid.y * params.outputWidth + gid.x;
    const float2 uv = (float2(gid) + 0.5f) / float2(params.outputWidth, params.outputHeight);
    // The traced frame is sampled where this pixel was without the frame's jitter.
    const float2 at = uv - float2(params.jitter[0], params.jitter[1]) / float2(params.width, params.height);
    const float3 rgb = upscaled.sample(linear, float2(uv.x, 1.0f - uv.y), level(0.0f)).xyz;
    const float alpha = traced.sample(linear, float2(at.x, 1.0f - at.y), level(0.0f)).w;
    const float4 c = float4(max(rgb, float3(0.0f)), alpha);
    color[pixel] = c;
    shown[pixel] = c;
    const uint2 low = uint2(clamp(at * float2(params.width, params.height), float2(0.0f),
                                  float2(params.width - 1u, params.height - 1u)));
    const uint32_t from = low.y * params.width + low.x;
    depth[pixel] = lowDepth[from];
    primId[pixel] = lowPrimId[from];
    instanceId[pixel] = lowInstanceId[from];
    elementId[pixel] = lowElementId[from];
}

// The film's first samples, faded in over the last interactive frame.
kernel void ucr_blend_kernel(constant UcrFrameParams& params [[buffer(0)]],
                             device const float4* accum [[buffer(1)]],
                             device const uint32_t* pixelCount [[buffer(2)]],
                             device const float4* shown [[buffer(3)]],
                             device float4* color [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;
    const float samples = float(max(pixelCount[pixel] & UCR_PIXEL_COUNT_MASK, 1u));
    color[pixel] = mix(shown[pixel], accum[pixel] / samples, params.blend);
}

// Re-weights high-energy firefly cascades into film.color (kernel/film/film.h, Zirr et al. 2018).
kernel void ucr_reweight_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                device const float4* accum [[buffer(1)]],
                                device const uint32_t* pixelCount [[buffer(2)]],
                                device const float4* cascades [[buffer(3)]],
                                device float4* color [[buffer(4)]],
                                uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    ucr_reweight_pixel(params, accum, pixelCount, cascades, color, gid.x, gid.y);
}

// The radiance cache learns (kernel/integrator/cache.h). Each thread takes one sample through the
// network and back; a SIMD group adds its threads' gradients up before they go to memory.
struct UcrCacheSimdGroup
{
    float sum(float v) const { return simd_sum(v); }
    bool first() const { return simd_is_first(); }
};

kernel void ucr_cache_gradient_kernel(constant UcrCacheFrame& cache [[buffer(17)]],
                                      uint id [[thread_position_in_grid]])
{
    ucr_cache_gradient(cache, id, UcrCacheSimdGroup());
}

// One step of Adam for each parameter.
kernel void ucr_cache_update_kernel(constant UcrCacheFrame& cache [[buffer(17)]],
                                    uint id [[thread_position_in_grid]])
{
    ucr_cache_update(cache, id);
}
