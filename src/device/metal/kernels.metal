// Metal entry points. The work is in the shared kernel headers; these map threads to pixels,
// bind buffers and supply the Tracer. Buffer indices are the argument table's slots in
// metal_device.mm.
#include <metal_raytracing>

#include "device/metal/metal_textures.h"
#include "kernel/compat/compat.h"
#include "kernel/film/film.h"
#include "kernel/integrator/wavefront.h"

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
    float time;
    bool empty;

    UcrHit intersect(float3 origin, float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL) thread
    {
        UcrHit hit;
        hit.hit = false;
        if (!empty)
            trace(ray(origin, direction, 0.0f, tMax), mask, false, hit);
        return hit;
    }

    bool occluded(float3 origin, float3 direction, float tMax, uint32_t mask) thread
    {
        UcrHit hit;
        hit.hit = false;
        if (!empty)
            trace(ray(origin, direction, 0.0f, tMax), mask, true, hit);
        return hit.hit;
    }

private:
    void trace(ray r, uint32_t mask, bool any, thread UcrHit& hit) thread
    {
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
                                  instance_acceleration_structure accel [[buffer(5), function_constant(ucr_feature_still)]],
                                  UcrMovingAccel movingAccel [[buffer(5), function_constant(ucr_feature_motion)]],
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
    if (ucr_feature_film && (params.flags & UCR_FRAME_COMPACT_TILES) != 0u)
    {
        const uint32_t packed = activeTiles[tgid.x];
        gid = uint2((packed & 0xffffu) * 8u + tid.x, (packed >> 16u) * 8u + tid.y);
    }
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
    if (ucr_feature_motion)
        tracer.movingAccel = movingAccel;
    else
        tracer.accel = accel;
    scene.motion = motionKeys;
    scene.volumes = volumes;
    scene.blueNoise = ucr_feature_film ? blueNoise : nullptr;
    scene.time = tracer.time = params.frameTime;
    tracer.empty = params.instanceCount == 0;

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
        UcrRng rng = ucr_rng_init(gid.x, gid.y, params.sampleIndex, params.seed);
        float unused0, unused1;
        ucr_rng_next2(rng, unused0, unused1);  // the film's jitter: keeps the dimensions the same
        // Through the lens's centre: one sample of a wide lens is more noise than MetalFX takes out.
        float3 origin, direction;
        const float px = float(gid.x) + 0.5f + params.jitter[0];
        const float py = float(gid.y) + 0.5f + params.jitter[1];
        ucr_camera_ray(params, px, py, params.frameTime, 0.0f, 0.0f, origin, direction);
        const UcrRayDiff rayDiff =
            ucr_camera_ray_diff(params, px, py, params.frameTime, 0.0f, 0.0f, origin, direction);
        UcrPrimaryAovs aovs;
        aovs.alpha = 0.0f;
        aovs.depth = 1.0f;
        aovs.primId = aovs.instanceId = aovs.elementId = -1;
        aovs.position = aovs.objectPosition = origin + direction * 1e6f;
        aovs.instance = UCR_NO_EMITTER;
        aovs.normal = -direction;
        aovs.diffuseAlbedo = float3(1.0f);
        aovs.specularAlbedo = float3(0.0f);
        aovs.roughness = 1.0f;
        aovs.specularHitDistance = 0.0f;
        aovs.noiseFree = 1.0f;
        float3 l = ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, true, aovs, aov, 0.0f, rayDiff);
        if (!all(isfinite(l)))
            l = float3(0.0f);

        // Where this point was in the last frame: the camera then, and its instance's place
        // then if the same prim is still at that index.
        float3 before = aovs.position;
        if (aovs.instance < params.previousInstanceCount)
        {
            const UcrInstanceGpu now = instances[aovs.instance], then = previousInstances[aovs.instance];
            if (now.primId == then.primId && now.instanceId == then.instanceId)
                before = ucr_instance_point(then, aovs.objectPosition);
        }
        float w = 1.0f, beforeW = 1.0f;
        const float3 clip = ucr_transform_point_rows(params.worldToClip, aovs.position, w);
        const float3 beforeClip = ucr_transform_point_rows(params.previousWorldToClip, before, beforeW);
        float2 motion = (beforeClip.xy - clip.xy) / float2(params.ndcScale[0], params.ndcScale[1]);
        if (!(beforeW > 0.0f) || !all(isfinite(motion)))
            motion = float2(0.0f);

        // MetalFX has its rows top-down, the film bottom-up.
        const uint2 at = uint2(gid.x, params.height - 1u - gid.y);
        colorOut.write(float4(min(l, float3(60000.0f)), aovs.alpha), at);
        depthOut.write(float4(aovs.depth), at);
        motionOut.write(float4(motion.x, -motion.y, 0.0f, 0.0f), at);
        diffuseOut.write(float4(aovs.diffuseAlbedo, 1.0f), at);
        specularOut.write(float4(aovs.specularAlbedo, 1.0f), at);
        normalOut.write(float4(aovs.normal, 0.0f), at);
        roughnessOut.write(float4(aovs.roughness), at);
        hitDistanceOut.write(float4(max(aovs.specularHitDistance, 0.0f)), at);
        reactiveOut.write(float4(params.reactive), at);
        noiseFreeOut.write(float4(aovs.noiseFree), at);
        depth[pixel] = aovs.depth;
        primId[pixel] = aovs.primId;
        instanceId[pixel] = aovs.instanceId;
        elementId[pixel] = aovs.elementId;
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

// The wavefront driver (kernel/integrator/wavefront.h): a kernel a stage, over queues of paths.
// They take the path tracer's bindings, and the wavefront's memory in slot 22, which is path
// guiding's in the megakernel (the wavefront has no guiding). Paths are pixels of the film.
#define UCR_WF_SCENE_ARGS                                                                                         \
    constant UcrFrameParams &params [[buffer(0)]], device const UcrMeshGpu *meshes [[buffer(1)]],                 \
        device const UcrInstanceGpu *instances [[buffer(2)]], device const UcrMaterialGpu *materials [[buffer(3)]], \
        device const UcrLightGpu *lights [[buffer(4)]],                                                           \
        instance_acceleration_structure accel [[buffer(5), function_constant(ucr_feature_still)]],               \
        UcrMovingAccel movingAccel [[buffer(5), function_constant(ucr_feature_motion)]],                          \
        device const UcrInstr *materialCode [[buffer(12)]], device const float *materialConstants [[buffer(13)]], \
        device const UcrTextureMetal *textureTable [[buffer(14)]], device const float *lightData [[buffer(19)]],  \
        device const UcrLightTreeNodeGpu *lightTree [[buffer(20)]], device const UcrEmitterGpu *emitters [[buffer(21)]], \
        constant UcrWavefrontFrame &wf [[buffer(22)]], device const float *motionKeys [[buffer(28)]],               \
        device const UcrVolumeGpu *volumes [[buffer(29)]], device const uint32_t *blueNoise [[buffer(30)]]

#define UCR_WF_FILM_ARGS                                                                                        \
    device float4 *accum [[buffer(6)]], device float4 *color [[buffer(7)]], device float *depth [[buffer(8)]],   \
        device int32_t *primId [[buffer(9)]], device int32_t *instanceId [[buffer(10)]],                        \
        device int32_t *elementId [[buffer(11)]], device float4 *accumHalf [[buffer(15)]],                      \
        device uint32_t *pixelCount [[buffer(16)]], constant UcrAovFrame &aovFrame [[buffer(27)]]

#define UCR_WF_SCENE_VIEW                                                                    \
    UcrSceneView scene;                                                                      \
    scene.meshes = meshes;                                                                   \
    scene.instances = instances;                                                             \
    scene.materials = materials;                                                             \
    scene.lights = lights;                                                                   \
    scene.lightData = lightData;                                                             \
    scene.lightTree = lightTree;                                                             \
    scene.emitters = emitters;                                                               \
    scene.materialCode = materialCode;                                                       \
    scene.materialConstants = materialConstants;                                             \
    scene.motion = motionKeys;                                                               \
    scene.volumes = volumes;                                                                 \
    scene.blueNoise = blueNoise;                                                             \
    scene.time = params.frameTime;                                                           \
    UcrMetalTextures textures;                                                               \
    textures.table = textureTable;                                                           \
    textures.count = params.textureCount;                                                    \
    UcrMetalTracer tracer;                                                                   \
    if (ucr_feature_motion)                                                                  \
        tracer.movingAccel = movingAccel;                                                    \
    else                                                                                     \
        tracer.accel = accel;                                                                \
    tracer.time = params.frameTime;                                                          \
    tracer.empty = params.instanceCount == 0;

#define UCR_WF_FILM_VIEW                     \
    UcrFilm film;                            \
    film.accum = accum;                      \
    film.accumHalf = accumHalf;              \
    film.color = color;                      \
    film.depth = depth;                      \
    film.primId = primId;                    \
    film.instanceId = instanceId;            \
    film.elementId = elementId;              \
    film.pixelCount = pixelCount;            \
    film.cascades = aovFrame.cascades;

// A place at the end of a queue for each thread that wants one, by one atomic a SIMD group: the
// group's paths stay together, in order. Every thread of the group that is still running calls it.
inline uint32_t ucr_wf_append(device uint32_t* counter, bool want)
{
    const uint32_t one = want ? 1u : 0u;
    const uint32_t before = simd_prefix_exclusive_sum(one);
    const uint32_t total = simd_sum(one);
    uint32_t base = 0u;
    if (simd_is_first() && total > 0u)
        base = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(counter), total, memory_order_relaxed);
    return simd_broadcast_first(base) + before;
}

inline device uint32_t* ucr_wf_queue(constant UcrWavefrontFrame& wf, uint32_t q)
{
    return wf.queues + q * wf.capacity;
}

// Generate: a camera path for each pixel still sampling, queued for the first bounce.
kernel void ucr_wf_generate_kernel(UCR_WF_SCENE_ARGS, UCR_WF_FILM_ARGS, uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    UCR_WF_SCENE_VIEW
    UCR_WF_FILM_VIEW
    (void)tracer;
    (void)textures;
    const uint32_t pixel = gid.y * params.width + gid.x;
    const bool samples = ucr_wf_samples(params, film, pixel);
    if (samples)
    {
        wf.paths[pixel] = ucr_wf_generate(params, scene, pixel, params.sampleIndex);
        if (params.sampleIndex == 0u)
        {
            depth[pixel] = 1.0f;
            primId[pixel] = instanceId[pixel] = elementId[pixel] = -1;
        }
    }
    device UcrWavefrontControl& c = *wf.control;
    const uint32_t slot = ucr_wf_append(&c.queued[c.current ^ 1u], samples);
    if (samples)
        ucr_wf_queue(wf, c.current ^ 1u)[slot] = pixel;
}

// Between stages, one thread: the paths the shade stage queued become those of the next bounce,
// and its shadow rays those of the shadow stage.
kernel void ucr_wf_prepare_kernel(constant UcrWavefrontFrame& wf [[buffer(22)]])
{
    device UcrWavefrontControl& c = *wf.control;
    c.shadows = c.shadowQueued;
    c.shadowQueued = 0u;
    c.shadowGroups[0] = (c.shadows + UCR_WF_GROUP - 1u) / UCR_WF_GROUP;
    c.shadowGroups[1] = c.shadowGroups[2] = 1u;
    c.queued[c.current] = 0u;
    c.current ^= 1u;
    c.paths = c.queued[c.current];
    c.pathGroups[0] = (c.paths + UCR_WF_GROUP - 1u) / UCR_WF_GROUP;
    c.pathGroups[1] = c.pathGroups[2] = 1u;
}

// After a batch of bounces, one thread: the film's stages run once every path has finished.
kernel void ucr_wf_finish_kernel(constant UcrFrameParams& params [[buffer(0)]], constant UcrWavefrontFrame& wf [[buffer(22)]])
{
    device UcrWavefrontControl& c = *wf.control;
    const bool done = c.paths == 0u;
    c.filmGroups[0] = done ? (params.width + 7u) / 8u : 0u;
    c.filmGroups[1] = done ? (params.height + 7u) / 8u : 0u;
    c.filmGroups[2] = 1u;
}

// Intersect: the closest hit of each path's ray, and how many hit each material.
kernel void ucr_wf_intersect_kernel(UCR_WF_SCENE_ARGS, uint id [[thread_position_in_grid]])
{
    device UcrWavefrontControl& c = *wf.control;
    if (id >= c.paths)
        return;
    UCR_WF_SCENE_VIEW
    (void)textures;
    const uint32_t p = ucr_wf_queue(wf, c.current)[id];
    device const UcrWavefrontPath& path = wf.paths[p];
    if (ucr_feature_motion)
        tracer.time = ucr_wf_time(params, scene, p, path.sample, (path.flags & UCR_WF_FIRST) != 0u);
    const float3 origin(path.origin[0], path.origin[1], path.origin[2]);
    const float3 direction(path.direction[0], path.direction[1], path.direction[2]);
    const UcrHit hit = tracer.intersect(origin, direction, UCR_RAY_FAR);
    const uint32_t key = ucr_wf_sort_key(scene, hit, c.buckets);
    wf.hits[p] = ucr_wf_pack_hit(hit, key);
    if (c.sorted != 0u)
    {
        wf.keys[id] = key;
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(wf.buckets + key), 1u, memory_order_relaxed);
    }
}

// Sort, first part, one group of UCR_WF_SCAN threads: where each material's paths start in the
// sorted queue (an exclusive prefix sum of the counts, after them in buckets), and the counts
// emptied for the next bounce.
#define UCR_WF_SCAN 1024u
kernel void ucr_wf_scan_kernel(constant UcrWavefrontFrame& wf [[buffer(22)]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint32_t sums[UCR_WF_SCAN];
    const uint32_t n = wf.control->buckets;
    const uint32_t chunk = (n + UCR_WF_SCAN - 1u) / UCR_WF_SCAN;
    const uint32_t begin = min(tid * chunk, n), end = min(begin + chunk, n);
    uint32_t sum = 0u;
    for (uint32_t k = begin; k < end; ++k)
        sum += wf.buckets[k];
    sums[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Hillis-Steele over the threads' sums.
    for (uint32_t step = 1u; step < UCR_WF_SCAN; step <<= 1u)
    {
        const uint32_t add = tid >= step ? sums[tid - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint32_t at = sums[tid] - sum;
    for (uint32_t k = begin; k < end; ++k)
    {
        const uint32_t count = wf.buckets[k];
        wf.buckets[n + k] = at;
        wf.buckets[k] = 0u;
        at += count;
    }
}

// Sort, second part: each path to its material's place.
kernel void ucr_wf_scatter_kernel(constant UcrWavefrontFrame& wf [[buffer(22)]], uint id [[thread_position_in_grid]])
{
    device UcrWavefrontControl& c = *wf.control;
    if (id >= c.paths)
        return;
    const uint32_t key = wf.keys[id];
    const uint32_t slot = atomic_fetch_add_explicit(
        reinterpret_cast<device atomic_uint*>(wf.buckets + c.buckets + key), 1u, memory_order_relaxed);
    ucr_wf_queue(wf, 2u)[slot] = ucr_wf_queue(wf, c.current)[id];
}

// Shade: the rest of the bounce, with the BSDF; paths that go on are queued for the next one,
// shadow rays for the shadow stage.
kernel void ucr_wf_shade_kernel(UCR_WF_SCENE_ARGS, UCR_WF_FILM_ARGS, uint id [[thread_position_in_grid]])
{
    device UcrWavefrontControl& c = *wf.control;
    if (id >= c.paths)
        return;
    UCR_WF_SCENE_VIEW
    UCR_WF_FILM_VIEW
    (void)tracer;
    const uint32_t p = ucr_wf_queue(wf, c.sorted != 0u ? 2u : c.current)[id];
    UcrWavefrontPath path = wf.paths[p];
    UcrWavefrontMedium medium = (path.flags & UCR_WF_MEDIUM) != 0u ? wf.media[p] : ucr_wf_no_medium();
    UcrWavefrontShadow shadow;
    bool shadowed = false;
    const uint32_t outcome =
        ucr_wf_shade(params, scene, textures, film, p, path, medium, ucr_wf_unpack_hit(wf.hits[p]), shadow, shadowed);
    const bool goesOn = outcome == UCR_WF_CONTINUE;
    // A finished path has only its sample left for the shadow and film stages.
    if (goesOn)
        wf.paths[p] = path;
    else
    {
        device UcrWavefrontPath& done = wf.paths[p];
        done.radiance[0] = path.radiance[0];
        done.radiance[1] = path.radiance[1];
        done.radiance[2] = path.radiance[2];
        done.alpha = path.alpha;
    }
    if ((path.flags & UCR_WF_MEDIUM) != 0u && goesOn)
        wf.media[p] = medium;
    if (shadowed)
        wf.shadows[p] = shadow;
    const uint32_t next = ucr_wf_append(&c.queued[c.current ^ 1u], goesOn);
    if (goesOn)
        ucr_wf_queue(wf, c.current ^ 1u)[next] = p;
    const uint32_t slot = ucr_wf_append(&c.shadowQueued, shadowed);
    if (shadowed)
        ucr_wf_queue(wf, 3u)[slot] = p;
}

// Shadow: next event estimation's rays, and the light they let through.
kernel void ucr_wf_shadow_kernel(UCR_WF_SCENE_ARGS, uint id [[thread_position_in_grid]])
{
    device UcrWavefrontControl& c = *wf.control;
    if (id >= c.shadows)
        return;
    UCR_WF_SCENE_VIEW
    const uint32_t p = ucr_wf_queue(wf, 3u)[id];
    device UcrWavefrontPath& path = wf.paths[p];
    if (ucr_feature_motion)
        scene.time = tracer.time = ucr_wf_time(params, scene, p, path.sample, (path.flags & UCR_WF_FIRST) != 0u);
    const float3 l = ucr_wf_shadow(params, scene, tracer, textures, wf.shadows[p]);
    path.radiance[0] += l.x;
    path.radiance[1] += l.y;
    path.radiance[2] += l.z;
}

// Film: each pixel's finished sample.
kernel void ucr_wf_film_kernel(constant UcrFrameParams& params [[buffer(0)]], constant UcrWavefrontFrame& wf [[buffer(22)]],
                               UCR_WF_FILM_ARGS, uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    UCR_WF_FILM_VIEW
    const uint32_t pixel = gid.y * params.width + gid.x;
    ucr_wf_film(params, film, pixel, wf.paths[pixel]);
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
kernel void ucr_cache_gradient_kernel(constant UcrCacheFrame& cache [[buffer(17)]],
                                      uint id [[thread_position_in_grid]])
{
    constexpr uint W = UCR_CACHE_WIDTH, R = W + 1u;
    device const UcrCacheSample& sample = cache.samples[min(id, cache.sampleCount - 1u)];
    const bool valid = id < cache.sampleCount && sample.valid > 0.0f;
    const float count = simd_sum(valid ? 1.0f : 0.0f);
    if (count == 0.0f)
        return;
    const float3 p(sample.position[0], sample.position[1], sample.position[2]);
    const float3 n(sample.normal[0], sample.normal[1], sample.normal[2]);
    const float3 v(sample.view[0], sample.view[1], sample.view[2]);
    const float3 eye(cache.eye[0], cache.eye[1], cache.eye[2]);
    float a[W], b[W], c[W], o[3];
    for (uint i = 0; i < W; ++i)
        a[i] = 0.0f;
    if (valid)
        ucr_cache_inputs(cache.parameters, p, n, v, sample.roughness, eye, a);
    device const float* w = cache.parameters + UCR_CACHE_GRID;
    device atomic_float* g = reinterpret_cast<device atomic_float*>(cache.gradients);
    device atomic_float* gw = g + UCR_CACHE_GRID;
    ucr_cache_layer(w, a, W, true, b);
    ucr_cache_layer(w + UCR_CACHE_LAYER, b, W, true, c);
    ucr_cache_layer(w + 2u * UCR_CACHE_LAYER, c, 3u, false, o);

    // Squared error relative to the answer itself, which is right on average.
    float d3[3], d2[W], d1[W];
    for (uint k = 0; k < 3u; ++k)
    {
        const float y = exp(clamp(o[k], -12.0f, 8.0f));
        const float e = (y - sample.light[k]) * y / ((y + 0.01f) * (y + 0.01f));
        d3[k] = valid ? clamp(e, -16.0f, 1.0f) : 0.0f;
    }
    for (uint i = 0; i < W; ++i)
    {
        float sum = 0.0f;
        for (uint k = 0; k < 3u; ++k)
            sum += w[2u * UCR_CACHE_LAYER + k * R + i] * d3[k];
        d2[i] = sum * (c[i] < 0.0f ? 0.01f : 1.0f);
    }
    for (uint i = 0; i < W; ++i)
    {
        float sum = 0.0f;
        for (uint k = 0; k < W; ++k)
            sum += w[UCR_CACHE_LAYER + k * R + i] * d2[k];
        d1[i] = sum * (b[i] < 0.0f ? 0.01f : 1.0f);
    }
    // The grid first: after the sums below, behind a return, the compiler left these additions out.
    if (valid)
        for (uint level = 0; level < UCR_CACHE_LEVELS; ++level)
        {
            uint32_t cells[8];
            float weights[8];
            ucr_cache_cells(p, eye, level, cells, weights);
            for (uint f = 0; f < UCR_CACHE_FEATURES; ++f)
            {
                float sum = 0.0f;
                for (uint k = 0; k < W; ++k)
                    sum += w[k * R + level * UCR_CACHE_FEATURES + f] * d1[k];
                for (uint k = 0; k < 8u; ++k)
                    atomic_fetch_add_explicit(g + cells[k] * UCR_CACHE_FEATURES + f, sum * weights[k], memory_order_relaxed);
            }
        }
    const bool first = simd_is_first();
    for (uint k = 0; k < 3u; ++k)
        for (uint i = 0; i < R; ++i)
        {
            const float sum = simd_sum(d3[k] * (i < W ? c[min(i, W - 1u)] : 1.0f));
            if (first)
                atomic_fetch_add_explicit(gw + 2u * UCR_CACHE_LAYER + k * R + i, sum, memory_order_relaxed);
        }
    for (uint k = 0; k < W; ++k)
        for (uint i = 0; i < R; ++i)
        {
            const float outer = simd_sum(d2[k] * (i < W ? b[min(i, W - 1u)] : 1.0f));
            const float inner = simd_sum(d1[k] * (i < W ? a[min(i, W - 1u)] : 1.0f));
            if (first)
            {
                atomic_fetch_add_explicit(gw + UCR_CACHE_LAYER + k * R + i, outer, memory_order_relaxed);
                atomic_fetch_add_explicit(gw + k * R + i, inner, memory_order_relaxed);
            }
        }
}

// One step of Adam for each parameter; cells no sample was near stay as they are.
kernel void ucr_cache_update_kernel(constant UcrCacheFrame& cache [[buffer(17)]],
                                    uint id [[thread_position_in_grid]])
{
    const float g = cache.gradients[id];
    if (id >= UCR_CACHE_PARAMETERS || g == 0.0f)
        return;
    cache.gradients[id] = 0.0f;
    if (!isfinite(g))
        return;
    const float m = mix(cache.moments[id * 2u], g, 0.1f), s = mix(cache.moments[id * 2u + 1u], g * g, 0.01f);
    cache.moments[id * 2u] = m;
    cache.moments[id * 2u + 1u] = s;
    const float t = float(cache.step + 1u);
    const float rate = id < UCR_CACHE_GRID ? cache.gridRate : cache.networkRate;
    cache.parameters[id] -= rate * (m / (1.0f - pow(0.9f, t))) / (sqrt(s / (1.0f - pow(0.99f, t))) + 1e-8f);
}
