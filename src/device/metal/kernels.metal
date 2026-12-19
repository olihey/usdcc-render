// Metal entry points. The work is in the shared kernel headers; these map threads to pixels,
// bind buffers and supply the Tracer. Buffer indices are the argument table's slots in
// metal_device.mm.
#include <metal_raytracing>

#include "kernel/compat/compat.h"
#include "kernel/film/adaptive.h"
#include "kernel/film/aov.h"
#include "kernel/film/film_fill.h"
#include "kernel/integrator/path_trace.h"

using namespace metal::raytracing;

kernel void ucr_film_fill(constant UcrFilmFillParams& params [[buffer(0)]],
                          device float* color [[buffer(1)]],
                          device float* depth [[buffer(2)]],
                          device int32_t* primId [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]])
{
    ucr_film_fill_pixel(params, gid.x, gid.y, color, depth, primId);
}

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

// The scene's textures: UcrTextureGpu as MSL sees it, the handle being the texture itself.
struct UcrTextureMetal
{
    texture2d<float> texture;
    uint32_t flags;
    uint32_t udimFirst;
    uint32_t udimCount;
    uint32_t pad0;
};

ucr_device_fn float ucr_wrap(float x, uint32_t mode)
{
    if (mode == UCR_ADDRESS_PERIODIC)
        return x - floor(x);
    if (mode == UCR_ADDRESS_MIRROR)
    {
        const float t = x - 2.0f * floor(0.5f * x);
        return t > 1.0f ? 2.0f - t : t;
    }
    return clamp(x, 0.0f, 1.0f);
}

// Texture lookups with MaterialX's address modes. Without ray differentials yet, the finest
// level is sampled; the samples of a pixel filter it.
struct UcrMetalTextures
{
    device const UcrTextureMetal* table;
    uint32_t count;

    bool sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, thread float* out) thread
    {
        if (id >= count)
            return false;
        // A UDIM set: the tile under (u, v), sampled at the fraction, edges clamped.
        if ((table[id].flags & UCR_TEXTURE_UDIM) != 0u)
        {
            const float fu = floor(u), fv = floor(v);
            if (fu < 0.0f || fv < 0.0f || fu >= 10.0f)
                return false;
            const uint32_t tile = uint32_t(fu) + 10u * uint32_t(fv);
            if (tile >= table[id].udimCount)
                return false;
            id = table[id].udimFirst + tile;
            u -= fu;
            v -= fv;
            addrU = addrV = UCR_ADDRESS_CLAMP;
            if (id >= count)
                return false;
        }
        if ((table[id].flags & UCR_TEXTURE_LOADED) == 0u)
            return false;
        // Constant: the default value outside the image.
        if ((addrU == UCR_ADDRESS_CONSTANT && (u < 0.0f || u > 1.0f)) ||
            (addrV == UCR_ADDRESS_CONSTANT && (v < 0.0f || v > 1.0f)))
            return false;
        constexpr sampler repeat(filter::linear, address::repeat);
        constexpr sampler mirror(filter::linear, address::mirrored_repeat);
        constexpr sampler edge(filter::linear, address::clamp_to_edge);
        float4 c;
        if (addrU == addrV && addrU == UCR_ADDRESS_PERIODIC)
            c = table[id].texture.sample(repeat, float2(u, v), level(0.0f));
        else if (addrU == addrV && addrU == UCR_ADDRESS_MIRROR)
            c = table[id].texture.sample(mirror, float2(u, v), level(0.0f));
        else
            c = table[id].texture.sample(edge, float2(ucr_wrap(u, addrU), ucr_wrap(v, addrV)), level(0.0f));
        out[0] = c.x;
        out[1] = c.y;
        out[2] = c.z;
        out[3] = c.w;
        return true;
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
                                  device const UcrInstanceGpu* previousInstances [[buffer(26)]],
                                  constant UcrAovFrame& aovFrame [[buffer(27)]],
                                  device const float* motionKeys [[buffer(28)]],
                                  device const UcrVolumeGpu* volumes [[buffer(29)]],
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
                                  uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;
    // A pixel adaptive sampling has stopped keeps its value.
    const uint32_t counted = ucr_feature_interactive || params.sampleIndex == 0 ? 0u : pixelCount[pixel];
    if ((counted & UCR_PIXEL_STOPPED) != 0u)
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
    scene.time = tracer.time = params.frameTime;
    tracer.empty = params.instanceCount == 0;

    UcrAovPixel aov;
    aov.frame = &aovFrame;
    aov.pixel = pixel;

    if (ucr_feature_interactive)
    {
        UcrRng rng = ucr_rng_init(gid.x, gid.y, params.sampleIndex, params.seed);
        float unused0, unused1;
        ucr_rng_next2(rng, unused0, unused1);  // the film's jitter: keeps the dimensions the same
        float3 origin, direction;
        ucr_camera_ray(params, float(gid.x) + 0.5f + params.jitter[0], float(gid.y) + 0.5f + params.jitter[1],
                       params.frameTime, origin, direction);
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
        float3 l = ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, true, aovs, aov);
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

    float3 sum = float3(0.0f);
    float3 halfSum = float3(0.0f);
    float alpha = 0.0f;
    for (uint32_t s = 0; s < params.samplesPerPixel; ++s)
    {
        const uint32_t sample = params.sampleIndex + s;
        UcrRng rng = ucr_rng_init(gid.x + params.pixelOffsetX, gid.y + params.pixelOffsetY, sample, params.seed);
        // The first sample goes through the pixel centre, so depth and ids are stable.
        const bool first = sample == 0;
        if (ucr_feature_aovs && first)
            aov.clear();
        float jx, jy;
        ucr_rng_next2(rng, jx, jy);
        if (first)
            jx = jy = 0.5f;
        float3 origin;
        float3 direction;
        // That one also shows the frame's own moment.
        if (ucr_feature_motion || params.cameraKeys > 1u)
            scene.time = tracer.time = first ? params.frameTime : ucr_rng_time(rng);
        ucr_camera_ray(params, float(gid.x) + jx, float(gid.y) + jy, scene.time, origin, direction);

        UcrPrimaryAovs aovs;
        aovs.alpha = 0.0f;
        aovs.depth = 1.0f;
        aovs.primId = -1;
        aovs.instanceId = -1;
        aovs.elementId = -1;
        float3 l = ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, first, aovs, aov);
        // A sample that is not finite would ruin the pixel for good.
        if (!all(isfinite(l)))
            l = float3(0.0f);
        sum += l;
        if ((sample & 1u) != 0u)
            halfSum += 2.0f * l;
        alpha += aovs.alpha;
        if (ucr_feature_aovs)
            aov.endPath(aovs.alpha);
        if (first)
        {
            depth[pixel] = aovs.depth;
            primId[pixel] = aovs.primId;
            instanceId[pixel] = aovs.instanceId;
            elementId[pixel] = aovs.elementId;
        }
    }

    // The accumulator keeps alpha in w; each pixel is divided by its own sample count.
    const bool restart = params.sampleIndex == 0;
    const float4 total = (restart ? float4(0.0f) : accum[pixel]) + float4(sum, alpha);
    accum[pixel] = total;
    if (params.noiseThreshold > 0.0f)
        accumHalf[pixel] = (restart ? float4(0.0f) : accumHalf[pixel]) + float4(halfSum, 0.0f);
    const uint32_t samples = (counted & UCR_PIXEL_COUNT_MASK) + params.samplesPerPixel;
    pixelCount[pixel] = samples;
    color[pixel] = total / float(samples);
    if (params.debugView == UCR_DEBUG_VIEW_SAMPLE_COUNT)
        color[pixel] = float4(float3(float(samples) / float(max(params.maxSamples, 1u))), 1.0f);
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
    const uint32_t counted = pixelCount[pixel];
    const uint32_t samples = counted & UCR_PIXEL_COUNT_MASK;
    bool ok = (counted & UCR_PIXEL_STOPPED) != 0u;
    if (!ok && samples >= params.minSamples && (samples & 1u) == 0u)
        ok = ucr_adaptive_error(accum[pixel].xyz, accumHalf[pixel].xyz, float(samples)) <
             params.noiseThreshold;
    below[pixel] = ok ? 1 : 0;
}

// Second pass: a pixel stops when its neighbours are all below the threshold, whatever its own
// error (kernel/film/adaptive.h says why); the pixels still sampling are counted.
kernel void ucr_adaptive_stop_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                     device uint32_t* pixelCount [[buffer(16)]],
                                     device const uint8_t* below [[buffer(17)]],
                                     device atomic_uint* active [[buffer(18)]],
                                     uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;
    if ((pixelCount[pixel] & UCR_PIXEL_STOPPED) != 0u)
        return;
    // A film of one pixel has only its own to go by.
    bool stop = params.width * params.height > 1u || below[pixel] != 0;
    const int reach = UCR_ADAPTIVE_REACH;
    for (int dy = -reach; dy <= reach && stop; ++dy)
        for (int dx = -reach; dx <= reach && stop; ++dx)
        {
            const int x = int(gid.x) + dx, y = int(gid.y) + dy;
            if ((dx != 0 || dy != 0) && x >= 0 && y >= 0 && x < int(params.width) && y < int(params.height))
                stop = below[uint32_t(y) * params.width + uint32_t(x)] != 0;
        }
    if (stop)
        pixelCount[pixel] |= UCR_PIXEL_STOPPED;
    else
        atomic_fetch_add_explicit(active, 1u, memory_order_relaxed);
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
