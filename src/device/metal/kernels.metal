// Metal entry points. The work is in the shared kernel headers; these map threads to pixels,
// bind buffers and supply the Tracer. Buffer indices are the argument table's slots in
// metal_device.mm.
#include <metal_raytracing>

#include "kernel/compat/compat.h"
#include "kernel/film/adaptive.h"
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
struct UcrMetalTracer
{
    instance_acceleration_structure accel;
    bool empty;

    UcrHit intersect(float3 origin, float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL) thread
    {
        UcrHit hit;
        hit.hit = false;
        if (empty)
            return hit;
        intersector<triangle_data, instancing> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
        ray r(origin, direction, 0.0f, tMax);
        const auto result = isect.intersect(r, accel, mask);
        if (result.type == intersection_type::none)
            return hit;
        hit.hit = true;
        hit.t = result.distance;
        hit.u = result.triangle_barycentric_coord.x;
        hit.v = result.triangle_barycentric_coord.y;
        hit.instance = result.instance_id;
        hit.primitive = result.primitive_id;
        return hit;
    }

    bool occluded(float3 origin, float3 direction, float tMax, uint32_t mask) thread
    {
        if (empty)
            return false;
        intersector<triangle_data, instancing> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
        isect.accept_any_intersection(true);
        ray r(origin, direction, 0.0f, tMax);
        return isect.intersect(r, accel, mask).type != intersection_type::none;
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

kernel void ucr_path_trace_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                  device const UcrMeshGpu* meshes [[buffer(1)]],
                                  device const UcrInstanceGpu* instances [[buffer(2)]],
                                  device const UcrMaterialGpu* materials [[buffer(3)]],
                                  device const UcrLightGpu* lights [[buffer(4)]],
                                  instance_acceleration_structure accel [[buffer(5)]],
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
                                  uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;
    // A pixel adaptive sampling has stopped keeps its value.
    const uint32_t counted = params.sampleIndex == 0 ? 0u : pixelCount[pixel];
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
    tracer.accel = accel;
    tracer.empty = params.instanceCount == 0;

    float3 sum = float3(0.0f);
    float3 halfSum = float3(0.0f);
    float alpha = 0.0f;
    for (uint32_t s = 0; s < params.samplesPerPixel; ++s)
    {
        const uint32_t sample = params.sampleIndex + s;
        UcrRng rng = ucr_rng_init(gid.x, gid.y, sample, params.seed);
        // The first sample goes through the pixel centre, so depth and ids are stable.
        const bool first = sample == 0;
        float jx, jy;
        ucr_rng_next2(rng, jx, jy);
        if (first)
            jx = jy = 0.5f;
        float3 origin;
        float3 direction;
        ucr_camera_ray(params, float(gid.x) + jx, float(gid.y) + jy, origin, direction);

        UcrPrimaryAovs aovs;
        aovs.alpha = 0.0f;
        aovs.depth = 1.0f;
        aovs.primId = -1;
        aovs.instanceId = -1;
        aovs.elementId = -1;
        float3 l = ucr_path_trace(params, scene, tracer, textures, origin, direction, rng, first, aovs);
        // A sample that is not finite would ruin the pixel for good.
        if (!all(isfinite(l)))
            l = float3(0.0f);
        sum += l;
        if ((sample & 1u) != 0u)
            halfSum += 2.0f * l;
        alpha += aovs.alpha;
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

// Second pass: a pixel stops when its whole 3x3 neighbourhood is below the threshold; the
// pixels still sampling are counted.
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
    bool stop = true;
    for (int dy = -1; dy <= 1 && stop; ++dy)
        for (int dx = -1; dx <= 1 && stop; ++dx)
        {
            const int x = int(gid.x) + dx, y = int(gid.y) + dy;
            if (x >= 0 && y >= 0 && x < int(params.width) && y < int(params.height))
                stop = below[uint32_t(y) * params.width + uint32_t(x)] != 0;
        }
    if (stop)
        pixelCount[pixel] |= UCR_PIXEL_STOPPED;
    else
        atomic_fetch_add_explicit(active, 1u, memory_order_relaxed);
}
