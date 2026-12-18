// Metal entry points. The work is in the shared kernel headers; these map threads to pixels,
// bind buffers and supply the Tracer. Buffer indices are the argument table's slots in
// metal_device.mm.
#include <metal_raytracing>

#include "kernel/compat/compat.h"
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

    UcrHit intersect(float3 origin, float3 direction, float tMax) thread
    {
        UcrHit hit;
        hit.hit = false;
        if (empty)
            return hit;
        intersector<triangle_data, instancing> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
        ray r(origin, direction, 0.0f, tMax);
        const auto result = isect.intersect(r, accel);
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

    bool occluded(float3 origin, float3 direction, float tMax) thread
    {
        if (empty)
            return false;
        intersector<triangle_data, instancing> isect;
        isect.assume_geometry_type(geometry_type::triangle);
        isect.force_opacity(forced_opacity::opaque);
        isect.accept_any_intersection(true);
        ray r(origin, direction, 0.0f, tMax);
        return isect.intersect(r, accel).type != intersection_type::none;
    }
};

kernel void ucr_path_trace_kernel(constant UcrFrameParams& params [[buffer(0)]],
                                  device const UcrMeshGpu* meshes [[buffer(1)]],
                                  device const UcrInstanceGpu* instances [[buffer(2)]],
                                  device const UcrMaterialGpu* materials [[buffer(3)]],
                                  device const UcrDistantLightGpu* distantLights [[buffer(4)]],
                                  instance_acceleration_structure accel [[buffer(5)]],
                                  device float4* accum [[buffer(6)]],
                                  device float4* color [[buffer(7)]],
                                  device float* depth [[buffer(8)]],
                                  device int32_t* primId [[buffer(9)]],
                                  device int32_t* instanceId [[buffer(10)]],
                                  device int32_t* elementId [[buffer(11)]],
                                  uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.width || gid.y >= params.height)
        return;
    const uint32_t pixel = gid.y * params.width + gid.x;

    UcrSceneView scene;
    scene.meshes = meshes;
    scene.instances = instances;
    scene.materials = materials;
    scene.distantLights = distantLights;

    UcrMetalTracer tracer;
    tracer.accel = accel;
    tracer.empty = params.instanceCount == 0;

    float3 sum = float3(0.0f);
    float alpha = 0.0f;
    for (uint32_t s = 0; s < params.samplesPerPixel; ++s)
    {
        const uint32_t sample = params.sampleIndex + s;
        UcrRng rng = ucr_rng_init(pixel, sample);
        // The first sample goes through the pixel centre, so depth and ids are stable.
        const bool first = sample == 0;
        const float jx = first ? 0.5f : ucr_rng_next(rng);
        const float jy = first ? 0.5f : ucr_rng_next(rng);
        float3 origin;
        float3 direction;
        ucr_camera_ray(params, float(gid.x) + jx, float(gid.y) + jy, origin, direction);

        UcrPrimaryAovs aovs;
        aovs.alpha = 0.0f;
        aovs.depth = 1.0f;
        aovs.primId = -1;
        aovs.instanceId = -1;
        aovs.elementId = -1;
        float3 l = ucr_path_trace(params, scene, tracer, origin, direction, rng, first, aovs);
        // A sample that is not finite would ruin the pixel for good.
        if (!all(isfinite(l)))
            l = float3(0.0f);
        sum += l;
        alpha += aovs.alpha;
        if (first)
        {
            depth[pixel] = aovs.depth;
            primId[pixel] = aovs.primId;
            instanceId[pixel] = aovs.instanceId;
            elementId[pixel] = aovs.elementId;
        }
    }

    // Every pixel has the same number of samples, so the accumulator keeps alpha in w.
    const float4 total = (params.sampleIndex == 0 ? float4(0.0f) : accum[pixel]) + float4(sum, alpha);
    accum[pixel] = total;
    const float samples = float(params.sampleIndex + params.samplesPerPixel);
    color[pixel] = total / samples;
}
