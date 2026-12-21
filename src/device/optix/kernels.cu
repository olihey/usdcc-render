// The kernels as OptiX programs: the twin of device/metal/kernels.metal. One ray generation
// program runs the megakernel for a pixel; rays are optixTraverse on a hit object, which needs no
// hit or miss program, because the kernels read the surface themselves from the hit's indices.
#include <optix.h>

#include "device/optix/launch.h"

extern "C" {
__constant__ UcrOptixLaunch ucr_launch;
}

struct OptixTracer
{
    OptixTraversableHandle scene;
    float time;

    // Instance masks have 8 bits in OptiX; how the 32 of a link mask map to them is the device's
    // (device/optix), which is not written yet: until then every ray sees every instance.
    static OptixVisibilityMask visible(uint32_t)
    {
        return OptixVisibilityMask(255u);
    }

    UcrHit intersect(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL)
    {
        optixTraverse(scene, make_float3(origin.x, origin.y, origin.z),
                      make_float3(direction.x, direction.y, direction.z), 0.0f, tMax, time, visible(mask),
                      OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0u, 1u, 0u);
        UcrHit hit;
        hit.hit = optixHitObjectIsHit();
        hit.t = 0.0f;
        hit.u = 0.0f;
        hit.v = 0.0f;
        hit.instance = 0u;
        hit.primitive = 0u;
        if (hit.hit)
        {
            hit.t = optixHitObjectGetRayTmax();
            hit.instance = optixHitObjectGetInstanceIndex();
            hit.primitive = optixHitObjectGetPrimitiveIndex();
            if (optixGetPrimitiveType(optixHitObjectGetHitKind()) == OPTIX_PRIMITIVE_TYPE_TRIANGLE)
            {
                const float2 uv = optixHitObjectGetTriangleBarycentrics();
                hit.u = uv.x;
                hit.v = uv.y;
            }
            else
                hit.u = optixHitObjectGetCurveParameter();
        }
        return hit;
    }

    bool occluded(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
    {
        optixTraverse(scene, make_float3(origin.x, origin.y, origin.z),
                      make_float3(direction.x, direction.y, direction.z), 0.0f, tMax, time, visible(mask),
                      OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0u, 1u, 0u);
        return optixHitObjectIsHit();
    }
};

extern "C" __global__ void __raygen__ucr_film_pixel()
{
    const uint3 at = optixGetLaunchIndex();
    OptixTracer tracer{OptixTraversableHandle(ucr_launch.traversable), ucr_launch.frame.frameTime};
    UcrBufferTextures textures = ucr_launch.textures;
    UcrAovPixel aov;
    aov.frame = ucr_launch.gathering != 0u ? &ucr_launch.aovs : nullptr;
    aov.pixel = at.y * ucr_launch.frame.width + at.x;
    ucr_film_pixel(ucr_launch.frame, ucr_launch.scene, tracer, textures, aov, ucr_launch.film, at.x, at.y);
}

// OptiX wants a miss program in the table even when no ray calls one.
extern "C" __global__ void __miss__ucr_none() {}
