// The kernels as OptiX programs: the twin of device/metal/kernels.metal. One ray generation
// program runs the megakernel for a pixel; rays are optixTraverse on a hit object, which needs no
// closest-hit or miss program, because the kernels read the surface themselves from the hit's
// indices. The plain kernels of a frame (guiding, adaptive sampling, re-weighting) are ray
// generation programs too, launched on their own.
#include <optix.h>

#include "device/optix/launch.h"
#include "kernel/film/film.h"

extern "C" {
__constant__ UcrOptixLaunch ucr_launch;
}

// OptiX 9.1 reads these two from a hit object with an asm statement that is not volatile and has
// no inputs, which lets the compiler take one value for every traversal of a path or move the read
// ahead of the traversal (faceted normals, surfaces in the wrong place); its other hit object
// getters are volatile, and so are these.
__forceinline__ __device__ float2 ucr_hit_barycentrics()
{
    float b1, b2;
    asm volatile("call (%0, %1), _optix_hitobject_get_triangle_barycentrics, ();" : "=f"(b1), "=f"(b2) :);
    return make_float2(b1, b2);
}

__forceinline__ __device__ float ucr_hit_curve_parameter()
{
    float u;
    asm volatile("call (%0), _optix_hitobject_get_curve_parameter, ();" : "=f"(u) :);
    return u;
}

struct OptixTracer
{
    OptixTraversableHandle scene;
    OptixTraversableHandle solids;  // the points and curves a ray can start inside (optix_accel.h)
    float time;

    UcrHit intersect(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL)
    {
        traverse(scene, origin, direction, tMax, mask, 0u);
        UcrHit hit = read();
        // OptiX's points and curves report no hit to a ray that starts inside one, Embree's do: the
        // wall it leaves through, which a ray coming the other way enters.
        float far;
        if (solids && searchFrom(origin, direction, hit.hit ? hit.t : tMax, &far))
        {
            traverse(solids, origin + direction * far, -direction, far, mask, 0u);
            if (optixHitObjectIsHit())
            {
                const float t = ucr_max(far - optixHitObjectGetRayTmax(), 0.0f);
                // Not the wall the first search found, seen from the other side.
                if (!hit.hit || t < hit.t * 0.99999f)
                {
                    hit = read();
                    hit.t = t;
                }
            }
        }
        return hit;
    }

    bool occluded(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
    {
        traverse(scene, origin, direction, tMax, mask, OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT);
        if (optixHitObjectIsHit())
            return true;
        float far;
        if (!solids || !searchFrom(origin, direction, tMax, &far))
            return false;
        traverse(solids, origin + direction * far, -direction, far, mask, OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT);
        return optixHitObjectIsHit();
    }

private:
    // Where a backward search for walls before end starts: no further than a ray that starts inside
    // one of the solids goes before it leaves it, nor than where it leaves the sphere around them.
    // False when the ray starts outside that sphere.
    static bool searchFrom(ucr_float3 origin, ucr_float3 direction, float end, float* far)
    {
        const float* bounds = ucr_launch.solidBounds;
        const ucr_float3 oc = origin - ucr_float3(bounds[0], bounds[1], bounds[2]);
        const float a = dot(direction, direction);
        const float b = dot(oc, direction);
        const float c = dot(oc, oc) - bounds[3] * bounds[3];
        // A ray from outside the sphere starts inside none of them.
        const float disc = b * b - a * c;
        if (c > 0.0f || disc <= 0.0f || a <= 0.0f)
            return false;
        const float leave = (-b + sqrtf(disc)) / a;
        *far = ucr_min(ucr_min(end, ucr_launch.solidReach), leave);
        return *far > 0.0f;
    }

    static UcrHit read()
    {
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
            // The instance's place in the kernels' table: some have no geometry and are not in
            // the acceleration structure.
            hit.instance = optixHitObjectGetInstanceId();
            hit.primitive = optixHitObjectGetPrimitiveIndex();
            const OptixPrimitiveType type = optixGetPrimitiveType(optixHitObjectGetHitKind());
            if (type == OPTIX_PRIMITIVE_TYPE_TRIANGLE)
            {
                const float2 uv = ucr_hit_barycentrics();
                hit.u = uv.x;
                hit.v = uv.y;
            }
            // Points are spheres, read where they are as Embree's are.
            else if (type == OPTIX_PRIMITIVE_TYPE_SPHERE)
                hit.u = 0.5f;
            else
                hit.u = ucr_min(ucr_max(ucr_hit_curve_parameter(), 0.0f), 1.0f);
        }
        return hit;
    }

    void traverse(OptixTraversableHandle handle, ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask,
                  uint32_t flags)
    {
        uint32_t visible = 255u;
        uint32_t payload = mask;
        if (mask != UCR_LINK_ALL && ucr_launch.linkAnyHit != 0u)
            flags |= OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
        else
        {
            flags |= OPTIX_RAY_FLAG_DISABLE_ANYHIT;
            if (mask != UCR_LINK_ALL)
            {
                visible = 0u;
                for (uint32_t bits = mask; bits != 0u; bits &= bits - 1u)
                    visible |= ucr_launch.linkVisibility[__ffs(int(bits)) - 1];
            }
        }
        optixTraverse(handle, make_float3(origin.x, origin.y, origin.z), make_float3(direction.x, direction.y, direction.z),
                      0.0f, tMax, time, OptixVisibilityMask(visible), flags, 0u, 1u, 0u, payload);
    }
};

extern "C" __global__ void __raygen__ucr_film_pixel()
{
    const uint3 at = optixGetLaunchIndex();
    OptixTracer tracer{OptixTraversableHandle(ucr_launch.traversable), OptixTraversableHandle(ucr_launch.solids),
                       ucr_launch.frame.frameTime};
    UcrBufferTextures textures = ucr_launch.textures;
    UcrAovPixel aov;
    aov.frame = ucr_launch.gathering != 0u ? &ucr_launch.aovs : nullptr;
    aov.pixel = at.y * ucr_launch.frame.width + at.x;
    ucr_film_pixel(ucr_launch.frame, ucr_launch.scene, tracer, textures, aov, ucr_launch.film, at.x, at.y);
}

// Path guiding (kernel/integrator/guiding.h): the grid emptied when the image starts again,
// one thread per cell.
extern "C" __global__ void __raygen__ucr_guide_clear()
{
    const uint32_t cell = optixGetLaunchIndex().x;
    const UcrGuideView guide = ucr_launch.scene.guide;
    guide.keys[cell] = 0u;
    guide.counts[cell * 2u] = 0.0f;
    guide.counts[cell * 2u + 1u] = 0.0f;
    for (uint32_t i = 0; i < UCR_GUIDE_STATS; ++i)
        guide.train[cell * UCR_GUIDE_STATS + i] = 0.0f;
    ucr_guide_reset(const_cast<float*>(guide.model), cell);
}

// And every cell's model refitted to what the paths so far brought back.
extern "C" __global__ void __raygen__ucr_guide_build()
{
    const UcrGuideView guide = ucr_launch.scene.guide;
    ucr_guide_build(guide.keys, guide.train, guide.counts, const_cast<float*>(guide.model), optixGetLaunchIndex().x);
}

// Firefly re-weighting of the film's colour (kernel/film/film.h).
extern "C" __global__ void __raygen__ucr_reweight()
{
    const uint3 at = optixGetLaunchIndex();
    const UcrFilm film = ucr_launch.film;
    ucr_reweight_pixel(ucr_launch.frame, film.accum, film.pixelCount, film.cascades, film.color, at.x, at.y);
}

// Adaptive sampling, first pass: whether each pixel's own error is below the threshold.
extern "C" __global__ void __raygen__ucr_adaptive_error()
{
    const uint3 at = optixGetLaunchIndex();
    const uint32_t pixel = at.y * ucr_launch.frame.width + at.x;
    const UcrFilm film = ucr_launch.film;
    ucr_launch.below[pixel] =
        ucr_pixel_below(ucr_launch.frame, film.accum[pixel], film.accumHalf[pixel], film.pixelCount[pixel]) ? 1 : 0;
}

// Second pass: a pixel stops when its neighbours are all below the threshold (kernel/film/adaptive.h
// says why); the ones that go on are counted.
extern "C" __global__ void __raygen__ucr_adaptive_stop()
{
    const uint3 at = optixGetLaunchIndex();
    const uint32_t pixel = at.y * ucr_launch.frame.width + at.x;
    uint32_t* count = ucr_launch.film.pixelCount + pixel;
    if ((*count & UCR_PIXEL_STOPPED) != 0u)
        return;
    if (ucr_pixel_stops(ucr_launch.frame, ucr_launch.below, at.x, at.y))
        *count |= UCR_PIXEL_STOPPED;
    else
        atomicAdd(ucr_launch.active, 1u);
}

// Light linking where the scene's link masks do not fit in OptiX's 8 bits of instance mask: rays
// with a mask see only the instances whose linkMask shares a bit with it.
extern "C" __global__ void __anyhit__ucr_link()
{
    if ((ucr_launch.scene.instances[optixGetInstanceId()].linkMask & optixGetPayload_0()) == 0u)
        optixIgnoreIntersection();
}

// OptiX wants a miss program in the table even when no ray calls one.
extern "C" __global__ void __miss__ucr_none() {}
