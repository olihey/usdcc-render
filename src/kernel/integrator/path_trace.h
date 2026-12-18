// The path tracer, one pixel sample at a time (the megakernel driver of docs/ARCHITECTURE.md
// §7.1). Ray queries go through a Tracer that each backend supplies:
//
//   UcrHit tracer.intersect(ucr_float3 origin, ucr_float3 direction, float tMax)
//   bool tracer.occluded(ucr_float3 origin, ucr_float3 direction, float tMax)
#pragma once

#include "kernel/closure/preview_bsdf.h"
#include "kernel/compat/compat.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"
#include "kernel/util/random.h"

#define UCR_RAY_FAR 1e30f

struct UcrHit
{
    float t;
    float u;  // barycentric weight of the triangle's second vertex
    float v;  // and of its third
    uint32_t instance;
    uint32_t primitive;
    bool hit;
};

struct UcrSceneView
{
    ucr_global const UcrMeshGpu* meshes;
    ucr_global const UcrInstanceGpu* instances;
    ucr_global const UcrMaterialGpu* materials;
    ucr_global const UcrDistantLightGpu* distantLights;
};

// What the first hit of a pixel's sample writes besides colour.
struct UcrPrimaryAovs
{
    float alpha;  // 1 where the camera ray hit geometry
    float depth;  // clip-space depth mapped to [0, 1]; 1 where nothing is hit
    int32_t primId;
    int32_t instanceId;
    int32_t elementId;
};

struct UcrSurface
{
    ucr_float3 position;
    ucr_float3 geometricNormal;  // faces the incoming ray
    ucr_float3 shadingNormal;    // on the same side as the geometric normal
    uint32_t material;
};

ucr_device_fn ucr_float3 ucr_instance_point(UcrInstanceGpu inst, ucr_float3 p)
{
    return ucr_make_float3(
        inst.objectToWorld[0] * p.x + inst.objectToWorld[1] * p.y + inst.objectToWorld[2] * p.z + inst.objectToWorld[3],
        inst.objectToWorld[4] * p.x + inst.objectToWorld[5] * p.y + inst.objectToWorld[6] * p.z + inst.objectToWorld[7],
        inst.objectToWorld[8] * p.x + inst.objectToWorld[9] * p.y + inst.objectToWorld[10] * p.z + inst.objectToWorld[11]);
}

ucr_device_fn ucr_float3 ucr_instance_normal(UcrInstanceGpu inst, ucr_float3 n)
{
    return normalize(ucr_make_float3(
        inst.normalToWorld[0] * n.x + inst.normalToWorld[1] * n.y + inst.normalToWorld[2] * n.z,
        inst.normalToWorld[3] * n.x + inst.normalToWorld[4] * n.y + inst.normalToWorld[5] * n.z,
        inst.normalToWorld[6] * n.x + inst.normalToWorld[7] * n.y + inst.normalToWorld[8] * n.z));
}

ucr_device_fn UcrSurface ucr_surface_at(UcrSceneView scene, UcrHit hit, ucr_float3 direction)
{
    const UcrInstanceGpu inst = scene.instances[hit.instance];
    const UcrMeshGpu mesh = scene.meshes[inst.mesh];
    const uint32_t i0 = mesh.triangles[hit.primitive * 3 + 0];
    const uint32_t i1 = mesh.triangles[hit.primitive * 3 + 1];
    const uint32_t i2 = mesh.triangles[hit.primitive * 3 + 2];
    const ucr_float3 p0 = ucr_load_float3(mesh.positions, i0);
    const ucr_float3 p1 = ucr_load_float3(mesh.positions, i1);
    const ucr_float3 p2 = ucr_load_float3(mesh.positions, i2);
    const float w = 1.0f - hit.u - hit.v;

    UcrSurface s;
    s.position = ucr_instance_point(inst, p0 * w + p1 * hit.u + p2 * hit.v);
    s.geometricNormal = ucr_instance_normal(inst, cross(p1 - p0, p2 - p0));
    if (dot(s.geometricNormal, direction) > 0.0f)
        s.geometricNormal = -s.geometricNormal;

    s.shadingNormal = s.geometricNormal;
    if ((mesh.flags & UCR_MESH_HAS_NORMALS) != 0u)
    {
        const bool perCorner = (mesh.flags & UCR_MESH_NORMALS_PER_CORNER) != 0u;
        const uint32_t n0 = perCorner ? hit.primitive * 3 + 0 : i0;
        const uint32_t n1 = perCorner ? hit.primitive * 3 + 1 : i1;
        const uint32_t n2 = perCorner ? hit.primitive * 3 + 2 : i2;
        const ucr_float3 n = ucr_load_float3(mesh.normals, n0) * w +
                             ucr_load_float3(mesh.normals, n1) * hit.u +
                             ucr_load_float3(mesh.normals, n2) * hit.v;
        if (dot(n, n) > 1e-12f)
        {
            s.shadingNormal = ucr_instance_normal(inst, n);
            if (dot(s.shadingNormal, s.geometricNormal) < 0.0f)
                s.shadingNormal = -s.shadingNormal;
        }
    }
    s.material = inst.material;
    return s;
}

// Moves a ray origin off the surface, scaled to the position's magnitude.
ucr_device_fn ucr_float3 ucr_offset_origin(ucr_float3 p, ucr_float3 n)
{
    const float scale = max(max(fabs(p.x), fabs(p.y)), max(fabs(p.z), 1.0f));
    return p + n * (1e-4f * scale);
}

template <typename Tracer>
ucr_device_fn ucr_float3 ucr_path_trace(ucr_constant UcrFrameParams& params,
                                        UcrSceneView scene,
                                        ucr_private Tracer& tracer,
                                        ucr_float3 origin,
                                        ucr_float3 direction,
                                        ucr_private UcrRng& rng,
                                        bool writeAovs,
                                        ucr_private UcrPrimaryAovs& aovs)
{
    ucr_float3 radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ucr_float3 throughput = ucr_make_float3(1.0f, 1.0f, 1.0f);
    const ucr_float3 dome =
        ucr_make_float3(params.domeRadiance[0], params.domeRadiance[1], params.domeRadiance[2]);

    for (uint32_t bounce = 0; bounce <= params.maxBounces; ++bounce)
    {
        const UcrHit hit = tracer.intersect(origin, direction, UCR_RAY_FAR);
        if (!hit.hit)
        {
            if (bounce > 0 || (params.flags & UCR_FRAME_DOME_VISIBLE_TO_CAMERA) != 0u)
                radiance += throughput * dome;
            break;
        }
        if (bounce == 0)
            aovs.alpha = 1.0f;

        const UcrSurface surface = ucr_surface_at(scene, hit, direction);
        if (bounce == 0 && writeAovs)
        {
            float clipW = 1.0f;
            const ucr_float3 clip =
                ucr_transform_point_rows(params.worldToClip, surface.position, clipW);
            aovs.depth = clamp(0.5f * clip.z + 0.5f, 0.0f, 1.0f);
            const UcrInstanceGpu inst = scene.instances[hit.instance];
            aovs.primId = inst.primId;
            aovs.instanceId = inst.instanceId;
            aovs.elementId = scene.meshes[inst.mesh].faceIds[hit.primitive];
        }

        const UcrMaterialGpu material = scene.materials[surface.material];
        if (params.debugView != UCR_DEBUG_VIEW_NONE)
        {
            if (params.debugView == UCR_DEBUG_VIEW_SHADING_NORMAL)
                return surface.shadingNormal * 0.5f + ucr_make_float3(0.5f, 0.5f, 0.5f);
            if (params.debugView == UCR_DEBUG_VIEW_GEOMETRIC_NORMAL)
                return surface.geometricNormal * 0.5f + ucr_make_float3(0.5f, 0.5f, 0.5f);
            return ucr_make_float3(material.baseColor[0], material.baseColor[1], material.baseColor[2]);
        }
        radiance += throughput *
                    ucr_make_float3(material.emission[0], material.emission[1], material.emission[2]);
        if (bounce == params.maxBounces)
            break;

        // Where an interpolated normal faces away from the viewer (silhouettes of coarse
        // meshes) the geometric normal takes over, instead of the path ending black.
        UcrFrame frame = ucr_make_frame(surface.shadingNormal);
        ucr_float3 wo = ucr_to_local(frame, -direction);
        if (wo.z <= 1e-4f)
        {
            frame = ucr_make_frame(surface.geometricNormal);
            wo = ucr_to_local(frame, -direction);
            if (wo.z <= 0.0f)
                break;
        }
        const UcrPreviewBsdf bsdf = ucr_preview_bsdf_setup(material, wo.z);
        const ucr_float3 shadowOrigin = ucr_offset_origin(surface.position, surface.geometricNormal);

        // Next event estimation for distant lights, which BSDF sampling can never hit.
        for (uint32_t l = 0; l < params.distantLightCount; ++l)
        {
            const UcrDistantLightGpu light = scene.distantLights[l];
            const ucr_float3 toLight =
                ucr_make_float3(light.direction[0], light.direction[1], light.direction[2]);
            if (dot(toLight, surface.geometricNormal) <= 0.0f)
                continue;
            float pdf = 0.0f;
            const ucr_float3 f = ucr_preview_bsdf_eval(bsdf, wo, ucr_to_local(frame, toLight), pdf);
            if (ucr_luminance(f) <= 0.0f)
                continue;
            if (!tracer.occluded(shadowOrigin, toLight, UCR_RAY_FAR))
                radiance += throughput * f *
                            ucr_make_float3(light.irradiance[0], light.irradiance[1], light.irradiance[2]);
        }

        ucr_float3 wi;
        const float u0 = ucr_rng_next(rng);
        const float u1 = ucr_rng_next(rng);
        const float u2 = ucr_rng_next(rng);
        if (!ucr_preview_bsdf_sample(bsdf, wo, u0, u1, u2, wi))
            break;
        float pdf = 0.0f;
        const ucr_float3 f = ucr_preview_bsdf_eval(bsdf, wo, wi, pdf);
        if (pdf <= 0.0f)
            break;
        throughput *= f / pdf;

        // Russian roulette from the third bounce on.
        if (bounce >= 2)
        {
            const float survive = clamp(max(max(throughput.x, throughput.y), throughput.z), 0.05f, 1.0f);
            if (ucr_rng_next(rng) >= survive)
                break;
            throughput *= 1.0f / survive;
        }

        direction = ucr_to_world(frame, wi);
        if (dot(direction, surface.geometricNormal) <= 0.0f)
            break;
        origin = shadowOrigin;
    }
    return radiance;
}

// A camera ray through the film position (x + jx, y + jy), from the near to the far plane.
ucr_device_fn void ucr_camera_ray(ucr_constant UcrFrameParams& params,
                                  float px,
                                  float py,
                                  ucr_private ucr_float3& origin,
                                  ucr_private ucr_float3& direction)
{
    const float nx = px * params.ndcScale[0] + params.ndcOffset[0];
    const float ny = py * params.ndcScale[1] + params.ndcOffset[1];
    float w = 1.0f;
    const ucr_float3 nearPoint =
        ucr_transform_point_rows(params.clipToWorld, ucr_make_float3(nx, ny, -1.0f), w);
    const ucr_float3 farPoint =
        ucr_transform_point_rows(params.clipToWorld, ucr_make_float3(nx, ny, 1.0f), w);
    origin = nearPoint;
    direction = normalize(farPoint - nearPoint);
}
