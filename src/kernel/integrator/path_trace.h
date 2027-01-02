// The path tracer, one pixel sample at a time (the megakernel driver of docs/ARCHITECTURE.md
// §7.1). Every surface is an OpenPBR surface whose inputs its material's program computes
// (§8). Backends supply ray queries and texture lookups:
//
//   UcrHit tracer.intersect(ucr_float3 origin, ucr_float3 direction, float tMax[, uint32_t mask])
//   bool tracer.occluded(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
// where mask selects the instances whose linkMask shares a bit with it. Both look at the scene as it
// is at the time of the path (UcrSceneView::time).
//   bool textures.sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
//                        float out[4])
#pragma once

#include "kernel/closure/bsdf.h"
#include "kernel/closure/chiang_hair.h"
#include "kernel/closure/openpbr.h"
#include "kernel/closure/wavelength.h"
#include "kernel/compat/compat.h"
#include "kernel/film/aov.h"
#include "kernel/film/film_types.h"
#include "kernel/integrator/cache.h"
#include "kernel/integrator/guiding.h"
#include "kernel/integrator/reuse.h"
#include "kernel/integrator/scene_view.h"
#include "kernel/light/dome.h"
#include "kernel/light/light.h"
#include "kernel/light/light_tree.h"
#include "kernel/material/material_eval.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/bench.h"
#include "kernel/util/math.h"
#include "kernel/util/random.h"

// Whether a path can meet something inside a material (UCR_FEATURE_MEDIUM), and whether the frame may
// be one of the debug views.
#ifndef ucr_feature_medium
#define ucr_feature_medium true
#endif
#ifndef ucr_feature_debug_views
#define ucr_feature_debug_views true
#endif
// Whether some material is hair: what a kernel for one scene knows (kernel/material/material_types.h),
// others have it.
#ifndef ucr_feature_hair
#define ucr_feature_hair true
#endif
// Whether some materials are composites.
#ifndef ucr_feature_composites
#define ucr_feature_composites true
#endif
// Whether there may be a choice between lights (UCR_FRAME_LIGHT_CHOICE).
#ifndef ucr_feature_light_choice
#define ucr_feature_light_choice true
#endif
// Whether something is hidden from the camera or matte (a render pass's cameraVisibility and matte).
#ifndef ucr_feature_camera_visibility
#define ucr_feature_camera_visibility true
#endif
// And whether some program reads a texture, which is all that rays' differentials are for.
#ifndef ucr_feature_footprints
#define ucr_feature_footprints ucr_feature_material_code
#endif

#define UCR_RAY_FAR 1e30f
// Cut-out surfaces a path may pass through without counting a bounce.
#define UCR_MAX_PASS_THROUGH 64u

struct UcrHit
{
    float t;
    float u;  // barycentric weight of the triangle's second vertex; how far along a curve's segment
    float v;  // and of its third; 0 on a curve
    uint32_t instance;
    uint32_t primitive;
    bool hit;
};

// The variant for interactive frames (material_types.h). The backends without pipeline variants
// look at the frame, and at whether the scene has reservoirs or a cache (reuse.h, cache.h).
#if defined(__METAL_VERSION__)
constant bool ucr_feature_interactive_fc [[function_constant(9)]];
constant bool ucr_feature_interactive =
    is_function_constant_defined(ucr_feature_interactive_fc) ? ucr_feature_interactive_fc : false;
// And the one for scenes with curves or points.
constant bool ucr_feature_curves_fc [[function_constant(11)]];
constant bool ucr_feature_curves = is_function_constant_defined(ucr_feature_curves_fc) ? ucr_feature_curves_fc : true;
// And the one for scenes that move while the shutter is open.
constant bool ucr_feature_motion_fc [[function_constant(12)]];
constant bool ucr_feature_motion = is_function_constant_defined(ucr_feature_motion_fc) ? ucr_feature_motion_fc : false;
// And the one for scenes whose materials have programs.
constant bool ucr_feature_material_code_fc [[function_constant(18)]];
constant bool ucr_feature_material_code =
    is_function_constant_defined(ucr_feature_material_code_fc) ? ucr_feature_material_code_fc : true;
#else
#ifndef ucr_feature_interactive
#define ucr_feature_interactive ((params.flags & UCR_FRAME_INTERACTIVE) != 0u)
#endif
#ifndef ucr_feature_curves
#define ucr_feature_curves true
#endif
#ifndef ucr_feature_motion
#define ucr_feature_motion true
#endif
#ifndef ucr_feature_material_code
#define ucr_feature_material_code true
#endif
#endif

// What the first hit of a pixel's sample writes besides colour.
struct UcrPrimaryAovs
{
    float alpha;  // 1 where the camera ray hit geometry or sees a dome
    // Where the deep bounces have a dispatch of their own (survivors.h): whether the path may be
    // left for the second dispatch, and whether it was, in which case what ucr_path_trace returns
    // is not the sample.
    bool mayGather;
    bool gathered;
    // Depth and ids go to the film, at pixel, where the camera ray hits (ucr_write_first_hit): kept until the
    // path ends, every sample of a GPU would carry them through all its bounces, and one writes them.
    // Without a film they are left here.
    ucr_private const UcrFilm* film;
    uint32_t pixel;
    float depth;  // clip-space depth mapped to [0, 1]; 1 where nothing is hit
    int32_t primId;
    int32_t instanceId;
    int32_t elementId;

    // Guides of the denoised upscaler, written by interactive frames; AOVs take some of them.
    ucr_float3 position;  // where the camera ray hit, or far along it
    ucr_float3 objectPosition;
    uint32_t instance;  // UCR_NO_EMITTER where nothing is hit
    ucr_float3 normal;
    ucr_float3 diffuseAlbedo;
    ucr_float3 specularAlbedo;
    float roughness;
    float specularHitDistance;  // how far what the first surface reflects is; 0 if it scatters
    float noiseFree;  // 1 where one sample shows all there is: the dome, surfaces that only glow
    // What a mirror shows takes the place of its own guides, but for its glow (ucr_mirror_guides).
    bool mirror;    // the first surface is one, and what it shows is not known yet
    bool mirrored;  // it is known, and this is where:
    uint32_t mirroredInstance;
    ucr_float3 mirrorNormal, mirroredPosition, mirroredObjectPosition;
};

// Depth and ids of what the camera sees.
ucr_device_fn void ucr_write_first_hit(ucr_private UcrPrimaryAovs& aovs, float depth, int32_t primId,
                                       int32_t instanceId, int32_t elementId)
{
    if (aovs.film)
    {
        aovs.film->depth[aovs.pixel] = depth;
        aovs.film->primId[aovs.pixel] = primId;
        aovs.film->instanceId[aovs.pixel] = instanceId;
        aovs.film->elementId[aovs.pixel] = elementId;
        return;
    }
    aovs.depth = depth;
    aovs.primId = primId;
    aovs.instanceId = instanceId;
    aovs.elementId = elementId;
}

// The share of white light from everywhere a GGX lobe of normal reflectance f0 sends to the
// viewer (Karis' fit, "Physically Based Shading on Mobile").
ucr_device_fn ucr_float3 ucr_specular_albedo(ucr_float3 f0, float roughness, float cosine)
{
    const float rx = 1.0f - roughness, ry = 0.0425f - 0.0275f * roughness;
    const float rz = 1.04f - 0.572f * roughness, rw = 0.022f * roughness - 0.04f;
    const float a = min(rx * rx, exp2(-9.28f * cosine)) * rx + ry;
    const float white = 1.04f * a + rw;
    return f0 * (rz - 1.04f * a) + ucr_make_float3(white, white, white);
}

struct UcrRayDiff
{
    ucr_float3 dOdx;
    ucr_float3 dDdx;
    ucr_float3 dOdy;
    ucr_float3 dDdy;
    bool valid;
};

ucr_device_fn UcrRayDiff ucr_make_empty_ray_diff()
{
    UcrRayDiff d;
    d.dOdx = d.dDdx = d.dOdy = d.dDdy = ucr_make_float3(0.0f, 0.0f, 0.0f);
    d.valid = false;
    return d;
}

struct UcrSurface
{
    ucr_float3 position;
    ucr_float3 objectPosition;
    ucr_float3 geometricNormal;  // faces the incoming ray
    ucr_float3 shadingNormal;    // on the same side as the geometric normal
    ucr_float3 objectNormal;     // interpolated, as authored
    ucr_float3 tangent;          // world space, along increasing s of "st"
    ucr_float3 bitangent;        // along increasing t
    ucr_float2 dStDx;            // texture-coordinate differentials for mipmapping
    ucr_float2 dStDy;
    float curveRadius;           // world-space fiber radius on round curves, 0 on meshes/spheres
    bool frontFacing;            // the ray hit the side the geometric normal points to
    uint32_t material;
    uint32_t mesh;
    uint32_t instance;
    uint32_t primitive;
    uint32_t i0, i1, i2;         // vertex indices
    float u, v;
};

ucr_device_fn ucr_float3 ucr_instance_point(ucr_in(UcrInstanceGpu) inst, ucr_float3 p)
{
    return ucr_make_float3(
        inst.objectToWorld[0] * p.x + inst.objectToWorld[1] * p.y + inst.objectToWorld[2] * p.z + inst.objectToWorld[3],
        inst.objectToWorld[4] * p.x + inst.objectToWorld[5] * p.y + inst.objectToWorld[6] * p.z + inst.objectToWorld[7],
        inst.objectToWorld[8] * p.x + inst.objectToWorld[9] * p.y + inst.objectToWorld[10] * p.z + inst.objectToWorld[11]);
}

ucr_device_fn ucr_float3 ucr_instance_vector(ucr_in(UcrInstanceGpu) inst, ucr_float3 d)
{
    return ucr_make_float3(
        inst.objectToWorld[0] * d.x + inst.objectToWorld[1] * d.y + inst.objectToWorld[2] * d.z,
        inst.objectToWorld[4] * d.x + inst.objectToWorld[5] * d.y + inst.objectToWorld[6] * d.z,
        inst.objectToWorld[8] * d.x + inst.objectToWorld[9] * d.y + inst.objectToWorld[10] * d.z);
}

ucr_device_fn ucr_float3 ucr_instance_normal(ucr_in(UcrInstanceGpu) inst, ucr_float3 n)
{
    return normalize(ucr_make_float3(
        inst.normalToWorld[0] * n.x + inst.normalToWorld[1] * n.y + inst.normalToWorld[2] * n.z,
        inst.normalToWorld[3] * n.x + inst.normalToWorld[4] * n.y + inst.normalToWorld[5] * n.z,
        inst.normalToWorld[6] * n.x + inst.normalToWorld[7] * n.y + inst.normalToWorld[8] * n.z));
}

// The key before a time of the shutter, and how far it is on the way to the next one.
ucr_device_fn uint32_t ucr_motion_key(uint32_t keys, float time, ucr_private float& f)
{
    const float x = clamp(time, 0.0f, 1.0f) * float(keys - 1u);
    const uint32_t k = min(uint32_t(x), keys - 2u);
    f = x - float(k);
    return k;
}

// Puts an instance where it is at the time of the path. Between keys its matrix is interpolated, as the
// ray tracer does it. Only for those that move: a function that returned any instance would have the
// compiler copy all of every one hit, 7% of the time of a scene that stands still.
ucr_device_fn void ucr_move_instance(ucr_in(UcrSceneView) scene, ucr_private UcrInstanceGpu& inst)
{
    float f;
    const uint32_t k = ucr_motion_key(inst.motionKeys, scene.time, f);
    ucr_global const float* a = scene.motion + (inst.motionOffset + k) * 12u;
    for (uint32_t c = 0; c < 4u; ++c)
        for (uint32_t r = 0; r < 3u; ++r)
            inst.objectToWorld[r * 4u + c] = a[c * 3u + r] * (1.0f - f) + a[12u + c * 3u + r] * f;
    const ucr_private float* m = inst.objectToWorld;
    const ucr_float3 r0 = ucr_make_float3(m[0], m[1], m[2]), r1 = ucr_make_float3(m[4], m[5], m[6]),
                     r2 = ucr_make_float3(m[8], m[9], m[10]);
    const ucr_float3 c0 = cross(r1, r2), c1 = cross(r2, r0), c2 = cross(r0, r1);
    const float det = dot(r0, c0);
    const float inv = det != 0.0f ? 1.0f / det : 0.0f;
    const ucr_float3 rows[3] = {c0 * inv, c1 * inv, c2 * inv};
    for (uint32_t r = 0; r < 3u; ++r)
    {
        inst.normalToWorld[r * 3u + 0u] = rows[r].x;
        inst.normalToWorld[r * 3u + 1u] = rows[r].y;
        inst.normalToWorld[r * 3u + 2u] = rows[r].z;
    }
}

// Positions or normals of a mesh, count of them a key, at the time of the path.
ucr_device_fn ucr_float3 ucr_load_moving(ucr_in(UcrSceneView) scene, ucr_in(UcrMeshGpu) mesh,
                                         ucr_global const float* values, uint32_t count, uint32_t index)
{
    if (!ucr_feature_motion || mesh.keys < 2u)
        return ucr_load_float3(values, index);
    float f;
    index += ucr_motion_key(mesh.keys, scene.time, f) * count;
    return ucr_load_float3(values, index) * (1.0f - f) + ucr_load_float3(values, index + count) * f;
}

// Reads one value of a primvar at a corner of a triangle.
ucr_device_fn void ucr_primvar_corner(ucr_in(UcrPrimvarGpu) pv, uint32_t primitive, uint32_t corner,
                                      uint32_t vertexIndex, ucr_private float* out)
{
    uint32_t index = 0;
    if (pv.interpolation == UCR_PRIMVAR_UNIFORM)
        index = primitive;
    else if (pv.interpolation == UCR_PRIMVAR_VERTEX)
        index = vertexIndex;
    else if (pv.interpolation == UCR_PRIMVAR_CORNER)
        index = primitive * 3 + corner;
    for (uint32_t k = 0; k < 4; ++k)
        out[k] = k < pv.width ? pv.data[index * pv.width + k] : 0.0f;
}

// Finds a primvar of the mesh by name id; -1 when the mesh has none of that name.
ucr_device_fn int ucr_find_primvar(ucr_in(UcrMeshGpu) mesh, uint32_t name)
{
    for (uint32_t p = 0; p < mesh.primvarCount; ++p)
        if (mesh.primvars[p].name == name)
            return int(p);
    return -1;
}

// The primvar interpolated at the hit. Elements the primvar does not have stay as they are in
// out (the fallback).
ucr_device_fn bool ucr_primvar_at(ucr_in(UcrMeshGpu) mesh, uint32_t name, uint32_t primitive,
                                  uint32_t i0, uint32_t i1, uint32_t i2, float u, float v,
                                  ucr_private float* out)
{
    const int p = ucr_find_primvar(mesh, name);
    if (p < 0)
        return false;
    const UcrPrimvarGpu pv = mesh.primvars[p];
    float a[4], b[4], c[4];
    ucr_primvar_corner(pv, primitive, 0, i0, a);
    ucr_primvar_corner(pv, primitive, 1, i1, b);
    ucr_primvar_corner(pv, primitive, 2, i2, c);
    const float w = 1.0f - u - v;
    // Not up to the width: arrays read at places only known at run time are kept in memory by the OptiX
    // kernels, not in registers (tests/kernel_stack_test.cpp).
    for (uint32_t k = 0; k < 4u; ++k)
        if (k < pv.width)
            out[k] = a[k] * w + b[k] * u + c[k] * v;
    return true;
}

// The surface of a round curve or a sphere where the ray hit it.
ucr_device_fn UcrSurface ucr_curve_surface_at(ucr_in(UcrSceneView) scene, ucr_in(UcrInstanceGpu) inst,
                                              ucr_in(UcrMeshGpu) mesh, UcrHit hit,
                                              ucr_float3 origin, ucr_float3 direction)
{
    UcrSurface s;
    s.mesh = inst.mesh;
    s.instance = hit.instance;
    s.primitive = hit.primitive;
    s.i0 = mesh.triangles[hit.primitive * 3 + 0];
    s.i1 = s.i2 = mesh.triangles[hit.primitive * 3 + 1];
    s.u = hit.u;
    s.v = 0.0f;
    s.material = inst.material;
    s.position = origin + direction * hit.t;
    const ucr_float3 world = s.position - ucr_make_float3(inst.objectToWorld[3], inst.objectToWorld[7], inst.objectToWorld[11]);
    const ucr_private float* m = inst.normalToWorld;  // its transpose takes points back
    s.objectPosition = ucr_make_float3(m[0] * world.x + m[3] * world.y + m[6] * world.z,
                                       m[1] * world.x + m[4] * world.y + m[7] * world.z,
                                       m[2] * world.x + m[5] * world.y + m[8] * world.z);

    ucr_float3 p[4];
    float r[4];
    const uint32_t first = mesh.segments[hit.primitive] * 4;
    const bool straight = (mesh.flags & UCR_MESH_STRAIGHT) != 0u;
    const bool moves = ucr_feature_motion && mesh.keys > 1u;
    float f = 0.0f;
    const uint32_t key = moves ? ucr_motion_key(mesh.keys, scene.time, f) * mesh.keyControls * 4u : 0u;
    for (uint32_t k = 0; k < 4; ++k)
    {
        ucr_global const float* c = mesh.controls + key + first + (straight ? k / 3 : k) * 4;
        p[k] = ucr_make_float3(c[0], c[1], c[2]);
        r[k] = c[3];
        if (moves)
        {
            c += mesh.keyControls * 4u;
            p[k] = p[k] * (1.0f - f) + ucr_make_float3(c[0], c[1], c[2]) * f;
            r[k] = r[k] * (1.0f - f) + c[3] * f;
        }
    }
    if (straight)
    {
        p[1] = p[0] + (p[3] - p[0]) / 3.0f;
        p[2] = p[0] + (p[3] - p[0]) * (2.0f / 3.0f);
        r[1] = r[0] + (r[3] - r[0]) / 3.0f;
        r[2] = r[0] + (r[3] - r[0]) * (2.0f / 3.0f);
    }
    ucr_float3 along;  // in object space
    float curveRad = 0.0f;
    if ((mesh.flags & UCR_MESH_SPHERES) != 0u)
    {
        s.objectNormal = s.objectPosition - (p[0] + p[3]) * 0.5f;
        along = ucr_make_float3(-s.objectNormal.y, s.objectNormal.x, 0.0f);
    }
    else
    {
        // Between control points 0-1, 1-2, 2-3 and so on (de Casteljau), for the second derivative too.
        const float t = hit.u, q = 1.0f - t;
        const ucr_float3 a = p[0] * q + p[1] * t, b = p[1] * q + p[2] * t, c = p[2] * q + p[3] * t;
        const ucr_float3 d = a * q + b * t, e = b * q + c * t;
        const float ra = r[0] * q + r[1] * t, rb = r[1] * q + r[2] * t, rc = r[2] * q + r[3] * t;
        const float rd = ra * q + rb * t, re = rb * q + rc * t;
        along = (e - d) * 3.0f;
        const ucr_float3 bend = (c - b * 2.0f + a) * 6.0f;
        const float radius = rd * q + re * t, widening = (re - rd) * 3.0f;
        curveRad = radius;
        ucr_float3 out = s.objectPosition - (d * q + e * t);
        const float distance = length(out);
        const bool cap = (t <= 1e-4f || t >= 1.0f - 1e-4f) && distance < 0.99f * radius;
        if (cap)
            s.objectNormal = t < 0.5f ? -along : along;
        else
        {
            // Square to the surface the moving circle sweeps: not to the axis where the curve
            // widens, and further from it on the inside of a bend.
            out = out * (radius / max(distance, 1e-20f));
            s.objectNormal = out * max(dot(along, along) - dot(bend, out), 0.0f) - along * (widening * radius);
            if (dot(s.objectNormal, s.objectNormal) < 1e-30f)
                s.objectNormal = out;
        }
    }
    s.objectNormal = dot(s.objectNormal, s.objectNormal) > 0.0f ? normalize(s.objectNormal) : ucr_make_float3(0.0f, 0.0f, 1.0f);
    s.curveRadius = curveRad > 0.0f ? curveRad * length(ucr_instance_vector(inst, s.objectNormal)) : 0.0f;
    s.geometricNormal = ucr_instance_normal(inst, s.objectNormal);
    s.frontFacing = dot(s.geometricNormal, direction) < 0.0f;
    if (!s.frontFacing)
        s.geometricNormal = -s.geometricNormal;
    s.shadingNormal = s.geometricNormal;
    const ucr_float3 t = ucr_instance_vector(inst, along);
    const ucr_float3 tp = t - s.shadingNormal * dot(s.shadingNormal, t);
    s.tangent = dot(tp, tp) > 1e-30f ? normalize(tp) : ucr_make_frame(s.shadingNormal).t;
    s.bitangent = cross(s.shadingNormal, s.tangent);
    s.dStDx = ucr_make_float2(0.0f, 0.0f);
    s.dStDy = ucr_make_float2(0.0f, 0.0f);
    return s;
}

ucr_device_fn UcrSurface ucr_surface_at(ucr_in(UcrSceneView) scene, UcrHit hit, ucr_float3 origin, ucr_float3 direction)
{
    UcrInstanceGpu inst = scene.instances[hit.instance];
    if (ucr_feature_motion && inst.motionKeys > 1u)
        ucr_move_instance(scene, inst);
    const UcrMeshGpu mesh = scene.meshes[inst.mesh];
    if (ucr_feature_curves && (mesh.flags & UCR_MESH_CURVES) != 0u)
        return ucr_curve_surface_at(scene, inst, mesh, hit, origin, direction);
    const uint32_t i0 = mesh.triangles[hit.primitive * 3 + 0];
    const uint32_t i1 = mesh.triangles[hit.primitive * 3 + 1];
    const uint32_t i2 = mesh.triangles[hit.primitive * 3 + 2];
    const ucr_float3 p0 = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, i0);
    const ucr_float3 p1 = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, i1);
    const ucr_float3 p2 = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, i2);
    const float w = 1.0f - hit.u - hit.v;

    UcrSurface s;
    s.mesh = inst.mesh;
    s.instance = hit.instance;
    s.primitive = hit.primitive;
    s.i0 = i0;
    s.i1 = i1;
    s.i2 = i2;
    s.u = hit.u;
    s.v = hit.v;
    s.objectPosition = p0 * w + p1 * hit.u + p2 * hit.v;
    s.position = ucr_instance_point(inst, s.objectPosition);
    const ucr_float3 objectGeometric = cross(p1 - p0, p2 - p0);
    s.geometricNormal = ucr_instance_normal(inst, objectGeometric);
    s.frontFacing = dot(s.geometricNormal, direction) < 0.0f;
    if (!s.frontFacing)
        s.geometricNormal = -s.geometricNormal;

    s.shadingNormal = s.geometricNormal;
    s.objectNormal = normalize(objectGeometric);
    if ((mesh.flags & UCR_MESH_HAS_NORMALS) != 0u)
    {
        const bool perCorner = (mesh.flags & UCR_MESH_NORMALS_PER_CORNER) != 0u;
        const uint32_t n0 = perCorner ? hit.primitive * 3 + 0 : i0;
        const uint32_t n1 = perCorner ? hit.primitive * 3 + 1 : i1;
        const uint32_t n2 = perCorner ? hit.primitive * 3 + 2 : i2;
        const ucr_float3 n = ucr_load_moving(scene, mesh, mesh.normals, mesh.keyNormals, n0) * w +
                             ucr_load_moving(scene, mesh, mesh.normals, mesh.keyNormals, n1) * hit.u +
                             ucr_load_moving(scene, mesh, mesh.normals, mesh.keyNormals, n2) * hit.v;
        if (dot(n, n) > 1e-12f)
        {
            s.objectNormal = normalize(n);
            s.shadingNormal = ucr_instance_normal(inst, n);
            if (dot(s.shadingNormal, s.geometricNormal) < 0.0f)
                s.shadingNormal = -s.shadingNormal;
        }
    }

    // Tangents from the derivatives of "st" over the triangle, else any frame.
    bool haveTangent = false;
    const bool ribbon = (mesh.flags & UCR_MESH_RIBBONS) != 0u;
    if (ribbon)
    {
        // Along the curve, as on a round one: primvars are the same on both sides of a ribbon, so "st"
        // has no derivatives there. From one side to the other at both ends of the piece (MeshArrays::
        // ribbons), and between them where the hit is.
        const bool starts = i1 == i0 + 1u;  // the triangle with both sides of the start
        const ucr_float3 other = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, i0 + (starts ? 2u : 1u));
        const ucr_float3 first = (starts ? p1 : other) - p0;
        const ucr_float3 last = starts ? p2 - other : p1 - p2;
        const float f = starts ? hit.v : hit.u + hit.v;
        const ucr_float3 t = ucr_instance_vector(inst, cross(s.objectNormal, first * (1.0f - f) + last * f));
        const ucr_float3 tp = t - s.shadingNormal * dot(s.shadingNormal, t);
        if (dot(tp, tp) > 1e-30f)
        {
            s.tangent = normalize(tp);
            s.bitangent = cross(s.shadingNormal, s.tangent);
            haveTangent = true;
        }
    }
    const int st = ribbon ? -1 : ucr_find_primvar(mesh, UCR_PRIMVAR_ST);
    if (st >= 0 && mesh.primvars[st].width >= 2)
    {
        const UcrPrimvarGpu pv = mesh.primvars[st];
        float a[4], b[4], c[4];
        ucr_primvar_corner(pv, hit.primitive, 0, i0, a);
        ucr_primvar_corner(pv, hit.primitive, 1, i1, b);
        ucr_primvar_corner(pv, hit.primitive, 2, i2, c);
        const float du1 = b[0] - a[0], dv1 = b[1] - a[1];
        const float du2 = c[0] - a[0], dv2 = c[1] - a[1];
        const float det = du1 * dv2 - du2 * dv1;
        if (fabs(det) > 1e-20f)
        {
            const float r = 1.0f / det;
            const ucr_float3 dp1 = p1 - p0;
            const ucr_float3 dp2 = p2 - p0;
            const ucr_float3 t = ucr_instance_vector(inst, (dp1 * dv2 - dp2 * dv1) * r);
            const ucr_float3 bt = ucr_instance_vector(inst, (dp2 * du1 - dp1 * du2) * r);
            const ucr_float3 n = s.shadingNormal;
            const ucr_float3 tp = t - n * dot(n, t);
            if (dot(tp, tp) > 1e-20f)
            {
                s.tangent = normalize(tp);
                // Keep the handedness of the texture space.
                const float handed = dot(cross(n, s.tangent), bt) < 0.0f ? -1.0f : 1.0f;
                s.bitangent = cross(n, s.tangent) * handed;
                haveTangent = true;
            }
        }
    }
    if (!haveTangent)
    {
        const UcrFrame f = ucr_make_frame(s.shadingNormal);
        s.tangent = f.t;
        s.bitangent = f.b;
    }
    s.dStDx = ucr_make_float2(0.0f, 0.0f);
    s.dStDy = ucr_make_float2(0.0f, 0.0f);
    s.curveRadius = 0.0f;
    s.material = inst.material;
    return s;
}

// Projects primary ray differentials (Igehy 1999) or bounce ray cones onto the hit triangle's
// "st" primvar to obtain screen-space UV footprints (dStDx, dStDy) for texture mipmapping.
ucr_device_fn void ucr_surface_uv_diffs(ucr_in(UcrSceneView) scene, ucr_in(UcrInstanceGpu) inst,
                                        ucr_in(UcrMeshGpu) mesh, float hitT, ucr_float3 direction, UcrRayDiff rayDiff,
                                        float coneRadius, ucr_private UcrSurface& s)
{
    if ((mesh.flags & UCR_MESH_CURVES) != 0u || (!rayDiff.valid && !(coneRadius > 0.0f)))
        return;
    const int st = ucr_find_primvar(mesh, UCR_PRIMVAR_ST);
    if (st < 0 || mesh.primvars[st].width < 2u)
        return;
    const ucr_float3 p0 = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, s.i0);
    const ucr_float3 p1 = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, s.i1);
    const ucr_float3 p2 = ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions, s.i2);
    const ucr_float3 e1 = ucr_instance_vector(inst, p1 - p0);
    const ucr_float3 e2 = ucr_instance_vector(inst, p2 - p0);
    const ucr_float3 ng = cross(e1, e2);
    const float ng2 = dot(ng, ng);
    if (!(ng2 > 1e-24f))
        return;
    const float invNg2 = 1.0f / ng2;
    const ucr_float3 dBary1 = cross(e2, ng) * invNg2;
    const ucr_float3 dBary2 = cross(ng, e1) * invNg2;

    const UcrPrimvarGpu pv = mesh.primvars[st];
    float a[4], b[4], c[4];
    ucr_primvar_corner(pv, s.primitive, 0, s.i0, a);
    ucr_primvar_corner(pv, s.primitive, 1, s.i1, b);
    ucr_primvar_corner(pv, s.primitive, 2, s.i2, c);
    const ucr_float2 dst1 = ucr_make_float2(b[0] - a[0], b[1] - a[1]);
    const ucr_float2 dst2 = ucr_make_float2(c[0] - a[0], c[1] - a[1]);

    ucr_float3 dPdx, dPdy;
    const ucr_float3 n = s.geometricNormal;
    if (rayDiff.valid)
    {
        float dn = dot(direction, n);
        if (fabs(dn) < 1e-4f)
            dn = dn < 0.0f ? -1e-4f : 1e-4f;
        const ucr_float3 rx = rayDiff.dOdx + rayDiff.dDdx * hitT;
        const ucr_float3 ry = rayDiff.dOdy + rayDiff.dDdy * hitT;
        dPdx = rx - direction * (dot(rx, n) / dn);
        dPdy = ry - direction * (dot(ry, n) / dn);
    }
    else
    {
        const ucr_float3 proj = direction - n * dot(direction, n);
        const float projLen2 = dot(proj, proj);
        const ucr_float3 majorDir = projLen2 > 1e-12f ? proj * (1.0f / sqrt(projLen2)) : ucr_make_frame(n).t;
        const ucr_float3 minorDir = cross(n, majorDir);
        const float cosTheta = max(fabs(dot(direction, n)), 0.05f);
        dPdx = majorDir * (coneRadius / cosTheta);
        dPdy = minorDir * coneRadius;
    }
    s.dStDx = dst1 * dot(dPdx, dBary1) + dst2 * dot(dPdx, dBary2);
    s.dStDy = dst1 * dot(dPdy, dBary1) + dst2 * dot(dPdy, dBary2);
}

// Moves a ray origin off the surface, scaled to the position's magnitude.
ucr_device_fn ucr_float3 ucr_offset_origin(ucr_float3 p, ucr_float3 n)
{
    const float scale = max(max(fabs(p.x), fabs(p.y)), max(fabs(p.z), 1.0f));
    return p + n * (1e-4f * scale);
}

// Exit origin for a Chiang hair fiber ray: steps cleanly across the cylinder chord on back-side
// (TT/TRT) scattering so the ray does not self-intersect the back wall of the same hair strand.
ucr_device_fn ucr_float3 ucr_hair_exit_origin(ucr_in(UcrSurface) surface, ucr_float3 dir)
{
    const float dn = dot(dir, surface.geometricNormal);
    if (dn >= 0.0f)
        return ucr_offset_origin(surface.position, surface.geometricNormal);
    if (surface.curveRadius > 0.0f)
    {
        const float dx = dot(dir, surface.tangent);
        const float dPerp2 = max(1.0f - dx * dx, 1e-3f);
        const float chord = min(-2.0f * surface.curveRadius * dn / dPerp2, 8.0f * surface.curveRadius);
        const float scale = max(max(fabs(surface.position.x), fabs(surface.position.y)),
                                max(fabs(surface.position.z), 1.0f));
        const float eps = max(1e-4f * scale, 0.02f * surface.curveRadius);
        return surface.position + dir * (chord + eps);
    }
    return ucr_offset_origin(surface.position, -surface.geometricNormal);
}

ucr_device_fn void ucr_put_float3(ucr_float3 v, ucr_private float* out)
{
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = 0.0f;
}

// What a material program reads about the surface.
template <typename Textures>
struct UcrShadingEnv
{
    UcrMeshGpu mesh;
    UcrInstanceGpu instance;
    UcrSurface surface;
    ucr_float3 direction;  // of the ray that met the surface, unit length
    ucr_private Textures* textures;
    float timeCode;

    bool texture(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
                 ucr_private float* out, float lodBias = 0.0f) ucr_method
    {
        if (ucr_ablated(UCR_ABLATE_NO_TEXTURES))
        {
            out[0] = out[1] = out[2] = 0.5f;
            out[3] = 1.0f;
            return true;
        }
        return textures->sample(id, u, v, addrU, addrV, surface.dStDx, surface.dStDy, lodBias, out);
    }
    bool primvar(uint32_t id, ucr_private float* out) ucr_method
    {
        return ucr_primvar_at(mesh, id, surface.primitive, surface.i0, surface.i1, surface.i2,
                              surface.u, surface.v, out);
    }
    void position(uint32_t space, ucr_private float* out) ucr_method
    {
        ucr_put_float3(space == UCR_SPACE_OBJECT ? surface.objectPosition : surface.position, out);
    }
    void normal(uint32_t space, ucr_private float* out) ucr_method
    {
        ucr_put_float3(space == UCR_SPACE_OBJECT ? surface.objectNormal : surface.shadingNormal, out);
    }
    void tangent(uint32_t space, ucr_private float* out) ucr_method
    {
        ucr_put_float3(surface.tangent, out);
        if (space == UCR_SPACE_OBJECT)
        {
            transform(UCR_TRANSFORM_VECTOR, UCR_SPACE_WORLD, UCR_SPACE_OBJECT, out);
            const ucr_float3 v = ucr_make_float3(out[0], out[1], out[2]);
            const float l = dot(v, v);
            ucr_put_float3(l > 1e-20f ? v * (1.0f / sqrt(l)) : v, out);
        }
    }
    void bitangent(uint32_t space, ucr_private float* out) ucr_method
    {
        ucr_put_float3(surface.bitangent, out);
        if (space == UCR_SPACE_OBJECT)
        {
            transform(UCR_TRANSFORM_VECTOR, UCR_SPACE_WORLD, UCR_SPACE_OBJECT, out);
            const ucr_float3 v = ucr_make_float3(out[0], out[1], out[2]);
            const float l = dot(v, v);
            ucr_put_float3(l > 1e-20f ? v * (1.0f / sqrt(l)) : v, out);
        }
    }
    void viewDirection(uint32_t space, ucr_private float* out) ucr_method
    {
        ucr_put_float3(direction, out);
        if (space == UCR_SPACE_OBJECT)
        {
            transform(UCR_TRANSFORM_VECTOR, UCR_SPACE_WORLD, UCR_SPACE_OBJECT, out);
            const ucr_float3 v = ucr_make_float3(out[0], out[1], out[2]);
            const float l = dot(v, v);
            ucr_put_float3(l > 1e-20f ? v * (1.0f / sqrt(l)) : v, out);
        }
    }
    float time() ucr_method { return timeCode; }
    void transform(uint32_t kind, uint32_t from, uint32_t to, ucr_private float* v) ucr_method
    {
        if (from == to)
            return;
        const ucr_float3 x = ucr_make_float3(v[0], v[1], v[2]);
        ucr_float3 y;
        const ucr_private float* m = instance.objectToWorld;
        const ucr_private float* n = instance.normalToWorld;
        if (from == UCR_SPACE_OBJECT)  // to world
        {
            if (kind == UCR_TRANSFORM_NORMAL)
                y = ucr_instance_normal(instance, x);
            else
                y = kind == UCR_TRANSFORM_POINT ? ucr_instance_point(instance, x) : ucr_instance_vector(instance, x);
        }
        else
        {
            // World to object: the inverse of the 3x3 part is the transpose of normalToWorld;
            // normals go by the transpose of the 3x3 part itself.
            if (kind == UCR_TRANSFORM_NORMAL)
                y = normalize(ucr_make_float3(m[0] * x.x + m[4] * x.y + m[8] * x.z,
                                              m[1] * x.x + m[5] * x.y + m[9] * x.z,
                                              m[2] * x.x + m[6] * x.y + m[10] * x.z));
            else
            {
                const ucr_float3 p = kind == UCR_TRANSFORM_POINT
                                         ? x - ucr_make_float3(m[3], m[7], m[11]) : x;
                y = ucr_make_float3(n[0] * p.x + n[3] * p.y + n[6] * p.z,
                                    n[1] * p.x + n[4] * p.y + n[7] * p.z,
                                    n[2] * p.x + n[5] * p.y + n[8] * p.z);
            }
        }
        ucr_put_float3(y, v);
    }
};

// A direction slot, or fallback when the material left it at zero.
ucr_device_fn ucr_float3 ucr_slot_direction(ucr_private const float* s, int slot, ucr_float3 fallback)
{
    const ucr_float3 d = ucr_slot3(s, slot);
    const float l = dot(d, d);
    return l > 1e-12f ? d * (1.0f / sqrt(l)) : fallback;
}

ucr_device_fn UcrLightPicker ucr_light_picker(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene)
{
    UcrLightPicker picker;
    picker.lights = scene.lights;
    picker.nodes = scene.lightTree;
    picker.emitters = scene.emitters;
    // Distant lights and the domes that are sampled: textured ones, and constant ones whose shadows are
    // linked or have controls.
    picker.infiniteCount = ucr_feature_light_type(UCR_LIGHT_DISTANT) || ucr_feature_dome_texture ||
                                   (ucr_feature_light_links && ucr_feature_light_type(UCR_LIGHT_DOME))
                               ? params.infiniteLightCount
                               : 0u;
    // The tree holds local lights and emissive triangles.
    picker.emitterCount = ucr_feature_local_lights || ucr_feature_emitters ? params.emitterCount : 0u;
    return picker;
}

// The corners of a triangle in world space.
ucr_device_fn void ucr_triangle_world(ucr_in(UcrSceneView) scene, uint32_t instance, uint32_t primitive,
                                      ucr_private ucr_float3& p0, ucr_private ucr_float3& p1,
                                      ucr_private ucr_float3& p2)
{
    UcrInstanceGpu inst = scene.instances[instance];
    if (ucr_feature_motion && inst.motionKeys > 1u)
        ucr_move_instance(scene, inst);
    const UcrMeshGpu mesh = scene.meshes[inst.mesh];
    ucr_float3 p[3];
    for (uint32_t k = 0; k < 3u; ++k)
        p[k] = ucr_instance_point(inst, ucr_load_moving(scene, mesh, mesh.positions, mesh.keyPositions,
                                                        mesh.triangles[primitive * 3u + k]));
    p0 = p[0];
    p1 = p[1];
    p2 = p[2];
}

// A point on an emissive triangle, uniform over its area, as a solid-angle sample from p.
ucr_device_fn UcrLightSample ucr_triangle_sample(ucr_in(UcrSceneView) scene, ucr_in(UcrEmitterGpu) emitter,
                                                 ucr_float3 p, float u0, float u1)
{
    UcrLightSample ls;
    ls.pdf = 0.0f;
    ls.delta = false;
    ls.radiance = ucr_make_float3(emitter.radiance[0], emitter.radiance[1], emitter.radiance[2]);
    ucr_float3 p0, p1, p2;
    ucr_triangle_world(scene, emitter.instance, emitter.primitive, p0, p1, p2);
    const float su = sqrt(u0);
    const float a = 1.0f - su, b = u1 * su;
    const ucr_float3 x = p0 * a + p1 * b + p2 * (1.0f - a - b);
    const ucr_float3 ng = cross(p1 - p0, p2 - p0);
    const float twiceArea = length(ng);
    const ucr_float3 toX = x - p;
    const float d2 = dot(toX, toX);
    ls.distance = sqrt(d2);
    ls.direction = toX / max(ls.distance, 1e-20f);
    const float cosL = twiceArea > 0.0f ? fabs(dot(ls.direction, ng)) / twiceArea : 0.0f;
    if (cosL > 1e-6f && d2 > 0.0f)
        ls.pdf = d2 / (cosL * 0.5f * twiceArea);
    return ls;
}

// The solid-angle pdf of ucr_triangle_sample for a ray that hit the triangle at distance t.
ucr_device_fn float ucr_triangle_pdf(ucr_in(UcrSceneView) scene, uint32_t instance, uint32_t primitive,
                                     ucr_float3 direction, float t)
{
    ucr_float3 p0, p1, p2;
    ucr_triangle_world(scene, instance, primitive, p0, p1, p2);
    const ucr_float3 ng = cross(p1 - p0, p2 - p0);
    const float twiceArea = length(ng);
    const float cosL = twiceArea > 0.0f ? fabs(dot(direction, ng)) / twiceArea : 0.0f;
    return cosL > 1e-6f ? t * t / (cosL * 0.5f * twiceArea) : 0.0f;
}

// How many lights next event estimation looks at to take one of them (ucr_better_light). Multiple
// importance sampling takes the density of its samples for so many times that of one, on both sides.
ucr_device_fn uint32_t ucr_light_candidates(ucr_constant UcrFrameParams& params, bool twoSided)
{
    return ucr_feature_light_choice && !twoSided && (params.flags & UCR_FRAME_LIGHT_CHOICE) != 0u ? 2u : 1u;
}

// The probability next event estimation picks light l at a shading point.
ucr_device_fn float ucr_light_pick_pdf(ucr_in(UcrLightPicker) picker, uint32_t l, ucr_in(UcrLightGpu) light,
                                       ucr_float3 p, ucr_float3 n, bool twoSided)
{
    if (l < picker.infiniteCount)
        return ucr_infinite_pick_pdf(picker, l, p, n, twoSided);
    return light.emitter != UCR_NO_EMITTER ? ucr_emitter_pick_pdf(picker, light.emitter, p, n, twoSided) : 0.0f;
}

// Whether a surface leaves the light of lamps (local lights, which are not geometry) to next event estimation
// alone, with its full weight, and the ray it scatters does not look for those it passes. Looking for them
// takes a tenth of a sample with 8 lamps and a third with 64, and where a surface is rough, few of its
// rays meet one: they add next to nothing that the light samples do not have. From a roughness of 0.5 on: from
// 0.3 on, large lamps over metal took a tenth longer to the same noise.
#define UCR_ROUGH_FOR_LAMPS 0.499f
ucr_device_fn bool ucr_lamps_sampled_alone(ucr_private const OpenPBR_ResolvedInputs& inputs, bool transmissive,
                                           bool subsurface, bool guided)
{
    return ucr_feature_local_lights && !transmissive && !subsurface && !guided && inputs.coat_weight <= 0.0f &&
           inputs.specular_roughness * (1.0f - inputs.specular_roughness_anisotropy) >= UCR_ROUGH_FOR_LAMPS;
}

// Indirect light (what reaches the path after its first bounce) scaled down so that no channel
// passes the limit: a firefly becomes a bright pixel that converges. 0 is off.
ucr_device_fn float ucr_clamp_indirect_scale(ucr_float3 c, float limit)
{
    const float m = max(max(c.x, c.y), c.z);
    return limit > 0.0f && m > limit ? limit / m : 1.0f;
}

ucr_device_fn ucr_float3 ucr_clamp_indirect(ucr_float3 c, float limit)
{
    return c * ucr_clamp_indirect_scale(c, limit);
}

// What a light is at the end of a light path (UCR_LPE_END_*).
ucr_device_fn uint32_t ucr_light_end(ucr_in(UcrLightGpu) light)
{
    return ucr_light_is(light, UCR_LIGHT_DOME) ? UCR_LPE_END_DOME(light.group) : UCR_LPE_END_LIGHT(light.group);
}

// What scattered a path last, for the lights' diffuse and specular multipliers (UsdLux): the lobes of
// a surface; the inside of one (subsurface scattering counts as diffuse, whatever lobe lets the path
// out); or a volume, which they leave alone.
#define UCR_RESPONSE_VOLUME 0u
#define UCR_RESPONSE_LOBES 1u
#define UCR_RESPONSE_SUBSURFACE 2u

struct UcrLightResponse
{
    uint32_t kind;       // UCR_RESPONSE_*
    ucr_float3 diffuse;  // LOBES: the share of the throughput that the diffuse lobes carry
};

// The multiplier of a light for one of the parts light path expressions tell apart (UCR_LPE_LOBES_*).
ucr_device_fn ucr_float3 ucr_light_response(ucr_in(UcrLightResponse) r, uint32_t lobes, float diffuse, float specular)
{
    const ucr_float3 one = ucr_make_float3(1.0f, 1.0f, 1.0f);
    if (!ucr_feature_light_response || r.kind == UCR_RESPONSE_VOLUME || (diffuse == 1.0f && specular == 1.0f))
        return one;
    if (r.kind == UCR_RESPONSE_SUBSURFACE || lobes == UCR_LPE_LOBES_DIFFUSE)
        return one * diffuse;
    if (lobes == UCR_LPE_LOBES_REST)
        return one * specular;
    return r.diffuse * diffuse + (one - r.diffuse) * specular;
}

// Whether a ray from p meets the bounds of a node of the light tree before tEnd: the sphere round them.
ucr_device_fn bool ucr_ray_meets_node(ucr_in(UcrLightTreeNodeGpu) node, ucr_float3 p, ucr_float3 direction, float tEnd)
{
    const ucr_float3 c = ucr_make_float3(node.centre[0], node.centre[1], node.centre[2]);
    const ucr_float3 v = c - p;
    const float along = dot(v, direction);
    const ucr_float3 off = v - direction * along;
    // Some room, so that rounding does not miss a light: of what the differences above are made of.
    const float size = max(ucr_max3(ucr_make_float3(fabs(c.x), fabs(c.y), fabs(c.z))),
                           ucr_max3(ucr_make_float3(fabs(v.x), fabs(v.y), fabs(v.z))));
    const float r = sqrt(node.radius2) + 1e-5f * size + 1e-7f;
    return dot(off, off) <= r * r && along + r >= 0.0f && along - r <= tEnd;
}

// Each light path expression's part of what the lights along a ray add, kept until the clamp of
// them all is known.
struct UcrLightParts
{
    float of[UCR_MAX_LPES][3];
};

// Whether the ray of ucr_lights_along_ray, which says what the arguments are, meets the light: at t,
// with radiance L and the density pdf of next event estimation. This and ucr_light_adds are two
// functions, by reference: as one, OptiX took 15% longer for a sample of a simple scene.
template <typename Textures>
ucr_device_fn bool ucr_light_on_ray(ucr_private const UcrSceneView& scene, ucr_private Textures& textures,
                                    ucr_private const UcrLightGpu& light, ucr_float3 p, ucr_float3 direction,
                                    float tStart, float tEnd, float bsdfPdf, uint32_t receiverMask, bool escaped,
                                    ucr_private float& t, ucr_private ucr_float3& L, ucr_private float& pdf)
{
    t = 0.0f;
    pdf = 0.0f;
    L = ucr_make_float3(0.0f, 0.0f, 0.0f);  // on every way through, as UcrLightSample in ucr_shade_hit
    // Light linking; a shadow-linked light is left to next event estimation, whose shadow
    // rays see only the instances that shadow it, unless that cannot sample the direction. So is one
    // with shadow controls, whose shadow rays are not what this ray is.
    if (ucr_feature_light_links &&
        ((light.lightLinkMask & receiverMask) == 0u ||
         (bsdfPdf > 0.0f &&
          (light.shadowLinkMask != UCR_LINK_ALL || (light.flags & UCR_LIGHT_SHADOW_CONTROLS) != 0u))))
        return false;
    if (ucr_light_is(light, UCR_LIGHT_DISTANT))
        return escaped && ucr_distant_light_hit(light, direction, L, pdf);
    if (ucr_light_is(light, UCR_LIGHT_DOME))
    {
        if (escaped)
            L = ucr_dome_eval(light, scene.lightData, textures, direction, pdf);
        return escaped;
    }
    const bool passed = ucr_light_hit(light, scene.lightData, p, direction, tEnd, t, L, pdf) && t >= tStart;
    if (passed && ucr_light_textured(light))
        L = L * ucr_light_texture(light, textures, p + direction * t);
    return passed;
}

// Adds what that light, light l, gives the ray to sum; with AOVs, to parts as well.
ucr_device_fn void ucr_light_adds(ucr_constant UcrFrameParams& params, ucr_private const UcrSceneView& scene,
                                  ucr_private const UcrLightPicker& picker, uint32_t l,
                                  ucr_private const UcrLightGpu& light, float t, ucr_float3 L, float pdf, ucr_float3 p,
                                  ucr_float3 n, bool twoSided, ucr_float3 direction, float tStart, float bsdfPdf,
                                  ucr_private const UcrLightResponse& response, ucr_float3 far, ucr_float3 origin,
                                  ucr_private UcrVolumeRng& rng, ucr_private UcrAovPixel& aov,
                                  ucr_private ucr_float3& sum, ucr_private UcrLightParts& parts)
{
    const float w = bsdfPdf > 0.0f
                        ? ucr_power_heuristic(bsdfPdf, ucr_light_pick_pdf(picker, l, light, p, n, twoSided) * pdf *
                                                           float(ucr_light_candidates(params, twoSided)))
                        : 1.0f;
    if (ucr_feature_volumes && params.volumeCount > 0u)
        L *= ucr_light_is(light, UCR_LIGHT_DISTANT) || ucr_light_is(light, UCR_LIGHT_DOME)
                 ? far
                 : ucr_volume_transmittance(scene.volumes, params.volumeCount, origin, direction, t - tStart, rng);
    if (ucr_feature_aovs)
    {
        const uint32_t end = ucr_light_end(light);
        for (uint32_t i = 0; i < aov.frame->lpeCount; ++i)
            for (uint32_t b = i * 2u; b < i * 2u + 2u; ++b)
                if ((aov.frame->lpeAccept[aov.lpe.state[b]] & end) != 0u)
                {
                    const ucr_float3 part =
                        L * w * aov.weightOf(b) *
                        ucr_light_response(response, aov.lpe.lobes[b], light.diffuse, light.specular);
                    parts.of[i][0] += part.x;
                    parts.of[i][1] += part.y;
                    parts.of[i][2] += part.z;
                }
    }
    sum += L * w * ucr_light_response(response, UCR_LPE_LOBES_ALL, light.diffuse, light.specular);
}

// What the path gets from the lights a BSDF ray passes between distance tStart and tEnd from
// where it was scattered (at p, normal n), weighted against next event estimation, carried by the
// throughput and clamped. bsdfPdf is 0 when the ray was not scattered by a BSDF that next event
// estimation also sampled (MIS does not apply). What volumes the ray tracked left of it counts for
// lights infinitely far away: far, or nothing where it scattered. For those on the way the share of
// their light that gets here is estimated by itself, with rng, from where this segment starts.
// within: the ray is a step of a walk inside a material (ucr_walk_medium), which ends where the light is
// scattered next: a light it passes gets the weight of a surface there.
// lampsSampled: next event estimation has the light of all local lights (ucr_lamps_sampled_alone).
template <typename Textures>
ucr_device_fn ucr_float3 ucr_lights_along_ray(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                             ucr_private Textures& textures, ucr_float3 p, ucr_float3 n,
                                             bool twoSided, ucr_float3 direction, float tStart, float tEnd,
                                             float bsdfPdf, uint32_t receiverMask, ucr_in(UcrLightResponse) response,
                                             ucr_float3 throughput,
                                             float clampAt, bool escaped, ucr_float3 far, ucr_float3 origin,
                                             ucr_private UcrVolumeRng& rng, ucr_private UcrAovPixel& aov,
                                             bool within, ucr_private const OpenPBR_HomogeneousVolume& medium,
                                             bool lampsSampled)
{
    const UcrLightPicker picker = ucr_light_picker(params, scene);
    ucr_float3 sum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    // Lights come as distant lights and textured domes, local lights, constant domes: a ray that
    // stops at a surface only looks at the local ones.
    const uint32_t first = escaped ? 0u : params.infiniteLightCount;
    const uint32_t last = escaped ? params.lightCount : params.sampledLightCount;
    UcrLightParts parts;
    if (ucr_feature_aovs)
        for (uint32_t i = 0; i < aov.frame->lpeCount; ++i)
            parts.of[i][0] = parts.of[i][1] = parts.of[i][2] = 0.0f;
    // The local lights of a scene with many are not tested in turn: a walk of the light tree gives
    // those whose bounds the ray meets. It is a loop of its own, and in the kernels of such scenes
    // only (UCR_FEATURE_LIGHT_WALK): other shapes of the loop below cost every scene 2 to 3%.
    const bool walk = ucr_feature_light_walk && ucr_feature_local_lights && params.emitterCount > 0u &&
                      params.sampledLightCount - params.infiniteLightCount > UCR_LIGHTS_TESTED_IN_TURN;
    for (uint32_t l = first; l < last; ++l)
    {
        if ((walk || lampsSampled) && l == params.infiniteLightCount)
        {
            l = params.sampledLightCount;
            if (l >= last)
                break;
        }
        const UcrLightGpu light = scene.lights[l];
        float t, pdf;
        ucr_float3 L;
        if (!ucr_light_on_ray(scene, textures, light, p, direction, tStart, tEnd, bsdfPdf, receiverMask, escaped, t, L,
                              pdf))
            continue;
        if (within)
            L *= openpbr_calculate_weight_for_surface_at_distance(medium, throughput,
                                                                  l < params.infiniteLightCount ||
                                                                          ucr_light_is(light, UCR_LIGHT_DOME)
                                                                      ? UCR_RAY_FAR
                                                                      : t);
        ucr_light_adds(params, scene, picker, l, light, t, L, pdf, p, n, twoSided, direction, tStart, bsdfPdf,
                           response, far, origin, rng, aov, sum, parts);
    }
    if (walk && !lampsSampled)
    {
        // Without a stack: a node missed, or done with, says where to go on. The tree holds
        // emissive triangles too, which are geometry; subtrees of nothing else are passed over.
        uint32_t node = 0u;
        while (node != UCR_TREE_END)
        {
            const UcrLightTreeNodeGpu at = picker.nodes[node];
            if (at.lights == 0u || !ucr_ray_meets_node(at, p, direction, tEnd))
            {
                node = at.skip;
                continue;
            }
            if ((at.child & UCR_TREE_LEAF) != 0u)
            {
                const uint32_t l = picker.emitters[at.child & ~UCR_TREE_LEAF].light;
                const UcrLightGpu light = scene.lights[l];
                float t, pdf;
                ucr_float3 L;
                if (ucr_light_on_ray(scene, textures, light, p, direction, tStart, tEnd, bsdfPdf, receiverMask, escaped,
                                     t, L, pdf))
                {
                    if (within)
                        L *= openpbr_calculate_weight_for_surface_at_distance(medium, throughput, t);
                    ucr_light_adds(params, scene, picker, l, light, t, L, pdf, p, n, twoSided, direction, tStart,
                                   bsdfPdf, response, far, origin, rng, aov, sum, parts);
                }
                node = at.skip;
                continue;
            }
            node = at.child;
        }
    }
    const ucr_float3 carried = throughput * sum;
    const float scale = ucr_clamp_indirect_scale(carried, clampAt);
    if (ucr_feature_aovs)
        for (uint32_t i = 0; i < aov.frame->lpeCount; ++i)
            aov.addTo(i, throughput * ucr_make_float3(parts.of[i][0], parts.of[i][1], parts.of[i][2]) * scale);
    return carried * scale;
}

// What a denoiser is told of a surface: its normal, albedos and roughness. Returns the diffuse albedo
// alone; that of aovs has what the surface glows with too, as the denoisers want it.
ucr_device_fn ucr_float3 ucr_surface_guides(ucr_private const OpenPBR_ResolvedInputs& inputs, ucr_float3 n, ucr_float3 wo,
                                            ucr_private UcrPrimaryAovs& aovs)
{
    aovs.noiseFree = 0.0f;
    aovs.normal = n;
    const float dielectric = (inputs.specular_ior - 1.0f) / (inputs.specular_ior + 1.0f);
    const ucr_float3 f0 = inputs.specular_color * (inputs.specular_weight * dielectric * dielectric) *
                              (1.0f - inputs.base_metalness) +
                          inputs.base_color * (inputs.base_weight * inputs.base_metalness);
    const float opaque = (1.0f - inputs.base_metalness) * (1.0f - inputs.transmission_weight);
    aovs.diffuseAlbedo = (inputs.base_color * (inputs.base_weight * (1.0f - inputs.subsurface_weight)) +
                          inputs.subsurface_color * inputs.subsurface_weight) *
                         opaque;
    aovs.specularAlbedo = ucr_specular_albedo(f0, inputs.specular_roughness, max(dot(n, wo), 0.0f));
    aovs.roughness = inputs.specular_roughness;
    // What glass lets through is as sharp as what it reflects: it counts as specular.
    aovs.specularAlbedo += inputs.transmission_color *
                           ((1.0f - inputs.base_metalness) * inputs.transmission_weight);
    // A glossy coat's reflections are the sharp ones.
    if (inputs.coat_weight > 0.0f)
    {
        const float coat = (inputs.coat_ior - 1.0f) / (inputs.coat_ior + 1.0f);
        aovs.specularAlbedo += ucr_specular_albedo(ucr_make_float3(coat * coat, coat * coat, coat * coat),
                                                   inputs.coat_roughness, max(dot(n, wo), 0.0f)) *
                               inputs.coat_weight;
        if (inputs.base_metalness < 0.5f)
            aovs.roughness = mix(aovs.roughness, min(aovs.roughness, inputs.coat_roughness), inputs.coat_weight);
    }
    const ucr_float3 diffuseAlbedo = aovs.diffuseAlbedo;
    // What a surface glows with is not noise to smooth away: its pattern goes with the
    // colours, and where there is next to nothing else the denoiser keeps off.
    const ucr_float3 glow = inputs.emission_color * inputs.emission_luminance;
    const float brightest = max(max(glow.x, glow.y), glow.z);
    if (brightest > 0.0f)
    {
        const float reflected = ucr_luminance(aovs.diffuseAlbedo + aovs.specularAlbedo);
        aovs.noiseFree = reflected < 0.05f * brightest ? 1.0f : 0.0f;
        aovs.diffuseAlbedo += glow / (1.0f + brightest);
    }
    // Not glass, where a path may as well go through, nor where the glow is all there is to see.
    const float specular = ucr_luminance(aovs.specularAlbedo);
    aovs.mirror = aovs.roughness <= 0.1f && specular > 0.0f && ucr_luminance(diffuseAlbedo) < 0.1f * specular &&
                  (1.0f - inputs.base_metalness) * inputs.transmission_weight <= 0.0f && aovs.noiseFree == 0.0f;
    return diffuseAlbedo;
}

// A mirror's own guides are the same all over, so a denoiser takes the edges and patterns in it for noise,
// and mixes them with what was there in the frames before. So it gets the guides of what is seen in the
// mirror, dimmed as the mirror does. seen: the guides of surface, which the reflected ray hit.
ucr_device_fn void ucr_mirror_guides(UcrPrimaryAovs seen, ucr_in(UcrSurface) surface, ucr_private UcrPrimaryAovs& aovs)
{
    const ucr_float3 n = aovs.normal;
    aovs.mirror = false;
    if (dot(surface.position - aovs.position, n) <= 0.0f)
        return;
    aovs.mirrored = true;
    aovs.mirroredInstance = surface.instance;
    aovs.mirrorNormal = n;
    aovs.mirroredPosition = surface.position;
    aovs.mirroredObjectPosition = surface.objectPosition;
    const ucr_float3 tint = min(aovs.specularAlbedo, ucr_make_float3(1.0f, 1.0f, 1.0f));
    aovs.diffuseAlbedo += seen.diffuseAlbedo * tint;
    aovs.specularAlbedo = seen.specularAlbedo * tint;
    aovs.normal = seen.normal - n * (2.0f * dot(seen.normal, n));
    aovs.roughness = seen.roughness;
    aovs.noiseFree = seen.noiseFree;
}

ucr_device_fn ucr_float3 ucr_hair_guides(ucr_private const UcrChiangHairPrepared& hair, ucr_float3 n,
                                         ucr_private UcrPrimaryAovs& aovs)
{
    aovs.noiseFree = 0.0f;
    aovs.normal = n;
    aovs.specularAlbedo = hair.Ap[0] * hair.tint[0];
    aovs.diffuseAlbedo = hair.Ap[1] * hair.tint[1] + hair.Ap[2] * hair.tint[2] + hair.Ap[3] * hair.tint[3];
    aovs.roughness = clamp(sqrt(hair.v[0]), 0.0f, 1.0f);
    const ucr_float3 diffuseAlbedo = aovs.diffuseAlbedo;
    const float brightest = max(max(hair.emission.x, hair.emission.y), hair.emission.z);
    if (brightest > 0.0f)
    {
        const float reflected = ucr_luminance(aovs.diffuseAlbedo + aovs.specularAlbedo);
        aovs.noiseFree = reflected < 0.05f * brightest ? 1.0f : 0.0f;
        aovs.diffuseAlbedo += hair.emission / (1.0f + brightest);
    }
    return diffuseAlbedo;
}

// The first surface's AOVs (kernel/film/aov_types.h). albedo is the diffuse albedo and what the
// surface glows with, as the denoisers want it. Of a matte surface they are told nothing, and
// Cryptomatte leaves it out.
ucr_device_fn void ucr_write_surface_aovs(ucr_in(UcrSceneView) scene, ucr_in(UcrSurface) surface, UcrPrimaryAovs aovs,
                                          ucr_float3 diffuseAlbedo, bool first, ucr_private UcrAovPixel& aov,
                                          bool matte = false)
{
    ucr_constant float* view = aov.frame->worldToView;
    for (uint32_t c = 0; c < aov.frame->channelCount; ++c)
    {
        const uint32_t type = aov.frame->channels[c].type;
        if (type == UCR_AOV_LPE || (UCR_AOV_FIRST_SAMPLE_ONLY(type) && !first))
            continue;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float w = 1.0f;
        const ucr_float3 n = aovs.normal, p = surface.position;
        if (matte && type == UCR_AOV_DENOISE_NORMAL)
            continue;
        if (type == UCR_AOV_NORMAL || type == UCR_AOV_DENOISE_NORMAL)
            ucr_put_float3(n, v);
        else if (type == UCR_AOV_NEYE)
            ucr_put_float3(normalize(ucr_make_float3(n.x * view[0] + n.y * view[4] + n.z * view[8],
                                                     n.x * view[1] + n.y * view[5] + n.z * view[9],
                                                     n.x * view[2] + n.y * view[6] + n.z * view[10])), v);
        else if (type == UCR_AOV_PEYE)
            ucr_put_float3(ucr_transform_point_rows(view, p, w), v);
        else if (type == UCR_AOV_CAMERA_DEPTH)
            v[0] = -ucr_transform_point_rows(view, p, w).z;
        else if (type == UCR_AOV_ALBEDO || type == UCR_AOV_DENOISE_ALBEDO)
        {
            const ucr_float3 all = aovs.diffuseAlbedo + aovs.specularAlbedo;
            ucr_put_float3(ucr_make_float3(min(all.x, 1.0f), min(all.y, 1.0f), min(all.z, 1.0f)), v);
        }
        else if (type == UCR_AOV_DIFFUSE_ALBEDO)
            ucr_put_float3(diffuseAlbedo, v);
        else if (type == UCR_AOV_SPECULAR_ALBEDO)
            ucr_put_float3(aovs.specularAlbedo, v);
        else if (type == UCR_AOV_ROUGHNESS)
            v[0] = aovs.roughness;
        else if (type == UCR_AOV_PRIMVAR)
            ucr_primvar_at(scene.meshes[surface.mesh], aov.frame->channels[c].param, surface.primitive, surface.i0,
                           surface.i1, surface.i2, surface.u, surface.v, v);
        ucr_global float* film = aov.channel(c);
        for (uint32_t k = 0; k < 4u; ++k)
            film[k] += v[k];
    }
    if (aov.frame->cryptoLayers > 0u && !matte)
        aov.addCrypto(surface.instance);
}

// The guides of what a mirror or clear glass shows, in place of those written before for this sample.
struct UcrFollowedGuides
{
    bool on;
    ucr_float3 tint;  // what the mirrors so far leave of a colour
    ucr_float3 albedo, normal;
};

ucr_device_fn void ucr_follow_guides(ucr_private UcrFollowedGuides& guides, UcrPrimaryAovs seen, bool first,
                                     ucr_private UcrAovPixel& aov)
{
    const ucr_float3 one = ucr_make_float3(1.0f, 1.0f, 1.0f);
    const ucr_float3 albedo = min(seen.diffuseAlbedo + seen.specularAlbedo, one) * guides.tint;
    for (uint32_t c = 0; c < aov.frame->channelCount && !first; ++c)
    {
        const uint32_t type = aov.frame->channels[c].type;
        if (type != UCR_AOV_DENOISE_ALBEDO && type != UCR_AOV_DENOISE_NORMAL)
            continue;
        const ucr_float3 more = type == UCR_AOV_DENOISE_ALBEDO ? albedo - guides.albedo : seen.normal - guides.normal;
        ucr_global float* film = aov.channel(c);
        film[0] += more.x;
        film[1] += more.y;
        film[2] += more.z;
    }
    guides.albedo = albedo;
    guides.normal = seen.normal;
    const float specular = ucr_luminance(seen.specularAlbedo);
    guides.on = seen.roughness <= 0.1f && specular > 0.0f && ucr_luminance(seen.diffuseAlbedo) < 0.1f * specular;
    guides.tint *= min(seen.specularAlbedo, one);
}

// And where the camera sees a dome: its colour, for the denoiser to keep its detail.
ucr_device_fn void ucr_write_dome_aovs(ucr_float3 c, ucr_private UcrAovPixel& aov)
{
    for (uint32_t i = 0; i < aov.frame->channelCount; ++i)
        if (aov.frame->channels[i].type == UCR_AOV_ALBEDO || aov.frame->channels[i].type == UCR_AOV_DENOISE_ALBEDO)
        {
            ucr_global float* film = aov.channel(i);
            film[0] += min(c.x, 1.0f);
            film[1] += min(c.y, 1.0f);
            film[2] += min(c.z, 1.0f);
        }
}

// What a called function (ucr_device_call_fn) is given of the scene and of a surface. An argument
// the size of either would be on the caller's stack, which the call is there to keep small. So a
// device whose calls are calls (UCR_DEVICE_CALLS) passes the scene as what the function makes it
// from again, UcrSceneKey with ucr_scene_key and ucr_scene_of, which the device has
// (device/optix/kernels.cu), and the hit, of which the function finds the surface a second time.
#ifdef UCR_DEVICE_CALLS
#define UCR_SURFACE_PARAMETER UcrHit hit, ucr_float3 origin
#define UCR_SURFACE_ARGUMENT(surface, hit, origin) hit, origin
#define UCR_CALLED_PARAMETERS UcrSceneKey sceneKey
#define UCR_CALLED_ARGUMENTS(params, scene, textures) ucr_scene_key(scene)
#define UCR_CALLED_SCENE                                       \
    const UcrSceneView scene = ucr_scene_of(sceneKey);         \
    ucr_constant UcrFrameParams& params = ucr_called_params(); \
    Textures textures = ucr_called_textures();
#else
typedef UcrSceneView UcrSceneKey;
ucr_device_fn UcrSceneKey ucr_scene_key(ucr_in(UcrSceneView) scene)
{
    return scene;
}
ucr_device_fn UcrSceneView ucr_scene_of(UcrSceneKey key)
{
    return key;
}
#define UCR_SURFACE_PARAMETER UcrSurface surface
#define UCR_SURFACE_ARGUMENT(surface, hit, origin) surface
#define UCR_CALLED_PARAMETERS ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene, ucr_private Textures& textures
#define UCR_CALLED_ARGUMENTS(params, scene, textures) params, scene, textures
#define UCR_CALLED_SCENE
#endif

// How a material's program is run: ucr_material_run, or in kernels compiled for a scene the function made
// of it (device/optix/kernels.cu), which the material's flags number.
struct UcrInterpreted
{
    template <typename Env>
    static ucr_device_fn void run(uint32_t, ucr_global const UcrInstr* code, uint32_t count,
                                  ucr_global const float* constants, ucr_private float* slots, ucr_private Env& env)
    {
        ucr_material_run(code, count, constants, slots, env);
    }
};

// Runs a material's program at a surface, into slots, which have its constants. With rayDiff, textures are
// filtered over what the ray's differentials or its cone cover there.
template <typename Programs, typename Textures>
ucr_device_fn void ucr_run_material(ucr_in(UcrSceneView) scene, ucr_private Textures& textures, float timeCode,
                                    ucr_in(UcrSurface) surface, float t, ucr_float3 direction,
                                    ucr_private const UcrRayDiff* rayDiff, float coneRadius, uint32_t flags,
                                    uint32_t codeOffset, uint32_t codeCount, uint32_t constOffset,
                                    ucr_private float* slots)
{
    UcrShadingEnv<Textures> env;
    env.mesh = scene.meshes[surface.mesh];
    env.instance = scene.instances[surface.instance];
    if (ucr_feature_motion && env.instance.motionKeys > 1u)
        ucr_move_instance(scene, env.instance);
    env.surface = surface;
    env.direction = direction;
    if (ucr_feature_footprints && rayDiff)
        ucr_surface_uv_diffs(scene, env.instance, env.mesh, t, direction, *rayDiff, coneRadius, env.surface);
    env.textures = &textures;
    env.timeCode = timeCode;
    Programs::run(flags, scene.materialCode + codeOffset, codeCount, scene.materialConstants + constOffset, slots, env);
}

// The same as a function that is called, which keeps the interpreter's registers out of what a thread
// carries (compat/cuda.h).
template <typename Programs, typename Textures>
ucr_device_call_fn void ucr_call_material(UcrSceneKey sceneKey, ucr_private Textures& textures, float timeCode,
                                          UCR_SURFACE_PARAMETER, float t, ucr_float3 direction,
                                          ucr_private const UcrRayDiff* rayDiff, float coneRadius, uint32_t flags,
                                          uint32_t codeOffset, uint32_t codeCount, uint32_t constOffset,
                                          ucr_private float* slots)
{
    const UcrSceneView scene = ucr_scene_of(sceneKey);
#ifdef UCR_DEVICE_CALLS
    const UcrSurface surface = ucr_surface_at(scene, hit, origin, direction);
#endif
    ucr_run_material<Programs>(scene, textures, timeCode, surface, t, direction, rayDiff, coneRadius, flags,
                               codeOffset, codeCount, constOffset, slots);
}

// A material's inputs at a surface: its constants, which slots has, and what its program makes of them.
// Kernels compiled for a scene have functions made of its programs (UcrScenePrograms), which its header says
// whether to call and whether some programs have none.
template <typename Textures>
ucr_device_fn void ucr_material_inputs(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                       ucr_private Textures& textures, ucr_in(UcrSurface) surface, UcrHit hit,
                                       ucr_float3 origin, ucr_float3 direction, ucr_private const UcrRayDiff* rayDiff,
                                       float coneRadius, ucr_private const UcrMaterialGpu& material,
                                       ucr_private float* slots)
{
#ifdef UCR_SCENE_PROGRAMS
    if (UCR_SCENE_INTERPRETER == 0 || (material.flags >> UCR_MATERIAL_PROGRAM_SHIFT) != 0u)
    {
#if UCR_SCENE_PROGRAMS_CALLED
        ucr_call_material<UcrScenePrograms>(ucr_scene_key(scene), textures, params.frame,
                                            UCR_SURFACE_ARGUMENT(surface, hit, origin), hit.t, direction, rayDiff,
                                            coneRadius, material.flags, material.codeOffset, material.codeCount,
                                            material.constOffset, slots);
#else
        ucr_run_material<UcrScenePrograms>(scene, textures, params.frame, surface, hit.t, direction, rayDiff,
                                           coneRadius, material.flags, material.codeOffset, material.codeCount,
                                           material.constOffset, slots);
#endif
        return;
    }
#endif
    ucr_call_material<UcrInterpreted>(ucr_scene_key(scene), textures, params.frame,
                                      UCR_SURFACE_ARGUMENT(surface, hit, origin), hit.t, direction, rayDiff,
                                      coneRadius, material.flags, material.codeOffset, material.codeCount,
                                      material.constOffset, slots);
}

// The opacity a material's program gives a cut-out at a hit of a shadow ray. A function of its own for
// the inputs it needs to run the program, of which it returns one.
template <typename Textures>
ucr_device_call_fn float ucr_opacity_at(UCR_CALLED_PARAMETERS, float hitT, float hitU, float hitV, uint32_t hitInstance,
                                        uint32_t hitPrimitive, ucr_float3 origin, ucr_float3 direction)
{
    UCR_CALLED_SCENE
    UcrHit hit;
    hit.t = hitT;
    hit.u = hitU;
    hit.v = hitV;
    hit.instance = hitInstance;
    hit.primitive = hitPrimitive;
    hit.hit = true;
    const UcrMaterialGpu material = scene.materials[scene.instances[hit.instance].material];
    const UcrSurface surface = ucr_surface_at(scene, hit, origin, direction);
    float slots[UCR_SLOT_STORAGE];
    for (int k = 0; k < UCR_SLOT_STORAGE; ++k)
        slots[k] = material.slots[k];
    ucr_material_inputs(params, scene, textures, surface, hit, origin, direction, nullptr, 0.0f, material, slots);
    return slots[UCR_SLOT_GEOMETRY_OPACITY];
}

// The fraction of light a shadow ray carries over tMax where the light's shadows fade out over the
// last part of it, falloff, by the power of gamma (UsdLux's shadow:falloff): a surface shadows by
// how far before the end it is, all of the light before the falloff and none of it at the end. The
// nearest surface is the one that shadows most, so the ray ends at the first that lets nothing through.
template <typename Tracer, typename Textures>
ucr_device_fn float ucr_fading_shadow_transmittance(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                                   ucr_private Tracer& tracer, ucr_private Textures& textures,
                                                   ucr_float3 origin, ucr_float3 direction, float tMax,
                                                   uint32_t mask, float falloff, float gamma)
{
    UCR_STAT(ucr_stats_of(tracer), shadowRays);
    float transmittance = 1.0f;
    for (uint32_t i = 0; i <= UCR_MAX_PASS_THROUGH; ++i)
    {
        UCR_STAT(ucr_stats_of(tracer), shadowNearestRays);
        const UcrHit hit = tracer.intersect(origin, direction, tMax, mask);
        if (!hit.hit)
            return transmittance;
        const float strength = pow(clamp((tMax - hit.t) / falloff, 0.0f, 1.0f), gamma);
        const UcrMaterialGpu material = scene.materials[scene.instances[hit.instance].material];
        float opacity = 1.0f;
        if (ucr_feature_cutouts && (material.flags & UCR_MATERIAL_HAS_OPACITY) != 0u)
        {
            opacity = material.slots[UCR_SLOT_GEOMETRY_OPACITY];
            if (ucr_feature_material_code && material.codeCount > 0u)
            {
                UCR_STAT(ucr_stats_of(tracer), opacityPrograms);
                opacity = ucr_opacity_at<Textures>(UCR_CALLED_ARGUMENTS(params, scene, textures), hit.t, hit.u, hit.v,
                                                   hit.instance, hit.primitive, origin, direction);
            }
            opacity = clamp(opacity, 0.0f, 1.0f);
        }
        transmittance *= 1.0f - opacity * strength;
        if (!(opacity < 1.0f) || !(transmittance > 0.0f))
            return transmittance;
        const ucr_float3 p = origin + direction * hit.t;
        origin = ucr_offset_origin(p, direction);
        tMax -= length(origin - p) + hit.t;
        if (!(tMax > 0.0f))
            return transmittance;
    }
    return transmittance;
}

// The fraction of light a shadow ray carries over tMax: 0 behind an opaque surface, else the
// product of the transparencies of the cut-outs it passes. shadowLight is the light when it has
// shadow controls (UCR_LIGHT_SHADOW_CONTROLS), UCR_NO_EMITTER otherwise: nothing further from the
// ray's start than that light's shadow distance shadows it.
template <typename Tracer, typename Textures>
ucr_device_fn float ucr_shadow_transmittance(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                            ucr_private Tracer& tracer, ucr_private Textures& textures,
                                            ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask,
                                            uint32_t shadowLight)
{
    if (ucr_ablated(UCR_ABLATE_NO_SHADOW_RAYS))
        return 1.0f;
    if (ucr_feature_light_links && shadowLight != UCR_NO_EMITTER)
    {
        const UcrLightGpu light = scene.lights[shadowLight];
        tMax = min(tMax, light.shadowDistance);
        if (!(tMax > 0.0f))
            return 1.0f;
        if (light.shadowFalloff > 0.0f)
            return ucr_fading_shadow_transmittance(params, scene, tracer, textures, origin, direction, tMax, mask,
                                                   light.shadowFalloff, light.shadowFalloffGamma);
    }
    UCR_STAT(ucr_stats_of(tracer), shadowRays);
    // Most shadow rays are clear; the any-hit query says so fastest.
    if (!tracer.occluded(origin, direction, tMax, mask))
        return 1.0f;
    if (!ucr_feature_cutouts || (params.flags & UCR_FRAME_HAS_CUTOUTS) == 0u)
        return 0.0f;
    float transmittance = 1.0f;
    for (uint32_t i = 0; i <= UCR_MAX_PASS_THROUGH; ++i)
    {
        UCR_STAT(ucr_stats_of(tracer), shadowNearestRays);
        const UcrHit hit = tracer.intersect(origin, direction, tMax, mask);
        if (!hit.hit)
            return transmittance;
        const UcrMaterialGpu material = scene.materials[scene.instances[hit.instance].material];
        if ((material.flags & UCR_MATERIAL_HAS_OPACITY) == 0u)
            return 0.0f;
        float opacity = material.slots[UCR_SLOT_GEOMETRY_OPACITY];
        if (ucr_feature_material_code && material.codeCount > 0u)
        {
            UCR_STAT(ucr_stats_of(tracer), opacityPrograms);
            opacity = ucr_opacity_at<Textures>(UCR_CALLED_ARGUMENTS(params, scene, textures), hit.t, hit.u, hit.v,
                                               hit.instance, hit.primitive, origin, direction);
        }
        transmittance *= 1.0f - clamp(opacity, 0.0f, 1.0f);
        if (!(transmittance > 0.0f))
            return 0.0f;
        const ucr_float3 p = origin + direction * hit.t;
        origin = ucr_offset_origin(p, direction);
        tMax -= length(origin - p) + hit.t;
        if (!(tMax > 0.0f))
            return transmittance;
    }
    return 0.0f;
}

// What arrives of a light whose shadow ray carries clear of it: with shadow controls, where it is
// shadowed, still the share its shadow colour says (UsdLux's shadow:color).
ucr_device_fn ucr_float3 ucr_shadowed(ucr_in(UcrSceneView) scene, uint32_t shadowLight, float clear)
{
    ucr_float3 arrives = ucr_make_float3(clear, clear, clear);
    if (ucr_feature_light_links && shadowLight != UCR_NO_EMITTER)
        arrives += ucr_light_vec(scene.lights[shadowLight].shadowColor) * (1.0f - clear);
    return arrives;
}

// The point u0, u1 on a light, by its index in the scene or that of an emitter, as a sample from p;
// pdf 0 when there is none. What shadows the light and what it is in a light path go to shadowMask
// and lightEnd.
template <typename Textures>
ucr_device_fn UcrLightSample ucr_sample_light(ucr_in(UcrSceneView) scene, ucr_private Textures& textures, uint32_t l,
                                              uint32_t emitter, ucr_float3 p, uint32_t receiverMask, float u0,
                                              float u1, ucr_private uint32_t& shadowMask,
                                              ucr_private uint32_t& lightEnd)
{
    UcrLightSample ls;
    ls.pdf = 0.0f;
    ls.delta = false;
    ls.distance = UCR_LIGHT_INFINITE;
    ls.direction = ucr_make_float3(0.0f, 0.0f, 1.0f);
    ls.radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ls.diffuse = ls.specular = 1.0f;
    ls.shadowLight = UCR_NO_EMITTER;
    if (l == UCR_NO_EMITTER)
    {
        if (ucr_feature_emitters)
            ls = ucr_triangle_sample(scene, scene.emitters[emitter], p, u0, u1);
        ls.diffuse = ls.specular = 1.0f;
        ls.shadowLight = UCR_NO_EMITTER;
        return ls;
    }
    const UcrLightGpu light = scene.lights[l];
    if (ucr_feature_light_links && (light.lightLinkMask & receiverMask) == 0u)
        ls.pdf = 0.0f;  // not linked to this surface
    else if (ucr_light_is(light, UCR_LIGHT_DOME))
        ls = ucr_dome_sample(light, scene.lightData, textures, u0, u1);
    else
    {
        ls = ucr_light_sample(light, scene.lightData, p, u0, u1);
        if (ls.pdf > 0.0f && ucr_light_textured(light))
            ls.radiance = ls.radiance * ucr_light_texture(light, textures, p + ls.direction * ls.distance);
    }
    ls.diffuse = ucr_feature_light_response ? light.diffuse : 1.0f;
    ls.specular = ucr_feature_light_response ? light.specular : 1.0f;
    ls.shadowLight =
        ucr_feature_light_links && (light.flags & UCR_LIGHT_SHADOW_CONTROLS) != 0u ? l : UCR_NO_EMITTER;
    shadowMask = ucr_feature_light_links ? light.shadowLinkMask : UCR_LINK_ALL;
    lightEnd = ucr_light_end(light);
    return ls;
}

// One light for next event estimation at p, and a point on it. The probability of the light goes to
// pickPdf.
template <typename Textures>
ucr_device_fn UcrLightSample ucr_sample_a_light(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                                ucr_private Textures& textures, ucr_in(UcrLightPicker) picker,
                                                ucr_float3 p, ucr_float3 n, bool twoSided, uint32_t receiverMask,
                                                ucr_private UcrRng& rng, ucr_private float& pickPdf,
                                                ucr_private uint32_t& shadowMask, ucr_private uint32_t& lightEnd)
{
    // The pick and the point on the light, stratified together.
    float uPick, u0, u1;
    ucr_rng_next3(rng, uPick, u0, u1);
    UCR_STAT(ucr_stats_of(textures), lightSamples);
    const UcrLightPick pick = ucr_pick_light(picker, p, n, twoSided, uPick);
    pickPdf = pick.pdf;
    if (pick.pdf > 0.0f)
        return ucr_sample_light(scene, textures, pick.light, pick.emitter, p, receiverMask, u0, u1, shadowMask, lightEnd);
    UcrLightSample ls;
    ls.pdf = 0.0f;
    ls.delta = false;
    ls.distance = UCR_LIGHT_INFINITE;
    ls.direction = ucr_make_float3(0.0f, 0.0f, 1.0f);
    ls.radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ls.diffuse = ls.specular = 1.0f;
    ls.shadowLight = UCR_NO_EMITTER;
    return ls;
}

// The better of two lights for next event estimation at a surface that lets nothing through: each is
// taken as often as it is worth, by what the surface would reflect of it without shadows, so of a light
// near by and one far off, or two sides of one, it is mostly the one that matters. reciprocal is what
// the light is to be multiplied by, in place of 1 / (pickPdf * pdf).
// The picks, the points and which is taken are one point of a sequence, so that a pixel's samples are
// spread over all of them together: with numbers from others for the second and for which, scenes of a few
// large lights had more noise than with one light. (Resampled importance sampling, Talbot et al. 2005.)
template <typename Textures>
ucr_device_fn UcrLightSample ucr_better_light(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                              ucr_private Textures& textures, ucr_in(UcrLightPicker) picker,
                                              UcrReusePoint at, ucr_private UcrRng& rng, ucr_private float& pickPdf,
                                              ucr_private float& reciprocal, ucr_private uint32_t& shadowMask,
                                              ucr_private uint32_t& lightEnd)
{
    float uPick, u0, u1, take;
    ucr_rng_at4(rng, rng.dimension++, uPick, u0, u1, take);
    UcrLightSample ls;
    ls.pdf = 0.0f;
    ls.delta = false;
    ls.distance = UCR_LIGHT_INFINITE;
    ls.direction = ucr_make_float3(0.0f, 0.0f, 1.0f);
    ls.radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
    ls.diffuse = ls.specular = 1.0f;
    ls.shadowLight = UCR_NO_EMITTER;
    pickPdf = 0.0f;
    float sum = 0.0f, target = 0.0f;
    const bool few = ucr_few_emitters(picker);
    // Set where they are not used either: a compiler keeps what is not from the bounce before, and a thread
    // carries it across the ray.
    UcrLightPick first, second;
    first.light = first.emitter = second.light = second.emitter = UCR_NO_EMITTER;
    first.pdf = second.pdf = 0.0f;
    if (few)
        ucr_pick_two_of_few(picker, at.position, at.normal, uPick, first, second);
    // As a loop, Apple's compiler gets it wrong in the kernels of the deep bounces' pass (survivors.h):
    // now and then groups of 32 pixels had other values, in another place every time (deep_pass_test).
#if defined(UCR_TARGET_METAL)
    _Pragma("clang loop unroll(full)")
#endif
    for (uint32_t i = 0u; i < 2u; ++i)
    {
        UCR_STAT(ucr_stats_of(textures), lightSamples);
        const UcrLightPick pick =
            few ? (i == 0u ? first : second)
                : ucr_pick_light(picker, at.position, at.normal, false, min(0.5f * (float(i) + uPick), 0.99999994f));
        if (pick.pdf > 0.0f)
        {
            // The second one's point is half a light away in both directions.
            if (i > 0u)
            {
                u0 += u0 < 0.5f ? 0.5f : -0.5f;
                u1 += u1 < 0.5f ? 0.5f : -0.5f;
            }
            uint32_t mask = UCR_LINK_ALL, end = UCR_LPE_END_EMISSION;
            const UcrLightSample one =
                ucr_sample_light(scene, textures, pick.light, pick.emitter, at.position, at.linkMask,
                                 u0, u1, mask, end);
            const float t = ucr_reuse_target(at, one), w = t / pick.pdf;
            if (w > 0.0f)
            {
                sum += w;
                const float chance = w / sum;
                if (take < chance)
                {
                    ls = one;
                    pickPdf = pick.pdf;
                    target = t;
                    shadowMask = mask;
                    lightEnd = end;
                    take = take / chance;
                }
                else
                    take = (take - chance) / (1.0f - chance);
                take = min(take, 0.99999994f);
            }
        }
    }
    reciprocal = target > 0.0f ? sum / (2.0f * target * ls.pdf) : 0.0f;
    return ls;
}

// A reservoir's sample at a point that need not be its own.
template <typename Textures>
ucr_device_fn UcrLightSample ucr_reused_light(ucr_in(UcrSceneView) scene, ucr_private Textures& textures,
                                              uint32_t light, float u0, float u1, ucr_float3 p, uint32_t receiverMask,
                                              ucr_private uint32_t& shadowMask, ucr_private uint32_t& lightEnd)
{
    const bool infinite = (light & UCR_REUSE_INFINITE) != 0u;
    const uint32_t l = infinite ? light & ~UCR_REUSE_INFINITE : scene.emitters[light].light;
    return ucr_sample_light(scene, textures, l, light, p, receiverMask, u0, u1, shadowMask, lightEnd);
}

template <typename Textures>
ucr_device_fn float ucr_reused_target(ucr_in(UcrSceneView) scene, ucr_private Textures& textures, UcrReusePoint at,
                                      uint32_t light, float u0, float u1)
{
    uint32_t mask, end;
    return ucr_reuse_target(at, ucr_reused_light(scene, textures, light, u0, u1, at.position, at.linkMask, mask, end));
}

// The light sample a pixel takes, of new ones and those of the frame before (kernel/integrator/reuse.h),
// kept for the next frame as well. objectPosition is the point in its instance, which may have moved.
template <typename Textures>
ucr_device_fn UcrReuseChoice ucr_choose_light(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                              ucr_private Textures& textures, ucr_in(UcrLightPicker) picker,
                                              UcrReusePoint at,
                                              ucr_float3 objectPosition, uint32_t instance, ucr_private UcrRng& rng)
{
    const UcrReuseView reuse = scene.reuse;
    uint32_t state = (reuse.x + reuse.y * params.width) * 2654435761u ^ params.sampleIndex * 3266489917u ^ params.seed;
    ucr_reuse_random(state);

    UcrReuseChoice chosen;
    chosen.light = UCR_REUSE_NO_LIGHT;
    chosen.u0 = chosen.u1 = chosen.weight = 0.0f;
    float target = 0.0f, sum = 0.0f;
    // New ones. Their picks are stratified over [0, 1) together.
    float uPick, u0, u1;
    ucr_rng_next3(rng, uPick, u0, u1);
    for (uint32_t i = 0; i < reuse.candidates; ++i)
    {
        if (i > 0u)
        {
            u0 = ucr_reuse_random(state);
            u1 = ucr_reuse_random(state);
        }
        const float pickAt = min((float(i) + uPick) / float(reuse.candidates), 0.99999994f);
        const UcrLightPick pick = ucr_pick_light(picker, at.position, at.normal, false, pickAt);
        if (!(pick.pdf > 0.0f))
            continue;
        const uint32_t light = pick.emitter != UCR_NO_EMITTER ? pick.emitter : pick.light | UCR_REUSE_INFINITE;
        const float t = ucr_reused_target(scene, textures, at, light, u0, u1);
        const float w = t / (pick.pdf * float(reuse.candidates));
        sum += w;
        if (w > 0.0f && ucr_reuse_random(state) * sum < w)
        {
            chosen.light = light;
            chosen.u0 = u0;
            chosen.u1 = u1;
            target = t;
        }
    }
    float count = 1.0f;

    if (reuse.history != 0u)
    {
        // Where this point was in the frame before.
        ucr_float3 before = at.position;
        if (instance < params.previousInstanceCount)
        {
            const UcrInstanceGpu now = scene.instances[instance], then = reuse.previousInstances[instance];
            if (now.primId == then.primId && now.instanceId == then.instanceId)
                before = ucr_instance_point(then, objectPosition);
        }
        float clipW = 1.0f;
        const ucr_float3 clip = ucr_transform_point_rows(params.previousWorldToClip, before, clipW);
        const float px = (clip.x - params.ndcOffset[0]) / params.ndcScale[0];
        const float py = (clip.y - params.ndcOffset[1]) / params.ndcScale[1];

        // First who takes part, as every weight depends on the counts of all.
        UcrReservoir others[UCR_REUSE_MOST];
        uint32_t found = 0;
        float total = 0.0f;
        const float turn = ucr_reuse_random(state) * 2.0f * UCR_PI;
        const float nearby = 0.02f * length(at.position - at.eye);
        for (uint32_t k = 0; k < min(reuse.neighbours + 1u, UCR_REUSE_MOST) && clipW > 0.0f; ++k)
        {
            float dx = 0.0f, dy = 0.0f;
            if (k > 0u)
            {
                const float a = turn + 2.399963f * float(k);
                const float r = reuse.radius * sqrt((float(k) - ucr_reuse_random(state)) / float(reuse.neighbours));
                dx = r * cos(a);
                dy = r * sin(a);
            }
            const int x = int(floor(px + dx)), y = int(floor(py + dy));
            if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
                continue;
            const UcrReservoir other = reuse.before[uint32_t(y) * params.width + uint32_t(x)];
            if (!(other.count > 0.0f))
                continue;
            // Of a surface that is much like this one; whatever sample it has plays no part in that.
            const ucr_float3 apart = ucr_make_float3(other.position[0], other.position[1], other.position[2]) - before;
            if (dot(ucr_unpack_direction(other.normal), at.normal) < 0.9f || fabs(dot(apart, at.normal)) > nearby ||
                fabs(other.roughness - at.roughness) > 0.2f)
                continue;
            others[found] = other;
            others[found].count = min(other.count, reuse.countLimit);
            total += others[found].count;
            ++found;
        }

        if (found > 0u)
        {
            const float all = total + count;
            // The new sample's share, where each of the others could have found it as well.
            float share = count / all;
            if (target > 0.0f)
                for (uint32_t k = 0; k < found; ++k)
                {
                    const float there = ucr_reused_target(scene, textures, ucr_reuse_point(others[k]), chosen.light,
                                                          chosen.u0, chosen.u1);
                    share += others[k].count / all * count * target / (total * there + count * target);
                }
            sum *= share;
            for (uint32_t k = 0; k < found; ++k)
            {
                const UcrReservoir other = others[k];
                if (!(other.weight > 0.0f))
                    continue;
                const float here = ucr_reused_target(scene, textures, at, other.light, other.u0, other.u1);
                const float part = other.count / all * total * other.target / (total * other.target + count * here);
                const float w = part * here * other.weight;
                sum += w;
                if (w > 0.0f && ucr_reuse_random(state) * sum < w)
                {
                    chosen.light = other.light;
                    chosen.u0 = other.u0;
                    chosen.u1 = other.u1;
                    target = here;
                }
            }
            count = min(all, reuse.countLimit);
        }
    }
    chosen.weight = target > 0.0f && isfinite(sum) ? sum / target : 0.0f;

    UcrReservoir keep;
    for (int k = 0; k < 3; ++k)
        keep.position[k] = at.position[k];
    keep.normal = ucr_pack_direction(at.normal);
    keep.view = ucr_pack_direction(at.view);
    keep.diffuse = at.diffuse;
    keep.specular = at.specular;
    keep.roughness = at.roughness;
    keep.linkMask = at.linkMask;
    keep.light = chosen.light;
    keep.u0 = chosen.u0;
    keep.u1 = chosen.u1;
    keep.weight = chosen.weight;
    keep.target = target;
    keep.count = count;
    keep.pad = 0.0f;
    reuse.now[reuse.y * params.width + reuse.x] = keep;
    return chosen;
}

// A path between two hits, and nothing else: what a GPU's thread carries across every ray it traces.
struct UcrPath
{
    ucr_float3 origin, direction;
    ucr_float3 throughput, radiance;
    // Where the path was last scattered and the normal lights were picked by there, how far
    // along the ray this segment starts (cut-outs pass the ray on), and the pdf of the BSDF
    // sample for MIS against lights it reaches.
    ucr_float3 scatterPoint, scatterNormal;
    uint32_t scatterMask;  // the light linking categories of what scattered it
    float segmentStart, scatterPdf;
    UcrLightResponse response;
    // Glossy filter: glossy surfaces after rough bounces are at least this rough, so that light
    // sampling finds small bright lights in them (caustics as fireflies otherwise).
    float minRoughness;
    float coneWidth, coneSpread;  // the ray's cone, for secondary-bounce mipmapping
    uint32_t bounce, passThrough;
    UcrRng rng;
    // Per-path stochastic RGB wavelengths (nm), sampled lazily on the first dispersive or
    // thin-film surface and kept across all later bounces so refraction stays reciprocal.
    ucr_float3 rgbWavelengths;
    // The medium the path is in: the interior of the last volumetric surface it entered.
    OpenPBR_HomogeneousVolume volume;
    bool inVolume, hasRgbWavelengths, scatterTwoSided;
    // The lamps' light at the point the path was last scattered at was left to next event estimation
    // (ucr_lamps_sampled_alone): its ray does not look for lamps it passes.
    bool lampsSampled;
    bool primary;  // nothing scattered the path yet (cut-outs pass it on unchanged)
};

// Nested dielectrics (docs/ARCHITECTURE.md §7.2): what a path is inside of, where some instance says a
// priority (UCR_FRAME_NESTED). Things that let light in may overlap, as water does the glass it is in, and
// only one of them is there then: the one of the highest rank, and of those of one rank the one the path
// entered last, so that a thing wholly inside another of its rank is there. A surface between two places
// with the same thing in them is no surface: the path passes it (Schmidt and Budge 2002).
//
// So many at a time, in the order the path entered them: an object it has entered twice is there twice,
// until it has left it twice. One more than there is room for is not kept, and its surfaces are then all there.
#define UCR_MEDIA 4u
struct UcrPathMedia
{
    OpenPBR_HomogeneousVolume volume[UCR_MEDIA];  // what light meets inside
    float ior[UCR_MEDIA];                         // and its index of refraction
    uint32_t rank[UCR_MEDIA];                     // ucr_instance_rank
    uint32_t instance[UCR_MEDIA];
    uint32_t count;
};

// An instance's rank among dielectrics that overlap: its priority, 0 when its prim says none.
ucr_device_fn uint32_t ucr_instance_rank(uint32_t flags)
{
    return (flags & UCR_INSTANCE_RANKED) != 0u ? flags >> UCR_INSTANCE_PRIORITY_SHIFT
                                               : uint32_t(UCR_INSTANCE_PRIORITY_ZERO);
}

// The one of them that is there, leaving out the one at `without`; UCR_MEDIA when there is none.
ucr_device_fn uint32_t ucr_media_top(ucr_private const UcrPathMedia& media, uint32_t without)
{
    uint32_t top = UCR_MEDIA;
    for (uint32_t i = 0u; i < media.count; ++i)
        if (i != without && (top == UCR_MEDIA || media.rank[i] >= media.rank[top]))
            top = i;
    return top;
}

// Where an instance is among them, the last time it was entered; UCR_MEDIA when it is not.
ucr_device_fn uint32_t ucr_media_find(ucr_private const UcrPathMedia& media, uint32_t instance)
{
    uint32_t found = UCR_MEDIA;
    for (uint32_t i = 0u; i < media.count; ++i)
        if (media.instance[i] == instance)
            found = i;
    return found;
}

ucr_device_fn void ucr_media_enter(ucr_private UcrPathMedia& media, uint32_t instance, uint32_t rank, float ior,
                                   OpenPBR_HomogeneousVolume volume)
{
    if (media.count >= UCR_MEDIA)
        return;
    media.volume[media.count] = volume;
    media.ior[media.count] = ior;
    media.rank[media.count] = rank;
    media.instance[media.count] = instance;
    ++media.count;
}

ucr_device_fn void ucr_media_leave(ucr_private UcrPathMedia& media, uint32_t index)
{
    if (index >= media.count)
        return;
    --media.count;
    for (uint32_t i = index; i < media.count; ++i)
    {
        media.volume[i] = media.volume[i + 1u];
        media.ior[i] = media.ior[i + 1u];
        media.rank[i] = media.rank[i + 1u];
        media.instance[i] = media.instance[i + 1u];
    }
}

// The radiance cache's vertex, where a path trains it.
struct UcrPathCache
{
    bool on;
    ucr_float3 before, scale;
};

// Path guiding: the camera the grid's cells are sized from, and the vertices that will
// teach it what came back along the directions they took: their cell and direction,
// the luminance gathered by then, and the reciprocal of throughput luminance times pdf.
// The grid learns incident indirect luminance alone, and each shading point multiplies
// the learned vMF mixture analytically by its local cosine hemisphere (guiding.h).
struct UcrPathGuiding
{
    ucr_float3 camera;
    float pixelEstimate;  // of the pixel's luminance, by the samples before
    uint32_t count, vertices;
    uint32_t cells[UCR_GUIDE_VERTICES];
    ucr_float3 directions[UCR_GUIDE_VERTICES];
    float gathered[UCR_GUIDE_VERTICES];
    float scale[UCR_GUIDE_VERTICES];
};

// What only frames with AOVs ask of a path.
struct UcrPathSeen
{
    UcrFollowedGuides guides;
    ucr_float3 lightDiffuse;  // the diffuse lobes' part of UcrNext::light
    uint32_t lightEnd;        // and what gave it, in a light path
    float lobeChoice;
};

// What a hit leaves to its bounce: the light sampled there, once a shadow ray has reached it, and
// how the path left.
struct UcrNext
{
    ucr_float3 light;
    ucr_float3 shadowOrigin, shadowDirection;
    float shadowEnd;
    uint32_t shadowMask;
    uint32_t shadowLight;  // the light when it has shadow controls (UcrLightSample)
    bool lit, above;  // light may come, from the side the geometric normal is on
    bool leaves, goesOn, through, delta, guideVertex;
};

// Which of a composite's surfaces a hit is on, by its slots and a random number, and what the path's
// throughput is to be scaled by for it: the weights may come to more than they cover. A path that is
// inside something leaves it through a surface that lets light in, which is the one it came in by.
ucr_device_fn uint32_t ucr_pick_surface(ucr_private const float* slots, bool inside, float u, ucr_private float& scale)
{
    const uint32_t count = min(uint32_t(slots[UCR_COMPOSITE_SLOT_COUNT]), uint32_t(UCR_COMPOSITE_MAX));
    const uint32_t insides = uint32_t(slots[UCR_COMPOSITE_SLOT_INSIDES]);
    float among = 0.0f, all = 0.0f;
    for (uint32_t i = 0u; i < count; ++i)
    {
        const float weight = max(slots[UCR_COMPOSITE_SLOT_WEIGHTS + i], 0.0f);
        all += weight;
        among += ((insides >> i) & 1u) != 0u ? weight : 0.0f;
    }
    inside = inside && among > 0.0f;
    scale = inside ? 1.0f : all / max(clamp(slots[UCR_SLOT_GEOMETRY_OPACITY], 0.0f, 1.0f), 1e-6f);
    float left = u * (inside ? among : all);
    uint32_t picked = 0u;
    for (uint32_t i = 0u; i < count; ++i)
    {
        const float weight = max(slots[UCR_COMPOSITE_SLOT_WEIGHTS + i], 0.0f);
        if (!(weight > 0.0f) || (inside && ((insides >> i) & 1u) == 0u))
            continue;
        picked = i;
        if (left < weight)
            break;
        left -= weight;
    }
    return picked;
}

// What becomes of a path at a hit.
#define UCR_HIT_PASSED 0u   // it passes on through: nothing was there
#define UCR_HIT_ENDS 1u     // it ends, and takes no light here
#define UCR_HIT_SHOWN 2u    // a debug view has its colour
#define UCR_HIT_GOES_ON 3u  // it takes its light, and goes on
#define UCR_HIT_LAST 4u     // or ends then
#define UCR_HIT_MATTE 5u    // it ends at a matte surface: a hole in the image

// A path's hit: its surface, material, light sample and closure, and the path set up to go on. All of
// that is some hundred numbers, none of which is needed once it returns; so on OptiX, in a scene whose
// closures are calls, this is one too (UCR_HIT_CALLED), and they are on the stack of a function that has returned
// before the next ray is traced. A thread carries its stack across every ray: 256 bytes more of it cost
// 1 to 3 ms a sample (docs/PERFORMANCE_PLAN.md, phase 1).
#ifndef ucr_device_hit_fn
#define ucr_device_hit_fn ucr_device_fn
#endif
// Whether a kernel may have some feature at all. What only that feature uses is null for a hit
// otherwise, so that it need not be on the stack.
#ifndef ucr_may_have
#define ucr_may_have(bits) true
#endif
template <typename Textures>
ucr_device_hit_fn uint32_t ucr_shade_hit(UCR_CALLED_PARAMETERS, float hitT, float hitU, float hitV,
                                         uint32_t hitInstance, uint32_t hitPrimitive, bool writeAovs,
                                         ucr_private UcrPath& path, ucr_private UcrNext& next,
                                         ucr_private const UcrRayDiff* rayDiff, ucr_private UcrPathCache* cacheOrNull,
                                         ucr_private UcrPathGuiding* guidingOrNull, ucr_private UcrPathSeen* seenOrNull,
                                         ucr_private UcrPrimaryAovs* aovsOrNull, ucr_private UcrAovPixel* aovOrNull,
                                         ucr_private UcrPathMedia* mediaOrNull)
{
    UCR_CALLED_SCENE
    ucr_private UcrPathMedia& media = *mediaOrNull;
    const bool nested = ucr_feature_nested && (params.flags & UCR_FRAME_NESTED) != 0u;
    ucr_private UcrPathCache& cache = *cacheOrNull;
    ucr_private UcrPathGuiding& guiding = *guidingOrNull;
    ucr_private UcrPathSeen& seen = *seenOrNull;
    ucr_private UcrPrimaryAovs& aovs = *aovsOrNull;
    ucr_private UcrAovPixel& aov = *aovOrNull;
    UcrHit hit;
    hit.t = hitT;
    hit.u = hitU;
    hit.v = hitV;
    hit.instance = hitInstance;
    hit.primitive = hitPrimitive;
    hit.hit = true;
    const UcrLightPicker picker = ucr_light_picker(params, scene);
    const uint32_t bounceBase = 16u + path.bounce * 16u;
    const float clampHere = path.bounce >= 2u ? params.clampIndirect : 0.0f;
    const bool guideTraining = params.sampleIndex < UCR_GUIDE_TRAIN_SAMPLES;
    // All of it, however the hit ends: what is left unset on one way through is carried on every other.
    next.light = next.shadowOrigin = next.shadowDirection = ucr_make_float3(0.0f, 0.0f, 0.0f);
    next.shadowEnd = 0.0f;
    next.shadowMask = UCR_LINK_ALL;
    next.shadowLight = UCR_NO_EMITTER;
    next.lit = next.above = next.leaves = next.goesOn = next.through = next.delta = next.guideVertex = false;

    UcrSurface surface = ucr_surface_at(scene, hit, path.origin, path.direction);
    if (ucr_ablated(UCR_TWICE_SURFACE) && ucr_bench_runs(params))
    {
        // Benchmarks only (kernel/util/bench.h): the same hit again, through indices the
        // compiler cannot know are the same, so that the triangle is read a second time.
        UcrHit hitAgain = hit;
        hitAgain.instance += ucr_bench_zero(params);
        hitAgain.primitive += ucr_bench_zero(params);
        const UcrSurface again = ucr_surface_at(scene, hitAgain, path.origin, path.direction * ucr_bench_one(params));
        if (ucr_bench_always(params))
            surface = again;
    }
    UcrMaterialGpu material = scene.materials[surface.material];
    bool isHair = false;
    const float hitConeRadius = path.coneWidth + path.coneSpread * hit.t;

    // The material's inputs: folded constants, then the program for what varies. A composite's say how much
    // is there and of which of its surfaces, and then those of the one that is picked follow.
    float slots[UCR_SLOT_STORAGE];
    UCR_STAT_AT(ucr_stats_of(textures), surfaceHits, path.bounce);
    for (uint32_t turn = 0u; turn < 2u; ++turn)
    {
        for (int i = 0; i < UCR_SLOT_STORAGE; ++i)
            slots[i] = material.slots[i];

        // A Chiang hair BSDF already accounts for internal fiber bounces; a ray that emerges
        // inside a curved hair cylinder and grazes its back wall passes through transparently.
        // After the slots, though it needs none: as the first thing in this loop it crashes Apple's
        // compiler in one in six kernels with hair (tests/hair_pipelines_test.mm). Ahead of the loop it
        // compiles, but dispersive glass then came out different from run to run (metal_bsdf_sync_test).
        isHair = ucr_feature_hair && (material.flags & UCR_MATERIAL_HAIR) != 0u;
        if (isHair && !surface.frontFacing && surface.curveRadius > 0.0f)
        {
            path.origin = ucr_offset_origin(surface.position, path.direction);
            return UCR_HIT_PASSED;
        }

        if (ucr_feature_material_code && material.codeCount > 0u && !ucr_ablated(UCR_ABLATE_NO_MATERIAL_CODE))
        {
            UCR_STAT(ucr_stats_of(textures), materialPrograms);
            UCR_STAT_ADD(ucr_stats_of(textures), materialInstructions, material.codeCount);
            ucr_material_inputs(params, scene, textures, surface, hit, path.origin, path.direction, rayDiff,
                                hitConeRadius, material, slots);
        }

        // Cut-outs: the path passes through with the probability of transparency.
        if (ucr_feature_cutouts && (material.flags & UCR_MATERIAL_HAS_OPACITY) != 0u)
        {
            const float opacity = clamp(slots[UCR_SLOT_GEOMETRY_OPACITY], 0.0f, 1.0f);
            if (opacity < 1.0f && ucr_rng_at(path.rng, bounceBase + 6u + path.passThrough * 0x10000u) >= opacity)
            {
                path.origin = ucr_offset_origin(surface.position, -surface.geometricNormal);
                return UCR_HIT_PASSED;
            }
        }

        if (!ucr_feature_composites || (material.flags & UCR_MATERIAL_COMPOSITE) == 0u)
            break;
        float scale = 1.0f;
        const uint32_t picked = ucr_pick_surface(slots, path.inVolume && !surface.frontFacing,
                                                 ucr_rng_at(path.rng, bounceBase + 7u + path.passThrough * 0x10000u),
                                                 scale);
        path.throughput *= scale;
        material = scene.materials[surface.material + 1u + picked];
    }

    if (path.primary)
        path.scatterPoint = surface.position;  // what the camera sees, however the path fares here

    if (ucr_feature_debug_views && params.debugView != UCR_DEBUG_VIEW_NONE &&
        params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT)
    {
        UCR_STAT_END(ucr_stats_of(textures), UCR_STAT_END_OTHER, path.bounce);
        if (params.debugView == UCR_DEBUG_VIEW_SHADING_NORMAL)
            path.radiance = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_NORMAL, surface.shadingNormal) * 0.5f +
                            ucr_make_float3(0.5f, 0.5f, 0.5f);
        else if (params.debugView == UCR_DEBUG_VIEW_GEOMETRIC_NORMAL)
            path.radiance = surface.geometricNormal * 0.5f + ucr_make_float3(0.5f, 0.5f, 0.5f);
        else if (isHair)
            path.radiance = ucr_slot3(slots, UCR_HAIR_SLOT_TINT_R) *
                            exp(-max(ucr_slot3(slots, UCR_HAIR_SLOT_ABSORPTION), ucr_make_float3(0.0f, 0.0f, 0.0f)));
        else
            path.radiance = ucr_slot3(slots, UCR_SLOT_BASE_COLOR);
        return UCR_HIT_SHOWN;
    }

    ucr_float3 wo = -path.direction;
    ucr_float3 n = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_NORMAL, surface.shadingNormal);
    if (dot(n, surface.geometricNormal) < 0.0f)
        n = -n;
    // Where the shading normal faces away from the viewer (silhouettes of coarse meshes,
    // steep normal maps) the geometric normal takes over.
    if (dot(n, wo) <= 1e-4f)
        n = surface.geometricNormal;
    // Seen from the other side, what is a mirror sends light back to where it came from.
    if ((material.flags & UCR_MATERIAL_RETROREFLECTIVE) != 0u)
        wo = n * (2.0f * dot(n, wo)) - wo;

    // A matte surface is a hole in the image, where it is all the same.
    if (ucr_feature_camera_visibility && path.primary &&
        (scene.instances[surface.instance].flags & UCR_INSTANCE_MATTE) != 0u)
    {
        if (ucr_feature_interactive || ucr_feature_aovs)
        {
            aovs.position = surface.position;
            aovs.objectPosition = surface.objectPosition;
            aovs.instance = surface.instance;
            aovs.normal = n;
            aovs.diffuseAlbedo = aovs.specularAlbedo = ucr_make_float3(0.0f, 0.0f, 0.0f);
            aovs.roughness = 1.0f;
            aovs.noiseFree = 1.0f;
            if (ucr_feature_aovs)
                ucr_write_surface_aovs(scene, surface, aovs, aovs.diffuseAlbedo, writeAovs, aov, true);
        }
        return UCR_HIT_MATTE;
    }

    const ucr_float3 t = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_TANGENT, surface.tangent);

    ucr_float3 toLight = ucr_make_float3(0.0f, 0.0f, 1.0f);
    float lightDistance = UCR_LIGHT_INFINITE;
    const uint32_t receiverMask = scene.instances[surface.instance].linkMask;
    uint32_t shadowMask = UCR_LINK_ALL;
    uint32_t shadowLight = UCR_NO_EMITTER;
    uint32_t lightEnd = UCR_LPE_END_EMISSION;
    if (ucr_feature_aovs)
        seen.lightDiffuse = ucr_make_float3(0.0f, 0.0f, 0.0f);

    ucr_float3 wi = ucr_make_float3(0.0f, 0.0f, 1.0f);
    ucr_float3 sampleWeight = ucr_make_float3(0.0f, 0.0f, 0.0f);
    float pdf = 0.0f;
    OpenPBR_BsdfLobeType lobe = OpenPBR_BsdfLobeTypeNone;
    OpenPBR_DiffuseSpecular scattered = openpbr_make_zero_diffuse_specular();
    bool volumetric = false;
    bool transmissive = isHair;
    bool lampsSampled = false;
    // Light that gets out of the surface here was scattered inside it.
    const bool subsurface = path.inVolume && path.response.kind == UCR_RESPONSE_SUBSURFACE;
    bool enteredVolume = false;
    OpenPBR_HomogeneousVolume nextVolume = path.volume;
    // Nested dielectrics: where the object is among what the path is in when this is a way out of it, and
    // its rank and the index of refraction of its inside.
    uint32_t ownMedium = UCR_MEDIA, mediumRank = uint32_t(UCR_INSTANCE_PRIORITY_ZERO);
    float mediumIor = OpenPBR_VacuumIor;
    uint32_t guideCell = UCR_GUIDE_NO_CELL;
    float bounceRoughness = 1.0f;

    if (isHair)
    {
        const UcrChiangHairPrepared hair = ucr_chiang_hair_prepare(slots, n, t, wo, path.minRoughness);
        if ((ucr_feature_interactive || ucr_feature_aovs) && path.primary)
        {
            aovs.position = surface.position;
            aovs.objectPosition = surface.objectPosition;
            aovs.instance = surface.instance;
            const ucr_float3 diffuseAlbedo = ucr_hair_guides(hair, n, aovs);
            if (ucr_feature_aovs)
            {
                ucr_write_surface_aovs(scene, surface, aovs, diffuseAlbedo, writeAovs, aov);
                ucr_follow_guides(seen.guides, aovs, true, aov);
            }
        }
        else if (ucr_feature_interactive && aovs.mirror && path.bounce == 1u)
        {
            UcrPrimaryAovs mirrored = aovs;
            ucr_hair_guides(hair, n, mirrored);
            ucr_mirror_guides(mirrored, surface, aovs);
        }
        else if (ucr_feature_aovs && seen.guides.on)
        {
            UcrPrimaryAovs mirrored = aovs;
            ucr_hair_guides(hair, n, mirrored);
            ucr_follow_guides(seen.guides, mirrored, false, aov);
        }

        float emissionWeight = 1.0f;
        if (ucr_feature_emitters && !path.primary && path.scatterPdf > 0.0f && ucr_luminance(hair.emission) > 0.0f)
        {
            const uint32_t offset = scene.instances[surface.instance].emitterOffset;
            if (offset != UCR_NO_EMITTER)
            {
                const float pick = ucr_emitter_pick_pdf(picker, offset + surface.primitive, path.scatterPoint,
                                                        path.scatterNormal, path.scatterTwoSided);
                const float lightPdf = ucr_triangle_pdf(scene, surface.instance, surface.primitive, path.direction,
                                                        path.segmentStart + hit.t);
                emissionWeight = ucr_power_heuristic(
                    path.scatterPdf,
                    pick * lightPdf * float(ucr_light_candidates(params, path.scatterTwoSided)));
            }
        }
        const ucr_float3 emitted = ucr_clamp_indirect(path.throughput * hair.emission * emissionWeight, clampHere);
        path.radiance += emitted;
        if (ucr_feature_aovs)
            aov.add(emitted, UCR_LPE_END_EMISSION);
        if (path.bounce == params.maxBounces)
        {
            UCR_STAT_END(ucr_stats_of(textures), UCR_STAT_END_DEPTH, path.bounce);
            return UCR_HIT_ENDS;
        }

        if (params.infiniteLightCount + params.emitterCount > 0u && !ucr_ablated(UCR_ABLATE_NO_NEE))
        {
            path.rng.dimension = bounceBase + 0u;
            float pickPdf = 0.0f;
            const UcrLightSample ls = ucr_sample_a_light(params, scene, textures, picker, surface.position, n, true,
                                                         receiverMask, path.rng, pickPdf, shadowMask, lightEnd);
            toLight = ls.direction;
            lightDistance = ls.distance;
            shadowLight = ls.shadowLight;
            if (ls.pdf > 0.0f)
            {
                // All of hair counts as specular, as it does for light path expressions.
                const ucr_float3 f = ucr_chiang_hair_eval(hair, toLight) * ls.specular;
                if (ucr_luminance(f) > 0.0f && ucr_luminance(ls.radiance) > 0.0f)
                {
                    float w = 1.0f;
                    if (!ls.delta && shadowMask == UCR_LINK_ALL && shadowLight == UCR_NO_EMITTER)
                        w = ucr_power_heuristic(pickPdf * ls.pdf, ucr_chiang_hair_pdf(hair, toLight));
                    next.light = path.throughput * f * ls.radiance * (w / (pickPdf * ls.pdf));
                }
            }
        }

        float r0, r1, r2;
        ucr_rng_at3(path.rng, bounceBase + 1u, r0, r1, r2);
        UCR_STAT(ucr_stats_of(textures), hairSamples);
        ucr_chiang_hair_sample(hair, ucr_make_float3(r0, r1, r2), wi, sampleWeight, pdf);
        lobe = OpenPBR_BsdfLobeTypeGlossy;
        scattered.specular = sampleWeight;
        bounceRoughness = clamp(sqrt(hair.v[0]), 0.0f, 1.0f);
    }
    else if (ucr_ablated(UCR_ABLATE_LAMBERT))
    {
        // Benchmarks only (kernel/util/bench.h): a Lambert surface of the base colour, to time the
        // path tracer without OpenPBR. It does not glow and lets nothing through.
        const ucr_float3 albedo = ucr_slot3(slots, UCR_SLOT_BASE_COLOR) * slots[UCR_SLOT_BASE_WEIGHT];
        if (path.bounce == params.maxBounces)
            return UCR_HIT_ENDS;
        if (params.infiniteLightCount + params.emitterCount > 0u && !ucr_ablated(UCR_ABLATE_NO_NEE))
        {
            path.rng.dimension = bounceBase + 0u;
            float pickPdf = 0.0f;
            const UcrLightSample ls = ucr_sample_a_light(params, scene, textures, picker, surface.position, n, false,
                                                         receiverMask, path.rng, pickPdf, shadowMask, lightEnd);
            toLight = ls.direction;
            lightDistance = ls.distance;
            shadowLight = ls.shadowLight;
            const float cosine = dot(toLight, n);
            if (ls.pdf > 0.0f && cosine > 0.0f && dot(toLight, surface.geometricNormal) > 0.0f &&
                ucr_luminance(ls.radiance) > 0.0f)
            {
                const float w = ls.delta || shadowMask != UCR_LINK_ALL || shadowLight != UCR_NO_EMITTER
                                    ? 1.0f
                                    : ucr_power_heuristic(
                                          pickPdf * ls.pdf * float(ucr_light_candidates(params, false)),
                                          cosine * UCR_INV_PI);
                next.light =
                    path.throughput * albedo * ls.radiance * (cosine * UCR_INV_PI * w / (pickPdf * ls.pdf));
            }
        }
        float r0, r1;
        ucr_rng_at2(path.rng, bounceBase + 1u, r0, r1);
        // Cosine-weighted about the normal.
        const ucr_float3 axis = fabs(n.x) < 0.5f ? ucr_make_float3(1.0f, 0.0f, 0.0f) : ucr_make_float3(0.0f, 1.0f, 0.0f);
        const ucr_float3 tx = normalize(cross(axis, n));
        const ucr_float3 ty = cross(n, tx);
        const float radius = sqrt(r0), phi = 6.2831853f * r1;
        const float z = sqrt(max(1.0f - r0, 0.0f));
        wi = tx * (radius * cos(phi)) + ty * (radius * sin(phi)) + n * z;
        pdf = z * UCR_INV_PI;
        sampleWeight = albedo;
        scattered.diffuse = albedo;
        lobe = OpenPBR_BsdfLobeTypeReflection | OpenPBR_BsdfLobeTypeDiffuse;
    }
    else
    {
        OpenPBR_ResolvedInputs inputs = ucr_resolve_openpbr(slots);
        // A volumetric surface is an interface between outside and inside, so it keeps its
        // outward normal and OpenPBR tells the sides apart. Other surfaces face the viewer.
        volumetric = ucr_feature_translucency && !inputs.geometry_thin_walled &&
                     (inputs.transmission_weight > 0.0f || inputs.subsurface_weight > 0.0f);
        transmissive = ucr_feature_translucency && (volumetric || inputs.transmission_weight > 0.0f ||
                       (inputs.geometry_thin_walled && inputs.subsurface_weight > 0.0f));
        const float side = volumetric && !surface.frontFacing ? -1.0f : 1.0f;

        // Nested dielectrics. What the path is in on this side of the surface and what it would be in on
        // the other, were it to go through: the same thing, and there is no surface here, but the path
        // is from here on in one thing more or less. Else what is on the other side of this object's
        // surface gives the index of refraction it is seen against; for one that lets no light in, what
        // it is in.
        float exteriorIor = OpenPBR_VacuumIor;
        if (nested)
        {
            if (volumetric)
            {
                mediumRank = ucr_instance_rank(scene.instances[surface.instance].flags);
                mediumIor = openpbr_apply_specular_weight_to_ior(inputs.specular_ior, inputs.specular_weight);
                if (!surface.frontFacing)
                    ownMedium = ucr_media_find(media, surface.instance);
            }
            const uint32_t other = ucr_media_top(media, ownMedium);
            if (volumetric && other != UCR_MEDIA)
            {
                // Something else stays there: of a higher rank, this object itself entered once more, or
                // on a way out one of its rank that was entered later.
                const bool stays =
                    media.rank[other] > mediumRank || media.instance[other] == surface.instance ||
                    (ownMedium != UCR_MEDIA && media.rank[other] == mediumRank && other > ownMedium);
                if (stays)
                {
                    if (surface.frontFacing)
                    {
                        OpenPBR_VolumeDerivedProps derived;
                        OpenPBR_PreparedBsdf interior;
                        openpbr_prepare_volume(inputs, derived, interior, true);
                        ucr_media_enter(media, surface.instance, mediumRank, mediumIor, interior.volume);
                    }
                    else
                        ucr_media_leave(media, ownMedium);
                    path.origin = ucr_offset_origin(surface.position, -surface.geometricNormal);
                    return UCR_HIT_PASSED;
                }
            }
            if (other != UCR_MEDIA)
                exteriorIor = media.ior[other];
        }

        const float handed =
            dot(cross(surface.shadingNormal, surface.tangent), surface.bitangent) < 0.0f ? -1.0f : 1.0f;
        ucr_float3 cn = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_COAT_NORMAL, n);
        if (dot(cn, surface.geometricNormal) < 0.0f)
            cn = -cn;
        if (dot(cn, wo) <= 1e-4f)
            cn = surface.geometricNormal;
        const ucr_float3 ct = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_COAT_TANGENT, t);

        if (path.minRoughness > 0.0f)
        {
            inputs.specular_roughness = max(inputs.specular_roughness, path.minRoughness);
            inputs.coat_roughness = max(inputs.coat_roughness, path.minRoughness);
        }

        if ((ucr_feature_interactive || ucr_feature_aovs) && path.primary)
        {
            aovs.position = surface.position;
            aovs.objectPosition = surface.objectPosition;
            aovs.instance = surface.instance;
            const ucr_float3 diffuseAlbedo = ucr_surface_guides(inputs, n, wo, aovs);
            if (ucr_feature_aovs)
            {
                ucr_write_surface_aovs(scene, surface, aovs, diffuseAlbedo, writeAovs, aov);
                ucr_follow_guides(seen.guides, aovs, true, aov);
            }
        }
        else if (ucr_feature_interactive && aovs.mirror && path.bounce == 1u)
        {
            UcrPrimaryAovs mirrored = aovs;
            ucr_surface_guides(inputs, n, wo, mirrored);
            ucr_mirror_guides(mirrored, surface, aovs);
        }
        else if (ucr_feature_aovs && seen.guides.on)
        {
            UcrPrimaryAovs mirrored = aovs;
            ucr_surface_guides(inputs, n, wo, mirrored);
            ucr_follow_guides(seen.guides, mirrored, false, aov);
        }

        if (ucr_feature_wavelengths && !path.hasRgbWavelengths && openpbr_needs_rgb_wavelengths(inputs))
        {
            float wu0, wu1, wu2;
            ucr_rng_wavelengths(path.rng, wu0, wu1, wu2);
            path.rgbWavelengths = ucr_sample_rgb_wavelengths(wu0, wu1, wu2);
            path.hasRgbWavelengths = true;
        }
        // What the closure is asked for below, all in one call.
        UcrClosureQuery query;
        query.wo = wo;
        query.n = n * side;
        query.t = t;
        query.coatN = cn * side;
        query.coatT = ct;
        query.handed = handed;
        query.minRoughness = path.minRoughness;
        query.throughput = path.throughput;
        query.rgbWavelengths = ucr_feature_wavelengths ? path.rgbWavelengths : OpenPBR_BaseRgbWavelengths_nm;
        query.toLight = toLight;
        query.lightDiffuse = query.lightSpecular = 1.0f;
        query.u = ucr_make_float3(0.0f, 0.0f, 0.0f);
        query.wanted = 0u;
        query.exteriorIor = exteriorIor;
#if defined(UCR_TARGET_METAL)
        query.benchOne = ucr_bench_one(params);
        query.benchRuns = ucr_bench_runs(params);
        query.benchAlways = ucr_bench_always(params);
#endif

        // Guiding where the surface scatters widely (diffuse or rough, not transmissive), from
        // the vertices that still train the grid; it samples once its cell has learnt enough
        // directional concentration in the local upper hemisphere.
        const float diffuseShare = inputs.base_weight * (1.0f - inputs.base_metalness);
        const bool rough = diffuseShare > 0.2f || inputs.specular_roughness >= 0.25f;
        float guideProb = 0.0f;
        float guideZ = 0.0f, guideInvZ = 0.0f;
        if (ucr_feature_guiding && rough && !transmissive && guiding.vertices < UCR_GUIDE_VERTICES)
        {
            guideCell = guideTraining ? ucr_guide_claim(scene.guide, surface.position, guiding.camera)
                                      : ucr_guide_find(scene.guide, surface.position, guiding.camera);
            guiding.vertices += guideCell != UCR_GUIDE_NO_CELL ? 1u : 0u;
            const float cellProb = ucr_guide_prob(scene.guide, guideCell);
            if (cellProb > 0.0f)
            {
                guideZ = ucr_guide_product_z(scene.guide, guideCell, n);
                if (guideZ > 1.5f * UCR_GUIDE_UNIFORM * (0.25f * UCR_INV_PI))
                {
                    guideProb = cellProb;
                    guideInvZ = 1.0f / guideZ;
                }
            }
        }

        // The second surface, where the first one scattered widely and this one does: a cache may end
        // the path there.
        const bool atCache = ucr_feature_cache && path.bounce == 1u && !transmissive && !path.inVolume && rough &&
                             path.minRoughness >= 0.25f;
        const bool last = path.bounce == params.maxBounces || (atCache && !scene.cache.trains && scene.cache.use != 0u);

        // Next event estimation for one light. Only its contribution is kept: the shadow ray is
        // traced once the BSDF is no longer needed, so its large state is not live across a
        // ray query.
        float pickPdf = 0.0f, reciprocal = 0.0f;  // of the light for the weight against BSDF rays, and of the sample
        // Set whether or not a light is sampled: what is set on some ways through a bounce alone, a compiler
        // keeps from the bounce before, and a thread carries it across the ray.
        UcrLightSample ls;
        ls.pdf = 0.0f;
        ls.delta = false;
        ls.distance = UCR_LIGHT_INFINITE;
        ls.direction = ls.radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
        ls.diffuse = ls.specular = 1.0f;
        ls.shadowLight = UCR_NO_EMITTER;
        if (!last && params.infiniteLightCount + params.emitterCount > 0u && !ucr_ablated(UCR_ABLATE_NO_NEE))
        {
            lampsSampled = ucr_lamps_sampled_alone(inputs, transmissive, subsurface, guideProb > 0.0f);
            path.rng.dimension = bounceBase + 0u;
            if (ucr_feature_reuse && path.primary && !transmissive)
            {
                UcrReusePoint at;
                at.position = surface.position;
                at.eye = path.origin;
                at.normal = n;
                at.view = wo;
                at.diffuse = ucr_luminance(inputs.base_color) * inputs.base_weight * (1.0f - inputs.base_metalness);
                at.specular = ucr_luminance(aovs.specularAlbedo);
                at.roughness = aovs.roughness;
                at.linkMask = receiverMask;
                const UcrReuseChoice chosen = ucr_choose_light(params, scene, textures, picker, at,
                                                               surface.objectPosition, surface.instance, path.rng);
                ls.pdf = 0.0f;
                ls.delta = false;
                ls.distance = UCR_LIGHT_INFINITE;
                ls.direction = ucr_make_float3(0.0f, 0.0f, 1.0f);
                ls.radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
                ls.diffuse = ls.specular = 1.0f;
                ls.shadowLight = UCR_NO_EMITTER;
                pickPdf = 0.0f;
                if (chosen.weight > 0.0f)
                {
                    ls = ucr_reused_light(scene, textures, chosen.light, chosen.u0, chosen.u1, surface.position,
                                          receiverMask, shadowMask, lightEnd);
                    pickPdf = (chosen.light & UCR_REUSE_INFINITE) != 0u
                                  ? ucr_infinite_pick_pdf(picker, chosen.light & ~UCR_REUSE_INFINITE, surface.position, n, false)
                                  : ucr_emitter_pick_pdf(picker, chosen.light, surface.position, n, false);
                }
                reciprocal = chosen.weight / ls.pdf;
            }
            else if (ucr_light_candidates(params, transmissive) > 1u)
            {
                const float dielectric = (inputs.specular_ior - 1.0f) / (inputs.specular_ior + 1.0f);
                const float metal = inputs.base_metalness, base = ucr_luminance(inputs.base_color) * inputs.base_weight;
                UcrReusePoint at;
                at.position = surface.position;
                at.eye = path.origin;
                at.normal = n;
                at.view = wo;
                at.diffuse = base * (1.0f - metal);
                at.specular = ucr_luminance(inputs.specular_color) * inputs.specular_weight * dielectric * dielectric *
                                  (1.0f - metal) +
                              base * metal;
                at.roughness = inputs.specular_roughness;
                at.linkMask = receiverMask;
                ls = ucr_better_light(params, scene, textures, picker, at, path.rng, pickPdf, reciprocal, shadowMask,
                                      lightEnd);
            }
            else
            {
                ls = ucr_sample_a_light(params, scene, textures, picker, surface.position, n, transmissive,
                                        receiverMask, path.rng, pickPdf, shadowMask, lightEnd);
                reciprocal = 1.0f / (pickPdf * ls.pdf);
            }
            toLight = ls.direction;
            lightDistance = ls.distance;
            shadowLight = ls.shadowLight;
            if (ls.pdf > 0.0f && (transmissive || dot(toLight, surface.geometricNormal) > 0.0f) &&
                ucr_luminance(ls.radiance) > 0.0f)
            {
                // A shadow-linked light only comes through here (ucr_lights_along_ray), and one with shadow
                // controls.
                query.wanted |= UCR_CLOSURE_LIGHT;
                const bool lamp = ls.distance < UCR_LIGHT_INFINITE &&
                                  !(ucr_feature_emitters && lightEnd == UCR_LPE_END_EMISSION);
                if (!ls.delta && shadowMask == UCR_LINK_ALL && shadowLight == UCR_NO_EMITTER && !(lampsSampled && lamp))
                    query.wanted |= UCR_CLOSURE_LIGHT_PDF;
                query.toLight = toLight;
                query.lightDiffuse = ls.diffuse;
                query.lightSpecular = subsurface ? ls.diffuse : ls.specular;
            }
        }

        // Continue the path.
        float r0, r1, r2;
        ucr_rng_at3(path.rng, bounceBase + 1u, r0, r1, r2);
        // One-sample MIS of the guide and the BSDF: the direction comes from either, its pdf
        // is their mix. Delta lobes only the BSDF samples, so their weight is that of choosing it.
        // The choice reuses the first random number, stretched back to [0, 1) in either
        // branch: drawing one more only at guided vertices would shift every later dimension
        // of the path and lose the sampler's stratification.
        // (Alternating guide and BSDF over a pixel's samples instead is biased past the first
        // bounce: even and odd samples reach different vertices there.)
        const bool guided = guideProb > 0.0f && r0 < guideProb;
        if (guideProb > 0.0f)
            r0 = guided ? r0 / guideProb : (r0 - guideProb) / (1.0f - guideProb);
        r0 = min(r0, 0.99999994f);
        float guidePdf = 0.0f;
        if (!last)
        {
            UCR_STAT(ucr_stats_of(textures), bsdfSamples);
            query.wanted |= guided ? UCR_CLOSURE_TOWARDS_U : UCR_CLOSURE_SAMPLE;
            query.u = guided ? ucr_guide_product_sample(scene.guide, guideCell, n, guideZ, r0, r1, guidePdf)
                             : ucr_make_float3(r0, r1, r2);
        }

        // By the reference BSDF or the fast one (kernel/closure/bsdf.h).
        UcrClosureResult closure;
        ucr_closure_at(ucr_feature_fast_bsdf, slots, query, closure);

        // Emission, weighted against next event estimation when it samples this triangle.
        float emissionWeight = 1.0f;
        if (ucr_feature_emitters && !path.primary && path.scatterPdf > 0.0f && ucr_luminance(closure.emission) > 0.0f)
        {
            const uint32_t offset = scene.instances[surface.instance].emitterOffset;
            if (offset != UCR_NO_EMITTER)
            {
                const float pick = ucr_emitter_pick_pdf(picker, offset + surface.primitive, path.scatterPoint,
                                                        path.scatterNormal, path.scatterTwoSided);
                const float lightPdf = ucr_triangle_pdf(scene, surface.instance, surface.primitive, path.direction,
                                                        path.segmentStart + hit.t);
                emissionWeight = ucr_power_heuristic(
                    path.scatterPdf,
                    pick * lightPdf * float(ucr_light_candidates(params, path.scatterTwoSided)));
            }
        }
        const ucr_float3 emitted = ucr_clamp_indirect(path.throughput * closure.emission * emissionWeight, clampHere);
        path.radiance += emitted;
        if (ucr_feature_aovs)
            aov.add(emitted, UCR_LPE_END_EMISSION);
        if (path.bounce == params.maxBounces)
        {
            UCR_STAT_END(ucr_stats_of(textures), UCR_STAT_END_DEPTH, path.bounce);
            return UCR_HIT_ENDS;
        }

        // The second surface, where the first one scattered widely and this one does: the cache knows
        // what is still to come, about.
        if (atCache)
        {
            const ucr_float3 dark = ucr_make_float3(0.02f, 0.02f, 0.02f);
            const float dielectric = (inputs.specular_ior - 1.0f) / (inputs.specular_ior + 1.0f);
            const ucr_float3 f0 = inputs.specular_color * (inputs.specular_weight * dielectric * dielectric) *
                                      (1.0f - inputs.base_metalness) +
                                  inputs.base_color * (inputs.base_weight * inputs.base_metalness);
            const ucr_float3 albedo =
                max(inputs.base_color * diffuseShare + ucr_specular_albedo(f0, inputs.specular_roughness, max(dot(n, wo), 0.0f)), dark);
            if (scene.cache.trains)
            {
                cache.on = true;
                cache.before = path.radiance;
                cache.scale = path.throughput * albedo;
                ucr_global UcrCacheSample* keep = scene.cache.samples + scene.cache.sample;
                for (int k = 0; k < 3; ++k)
                {
                    keep->position[k] = surface.position[k];
                    keep->normal[k] = n[k];
                    keep->view[k] = wo[k];
                }
                keep->roughness = inputs.specular_roughness;
            }
            else if (scene.cache.use != 0u)
            {
                path.radiance += ucr_clamp_indirect(path.throughput * albedo *
                                                        ucr_cache_read(scene.cache.parameters, surface.position, n, wo,
                                                                       inputs.specular_roughness, scene.cache.eye),
                                                    params.clampIndirect);
                UCR_STAT_END(ucr_stats_of(textures), UCR_STAT_END_OTHER, path.bounce);
                return UCR_HIT_ENDS;
            }
        }

        if ((query.wanted & UCR_CLOSURE_LIGHT) != 0u)
        {
            const ucr_float3 f = openpbr_get_sum_of_diffuse_specular(closure.light);
            if (ucr_luminance(f) > 0.0f)
            {
                // The pdf of reaching the light by the BSDF-or-guide sample below.
                float w = 1.0f;
                if ((query.wanted & UCR_CLOSURE_LIGHT_PDF) != 0u)
                {
                    float scatterPdfToLight = closure.lightPdf;
                    if (guideProb > 0.0f)
                        scatterPdfToLight =
                            guideProb * ucr_guide_product_pdf(scene.guide, guideCell, n, guideInvZ, toLight) +
                            (1.0f - guideProb) * scatterPdfToLight;
                    w = ucr_power_heuristic(
                        pickPdf * ls.pdf * float(ucr_light_candidates(params, transmissive)),
                        scatterPdfToLight);
                }
                next.light = path.throughput * f * ls.radiance * (w * reciprocal);
                if (ucr_feature_aovs)
                    seen.lightDiffuse = path.throughput * closure.light.diffuse * ls.radiance * (w * reciprocal);
            }
        }

        wi = closure.wi;
        scattered = closure.scattered;
        pdf = closure.pdf;
        lobe = closure.lobe;
        if (guided)
        {
            pdf = guideProb * guidePdf + (1.0f - guideProb) * pdf;
            if (pdf > 0.0f)
                sampleWeight = openpbr_get_sum_of_diffuse_specular(scattered) / pdf;
            lobe = OpenPBR_BsdfLobeTypeReflection |
                   (diffuseShare > 0.2f ? OpenPBR_BsdfLobeTypeDiffuse : OpenPBR_BsdfLobeTypeGlossy);
        }
        else
        {
            sampleWeight = openpbr_get_sum_of_diffuse_specular(scattered);
            if (guideProb > 0.0f && pdf > 0.0f)
            {
                if ((lobe & OpenPBR_BsdfLobeTypeSpecular) != 0u)
                    sampleWeight *= 1.0f / (1.0f - guideProb);
                else
                {
                    const float mixed =
                        guideProb * ucr_guide_product_pdf(scene.guide, guideCell, n, guideInvZ, wi) +
                        (1.0f - guideProb) * pdf;
                    sampleWeight *= pdf / mixed;
                    pdf = mixed;
                }
            }
        }
        enteredVolume = volumetric && pdf > 0.0f;
        if (enteredVolume)
            nextVolume = closure.volume;
        bounceRoughness = (lobe & (OpenPBR_BsdfLobeTypeDiffuse | OpenPBR_BsdfLobeTypeVolume)) != 0u ? 1.0f
                          : (lobe & OpenPBR_BsdfLobeTypeSpecular) != 0u ? 0.0f
                                                                         : inputs.specular_roughness;
    }

    // Where the shadow ray goes. It is traced last, when the path is already set up to go on: what is
    // needed of the hit, its material and its closure is then used up, and is not part of what a
    // thread carries across the ray, which on a GPU is much of what a bounce costs.
    next.lit = ucr_luminance(next.light) > 0.0f;
    next.above = dot(toLight, surface.geometricNormal) > 0.0f;
    next.shadowOrigin = surface.position;
    next.shadowDirection = toLight;
    next.shadowEnd = UCR_RAY_FAR;
    next.shadowMask = shadowMask;
    next.shadowLight = shadowLight;
    if (ucr_feature_aovs)
        seen.lightEnd = lightEnd;
    if (next.lit)
    {
        next.shadowOrigin = isHair ? ucr_hair_exit_origin(surface, toLight)
                                   : ucr_offset_origin(surface.position,
                                                       next.above ? surface.geometricNormal : -surface.geometricNormal);
        // To the point on the light from where the ray starts, not from the surface: close to a light
        // the offset is more than the 0.1% the ray stops short, and it would hit the light itself.
        if (lightDistance < UCR_LIGHT_INFINITE)
        {
            const ucr_float3 toPoint = surface.position + toLight * lightDistance - next.shadowOrigin;
            const float distance = length(toPoint);
            next.shadowDirection = toPoint / max(distance, 1e-20f);
            next.shadowEnd = distance * 0.999f;
        }
    }

    // The path goes on, unless it got no direction, or one into a surface that lets nothing
    // through, or ends by Russian roulette.
    const bool through = dot(wi, surface.geometricNormal) < 0.0f;
    next.leaves = pdf > 0.0f && (transmissive || !through);
    if (!next.leaves)
    {
        UCR_STAT_END(ucr_stats_of(textures), UCR_STAT_END_ABSORBED, path.bounce);
    }
    next.goesOn = next.leaves;
    next.through = through;
    next.delta = (lobe & OpenPBR_BsdfLobeTypeSpecular) != 0u;
    // Negative: to be filled in by the next hit.
    if (ucr_feature_interactive && path.primary && pdf > 0.0f && (lobe & OpenPBR_BsdfLobeTypeDiffuse) == 0u)
        aovs.specularHitDistance = -1.0f;
    if (next.leaves)
    {
        path.throughput *= sampleWeight;
        // A delta lobe's direction cannot be sampled by next event estimation.
        path.scatterPdf = next.delta ? 0.0f : pdf;
        path.lampsSampled = lampsSampled && !next.delta;
        if (params.glossyFilter > 0.0f)
            path.minRoughness = max(path.minRoughness, params.glossyFilter * bounceRoughness);

        const ucr_float3 all = openpbr_get_sum_of_diffuse_specular(scattered), d = scattered.diffuse;
        path.response.kind = subsurface ? UCR_RESPONSE_SUBSURFACE : UCR_RESPONSE_LOBES;
        path.response.diffuse = ucr_make_float3(all.x > 0.0f ? clamp(d.x / all.x, 0.0f, 1.0f) : 0.0f,
                                                all.y > 0.0f ? clamp(d.y / all.y, 0.0f, 1.0f) : 0.0f,
                                                all.z > 0.0f ? clamp(d.z / all.z, 0.0f, 1.0f) : 0.0f);
        if (ucr_feature_aovs)
            seen.lobeChoice = ucr_rng_at(path.rng, 0x40000000u + bounceBase + 1u);
        if (volumetric && nested)
        {
            // In through the front, and the path is inside this object from here on; out through the back,
            // and no longer. Sent back in by the inside of one it was not known to be in (where the
            // camera is, or one more than a path keeps), it is known to be now.
            if (surface.frontFacing ? through : (!through && ownMedium == UCR_MEDIA))
                ucr_media_enter(media, surface.instance, mediumRank, mediumIor, nextVolume);
            else if (!surface.frontFacing && through)
                ucr_media_leave(media, ownMedium);
            const uint32_t top = ucr_media_top(media, UCR_MEDIA);
            path.inVolume = top != UCR_MEDIA;
            path.volume = openpbr_make_empty_volume();
            if (path.inVolume)
                path.volume = media.volume[top];
        }
        else if (volumetric)
        {
            // Inside after this event: refracted in from outside, or reflected back inside.
            const bool inside = surface.frontFacing ? through : !through;
            path.inVolume = inside;
            path.volume = inside ? nextVolume : openpbr_make_empty_volume();
        }

        // Russian roulette from the third bounce on. With path guiding active, use adjoint-driven
        // survival probability from the cell's learned incident irradiance and the pixel's prior
        // luminance estimate (strictly from earlier samples, so unbiased; Vorba & Krivanek 2016).
        if (path.bounce >= 2)
        {
            float survive = clamp(max(max(path.throughput.x, path.throughput.y), path.throughput.z), 0.05f, 1.0f);
            if (ucr_feature_guiding && guiding.pixelEstimate > 0.0f)
            {
                const float cellIrr = ucr_guide_irradiance(scene.guide, guideCell);
                if (cellIrr >= 0.0f)
                {
                    const float expected = ucr_luminance(path.throughput) * cellIrr;
                    survive = clamp(expected / max(0.35f * guiding.pixelEstimate, 1e-4f), 0.05f, 1.0f);
                }
            }
            next.goesOn = ucr_rng_at(path.rng, bounceBase + 2u) < survive;
            if (!next.goesOn)
            {
                UCR_STAT_END(ucr_stats_of(textures), UCR_STAT_END_ROULETTE, path.bounce);
            }
            path.throughput *= 1.0f / survive;
        }

        if (ucr_feature_guiding && next.goesOn && guideTraining && guideCell != UCR_GUIDE_NO_CELL &&
            path.scatterPdf > 0.0f)
        {
            const float carried = ucr_luminance(path.throughput) * pdf;
            if (carried > 0.0f && isfinite(carried))
            {
                guiding.cells[guiding.count] = guideCell;
                guiding.directions[guiding.count] = wi;
                guiding.scale[guiding.count] = 1.0f / carried;
                next.guideVertex = true;
                ucr_guide_count(scene.guide, guideCell);
            }
        }

        path.origin =
            isHair ? ucr_hair_exit_origin(surface, wi)
                   : ucr_offset_origin(surface.position, through ? -surface.geometricNormal : surface.geometricNormal);
        path.scatterPoint = surface.position;
        path.scatterNormal = n;
        path.scatterTwoSided = transmissive;
        path.scatterMask = receiverMask;
        path.segmentStart = 0.0f;
        path.direction = wi;
        path.coneWidth = hitConeRadius;
        path.coneSpread = min(path.coneSpread + 0.5f * bounceRoughness, 1.0f);
        path.primary = false;
        ++path.bounce;
    }
    return next.goesOn ? UCR_HIT_GOES_ON : UCR_HIT_LAST;
}

// How often light is scattered inside a material before the walk is given up, and from which time on
// Russian roulette may end it: a white, dense material keeps light for long, others absorb it first.
#define UCR_WALK_STEPS 8192u
#define UCR_WALK_ROULETTE 16u

// The rest of the way inside a material, from where light was scattered in it first to the surface it
// leaves through: hit, with the path at the last scattering. False when it ends there: absorbed, or gone
// out through a hole, with what the lights gave it added. All of it is one event of the path's
// (ucr:maxBounces). It has a loop of its own because nothing in it is shaded: rays go no further than
// the next scattering, and threads that share a GPU's instructions stay in it together.
template <typename Tracer, typename Textures>
ucr_device_fn bool ucr_walk_medium(ucr_constant UcrFrameParams& params, ucr_in(UcrSceneView) scene,
                                   ucr_private Tracer& tracer,
                                   ucr_private Textures& textures, uint32_t domain, float clampAt,
                                   ucr_private UcrVolumeRng& volumeRng, ucr_private UcrAovPixel& aov,
                                   ucr_private UcrPath& path, ucr_private UcrHit& hit)
{
    const ucr_float3 one = ucr_make_float3(1.0f, 1.0f, 1.0f), none = ucr_make_float3(0.0f, 0.0f, 0.0f);
    // Too many numbers for a sequence to spread evenly: they are random ones, from a start it gives.
    float s0, s1;
    ucr_rng_at2(path.rng, domain, s0, s1);
    uint32_t state = uint32_t(s0 * 16777216.0f) * 2654435761u ^ uint32_t(s1 * 16777216.0f);
    ucr_float3 origin = path.origin, direction = path.direction, throughput = path.throughput;
    const float entered = ucr_max3(throughput);
    const bool lights = ucr_feature_local_lights && params.sampledLightCount > params.infiniteLightCount;
    float walked = 0.0f;
    for (uint32_t step = 0u; step < UCR_WALK_STEPS; ++step)
    {
        float tEvent = UCR_RAY_FAR;
        openpbr_sample_event_distance(path.volume, throughput, ucr_reuse_random(state), tEvent);
        UCR_STAT_AT(ucr_stats_of(tracer), rays, path.bounce);
        hit = tracer.intersectUnsorted(origin, direction, min(tEvent, UCR_RAY_FAR));
        // Next event estimation does not look into a material: a ray that meets a light gets all of it.
        const bool escaped = !hit.hit && !(tEvent < UCR_RAY_FAR);
        if (lights || escaped)
            path.radiance += ucr_lights_along_ray(params, scene, textures, origin, none, true, direction, 0.0f,
                                                  hit.hit ? hit.t : tEvent, 0.0f, UCR_LINK_ALL, path.response,
                                                  throughput, clampAt, escaped, one, origin, volumeRng, aov, true,
                                                  path.volume, false);
        if (escaped)
        {
            UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_MISS, path.bounce);
            return false;
        }
        if (hit.hit)
        {
            path.throughput =
                throughput * openpbr_calculate_weight_for_surface_at_distance(path.volume, throughput, hit.t);
            path.origin = path.scatterPoint = origin;
            path.direction = direction;
            path.coneWidth += path.coneSpread * walked;
            tracer.sort(hit);
            return true;
        }
        UCR_STAT(ucr_stats_of(tracer), subsurfaceScatters);
        throughput *= openpbr_calculate_weight_for_event_at_distance(path.volume, throughput, tEvent);
        // By what is left of the light that came in, so that what goes on is never more than that.
        const float survive = min(ucr_max3(throughput) / entered, 1.0f);
        if (step >= UCR_WALK_ROULETTE)
        {
            if (!(ucr_reuse_random(state) < survive))
            {
                UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_ROULETTE, path.bounce);
                return false;
            }
            throughput *= 1.0f / survive;
        }
        origin = origin + direction * tEvent;
        walked += tEvent;
        const float r0 = ucr_reuse_random(state), r1 = ucr_reuse_random(state);
        direction = openpbr_sample_anisotropic_phase_function(path.volume, -direction, vec2(r0, r1));
    }
    UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_DEPTH, path.bounce);
    return false;
}

template <typename Tracer, typename Textures>
ucr_device_fn ucr_float3 ucr_path_trace(ucr_constant UcrFrameParams& params,
                                        ucr_in(UcrSceneView) scene,
                                        ucr_private Tracer& tracer,
                                        ucr_private Textures& textures,
                                        ucr_float3 origin,
                                        ucr_float3 direction,
                                        ucr_private UcrRng& rng,
                                        bool writeAovs,
                                        ucr_private UcrPrimaryAovs& aovs,
                                        ucr_private UcrAovPixel& aov,
                                        float pixelEstimate = 0.0f,
                                        UcrRayDiff rayDiff = ucr_make_empty_ray_diff())
{
    if (ucr_feature_aovs)
        aov.beginPath(params.exposure);
    UCR_STAT(ucr_stats_of(tracer), paths);
    UcrPath path;
    path.origin = path.scatterPoint = origin;
    path.direction = direction;
    path.throughput = ucr_make_float3(1.0f, 1.0f, 1.0f);
    path.radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
    path.scatterNormal = ucr_make_float3(0.0f, 0.0f, 1.0f);
    path.scatterMask = UCR_LINK_ALL;
    path.segmentStart = path.scatterPdf = path.minRoughness = 0.0f;
    path.lampsSampled = false;
    path.response.kind = UCR_RESPONSE_VOLUME;
    path.response.diffuse = ucr_make_float3(0.0f, 0.0f, 0.0f);
    path.bounce = path.passThrough = 0u;
    path.rng = rng;
    path.rgbWavelengths = OpenPBR_BaseRgbWavelengths_nm;
    path.volume = openpbr_make_empty_volume();
    path.inVolume = path.hasRgbWavelengths = path.scatterTwoSided = false;
    path.primary = true;
    UcrPathCache cache;
    cache.on = false;
    cache.before = cache.scale = path.radiance;
    UcrPathGuiding guiding;
    guiding.camera = origin;
    guiding.pixelEstimate = pixelEstimate;
    guiding.count = guiding.vertices = 0u;
    UcrPathSeen seen;
    seen.guides.on = false;
    seen.guides.tint = ucr_make_float3(1.0f, 1.0f, 1.0f);
    // The camera is taken to be in none of the scene's dielectrics.
    UcrPathMedia media;
    media.count = 0u;
    const UcrLightPicker picker = ucr_light_picker(params, scene);
    const uint32_t cameraMask = ucr_feature_camera_visibility && (params.flags & UCR_FRAME_CAMERA_MASK) != 0u
                                    ? UCR_LINK_EVERYONE
                                    : UCR_LINK_ALL;

    const bool volumes = ucr_feature_volumes && params.volumeCount > 0u &&
                         (params.debugView == UCR_DEBUG_VIEW_NONE || params.debugView == UCR_DEBUG_VIEW_SAMPLE_COUNT);
    UcrVolumeRng volumeRng;
    volumeRng.state = 0u;

    // Ray cone for secondary-bounce mipmapping, initialized from the primary camera ray differentials.
    path.coneWidth = path.coneSpread = 0.0f;
    if (rayDiff.valid)
    {
        path.coneWidth = 0.5f * (length(rayDiff.dOdx) + length(rayDiff.dOdy));
        path.coneSpread = 0.5f * (length(rayDiff.dDdx) + length(rayDiff.dDdy));
    }

    // The second of a sample's two dispatches (survivors.h) starts where the first left the path.
    // The bounce is a constant: what comes before it is then not in that one's code.
    if (ucr_ablated(UCR_SURVIVORS_REST))
    {
        const UcrSurvivor s = scene.survivors.list[scene.survivors.entry];
        path.bounce = UCR_SURVIVOR_BOUNCE;
        path.radiance = UCR_SURVIVOR_GET(s.radiance);
        path.throughput = UCR_SURVIVOR_GET(s.throughput);
        path.origin = UCR_SURVIVOR_GET(s.origin);
        path.direction = UCR_SURVIVOR_GET(s.direction);
        path.scatterPoint = UCR_SURVIVOR_GET(s.scatterPoint);
        path.scatterNormal = UCR_SURVIVOR_GET(s.scatterNormal);
        path.response.diffuse = UCR_SURVIVOR_GET(s.responseDiffuse);
        path.response.kind = (s.flags >> UCR_SURVIVOR_KIND_SHIFT) & 3u;
        path.scatterTwoSided = (s.flags & UCR_SURVIVOR_TWO_SIDED) != 0u;
        path.lampsSampled = (s.flags & UCR_SURVIVOR_LAMPS_SAMPLED) != 0u;
        path.passThrough = s.flags >> UCR_SURVIVOR_PASS_SHIFT;
        path.scatterMask = s.scatterMask;
        path.scatterPdf = s.scatterPdf;
        path.minRoughness = s.minRoughness;
        path.coneWidth = s.coneWidth;
        path.coneSpread = s.coneSpread;
        aovs.alpha = s.alpha;
        rayDiff.valid = false;
        path.primary = false;
    }

    while (path.bounce <= params.maxBounces)
    {
        // Screen-space blue noise only correlates on primary/first-bounce surfaces; drop the
        // table lookup on deeper bounces to avoid L1 cache pressure without losing quality.
        // From the sample's own state each time: changed once and kept, a thread would carry it.
        path.rng = rng;
        if (path.bounce >= 2u)
            ucr_rng_drop_blue_noise(path.rng);
        if (ucr_ablated(UCR_SURVIVORS_LIST) && path.bounce == UCR_SURVIVOR_BOUNCE && aovs.mayGather && !path.inVolume &&
            !path.hasRgbWavelengths && path.segmentStart == 0.0f && !(ucr_feature_aovs && seen.guides.on))
        {
            UcrSurvivor s;
            s.pixel = scene.survivors.pixel;
            s.scatterMask = path.scatterMask;
            s.flags = (path.scatterTwoSided ? UCR_SURVIVOR_TWO_SIDED : 0u) |
                      (path.lampsSampled ? UCR_SURVIVOR_LAMPS_SAMPLED : 0u) |
                      path.response.kind << UCR_SURVIVOR_KIND_SHIFT | path.passThrough << UCR_SURVIVOR_PASS_SHIFT;
            s.alpha = aovs.alpha;
            UCR_SURVIVOR_PUT(s.radiance, path.radiance);
            s.scatterPdf = path.scatterPdf;
            UCR_SURVIVOR_PUT(s.throughput, path.throughput);
            s.minRoughness = path.minRoughness;
            UCR_SURVIVOR_PUT(s.origin, path.origin);
            s.coneWidth = path.coneWidth;
            UCR_SURVIVOR_PUT(s.direction, path.direction);
            s.coneSpread = path.coneSpread;
            UCR_SURVIVOR_PUT(s.scatterPoint, path.scatterPoint);
            s.pad0 = 0.0f;
            UCR_SURVIVOR_PUT(s.scatterNormal, path.scatterNormal);
            s.pad1 = 0.0f;
            UCR_SURVIVOR_PUT(s.responseDiffuse, path.response.diffuse);
            s.pad2 = 0.0f;
            scene.survivors.list[ucr_survivor_slot(scene.survivors)] = s;
            aovs.gathered = true;
            return path.radiance;
        }
        // Fixed per-bounce QMC domain base so neighbouring pixels stay on the same blue-noise
        // and Sobol domains across cutouts, volumes and varying materials.
        const uint32_t bounceBase = 16u + path.bounce * 16u;
        UCR_STAT_AT(ucr_stats_of(tracer), rays, path.bounce);
        const uint32_t rayMask = path.primary ? cameraMask : UCR_LINK_ALL;
        // Where the path was last is for lights at a place. (The normal is for distant ones as well, which
        // share the samples with a dome by it.)
        if (!ucr_feature_local_lights && !ucr_feature_emitters)
            path.scatterPoint = ucr_make_float3(0.0f, 0.0f, 0.0f);
        UcrHit hit = tracer.intersect(path.origin, path.direction, UCR_RAY_FAR, rayMask);
        if (ucr_ablated(UCR_TWICE_TRACE) && ucr_bench_runs(params))
        {
            // Benchmarks only (kernel/util/bench.h): the same ray again, and either hit may be the
            // one used as far as the compiler knows.
            const UcrHit again =
                tracer.intersect(path.origin, path.direction * ucr_bench_one(params), UCR_RAY_FAR, rayMask);
            if (ucr_bench_always(params))
                hit = again;
        }
        if (ucr_ablated(UCR_ABLATE_PRIMARY_ONLY))
        {
            // Something of the hit, so that the traversal cannot be left out.
            if (hit.hit)
            {
                aovs.alpha = 1.0f;
                path.radiance = ucr_make_float3(hit.u, hit.v, 1.0f / (1.0f + hit.t));
            }
            break;
        }

        // Volumes before the next surface; not within a surface's own medium.
        UcrVolumeEvent event;
        event.scattered = false;
        event.weight = ucr_make_float3(1.0f, 1.0f, 1.0f);
        if (volumes)
        {
            float u, seed;
            ucr_rng_at2(path.rng, bounceBase + 5u + path.passThrough * 0x10000u, u, seed);
            volumeRng.state = uint32_t(seed * 16777216.0f) * 2654435761u + path.bounce * 977u + path.passThrough;
            if (!path.inVolume)
                event = ucr_volume_track(scene.volumes, params.volumeCount, path.origin, path.direction,
                                         hit.hit ? hit.t : UCR_RAY_FAR, path.throughput, u, rayMask, path.primary,
                                         volumeRng);
        }

        if (ucr_feature_interactive && !path.primary && path.bounce == 1u && aovs.specularHitDistance < 0.0f)
            aovs.specularHitDistance = min(hit.hit ? path.segmentStart + hit.t : UCR_RAY_FAR, 65000.0f);

        // Lights are not geometry: camera rays do not see them, other rays add their emission.
        // Light reaching the first surface is direct, everything later indirect.
        const float clampHere = path.bounce >= 2u ? params.clampIndirect : 0.0f;
        if (!path.primary && params.lightCount > 0u)
            path.radiance += ucr_lights_along_ray(
                params, scene, textures, path.scatterPoint, path.scatterNormal, path.scatterTwoSided, path.direction,
                path.segmentStart, hit.hit ? path.segmentStart + hit.t : UCR_RAY_FAR, path.scatterPdf, path.scatterMask,
                path.response, path.throughput, clampHere, !hit.hit,
                event.scattered ? ucr_make_float3(0.0f, 0.0f, 0.0f) : event.weight, path.origin, volumeRng, aov, false,
                path.volume, path.lampsSampled);

        if (volumes && !path.inVolume)
        {
            const ucr_float3 glow = ucr_clamp_indirect(event.emitted, clampHere);
            path.radiance += glow;
            if (ucr_feature_aovs)
                aov.add(glow, UCR_LPE_END_EMISSION);
            path.throughput *= event.weight;
        }
        if (event.scattered)
        {
            UCR_STAT(ucr_stats_of(tracer), volumeScatters);
            const UcrVolumeGpu medium = scene.volumes[event.volume];
            const ucr_float3 at = path.origin + path.direction * event.t;
            const bool matte = ucr_feature_camera_visibility && path.primary && (medium.flags & UCR_INSTANCE_MATTE) != 0u;
            if (path.primary)
            {
                aovs.alpha = matte ? 0.0f : 1.0f;
                if (writeAovs)
                {
                    float clipW = 1.0f;
                    const float z = ucr_transform_point_rows(params.worldToClip, at, clipW).z;
                    ucr_write_first_hit(aovs, clamp(0.5f * z + 0.5f, 0.0f, 1.0f), medium.primId, medium.instanceId, -1);
                }
                if (ucr_feature_interactive)
                {
                    aovs.position = aovs.objectPosition = at;
                    aovs.normal = -path.direction;
                    aovs.diffuseAlbedo = matte ? ucr_make_float3(0.0f, 0.0f, 0.0f) : path.throughput;
                    aovs.noiseFree = 0.0f;
                }
                if (ucr_feature_aovs && !matte)
                    ucr_write_dome_aovs(path.throughput, aov);
            }
            if (matte)
                break;
            seen.guides.on = false;
            if (ucr_feature_aovs)
                aov.scatterInVolume();
            if (path.bounce == params.maxBounces || !(ucr_max3(path.throughput) > 0.0f))
            {
                UCR_STAT_END(ucr_stats_of(tracer),
                             path.bounce == params.maxBounces ? UCR_STAT_END_DEPTH : UCR_STAT_END_ABSORBED, path.bounce);
                break;
            }
            const ucr_float3 none = ucr_make_float3(0.0f, 0.0f, 0.0f);
            if (params.infiniteLightCount + params.emitterCount > 0u && !ucr_ablated(UCR_ABLATE_NO_NEE))
            {
                path.rng.dimension = bounceBase + 0u;
                float pickPdf;
                uint32_t shadowMask = UCR_LINK_ALL, lightEnd = UCR_LPE_END_EMISSION;
                const UcrLightSample ls = ucr_sample_a_light(params, scene, textures, picker, at, none, true,
                                                             medium.linkMask, path.rng, pickPdf, shadowMask, lightEnd);
                if (ls.pdf > 0.0f && ucr_luminance(ls.radiance) > 0.0f)
                {
                    const float phase = ucr_phase(medium.anisotropy, dot(path.direction, ls.direction));
                    const bool controlled = ucr_feature_light_links && ls.shadowLight != UCR_NO_EMITTER;
                    const float w = ls.delta || shadowMask != UCR_LINK_ALL || controlled
                                        ? 1.0f
                                        : ucr_power_heuristic(pickPdf * ls.pdf, phase);
                    const float tLight = ls.distance >= UCR_LIGHT_INFINITE ? UCR_RAY_FAR : ls.distance * 0.999f;
                    const float clear = ucr_shadow_transmittance(params, scene, tracer, textures, at, ls.direction,
                                                                 tLight, shadowMask, ls.shadowLight);
                    if (clear > 0.0f || controlled)
                    {
                        const float share = clear * phase * w / (pickPdf * ls.pdf);
                        ucr_float3 shares = ucr_make_float3(share, share, share);
                        if (controlled)
                            shares = ucr_shadowed(scene, ls.shadowLight, clear) * (phase * w / (pickPdf * ls.pdf));
                        const ucr_float3 reached = path.throughput * ls.radiance * shares *
                                                   ucr_volume_transmittance(scene.volumes, params.volumeCount, at,
                                                                            ls.direction, tLight, volumeRng);
                        const ucr_float3 kept =
                            ucr_clamp_indirect(reached, path.bounce >= 1u ? params.clampIndirect : 0.0f);
                        path.radiance += kept;
                        if (ucr_feature_aovs)
                            aov.add(kept, lightEnd);
                    }
                }
            }
            float r0, r1;
            ucr_rng_at2(path.rng, bounceBase + 1u, r0, r1);
            path.direction = ucr_phase_sample(medium.anisotropy, path.direction, r0, r1, path.scatterPdf);
            if (path.bounce >= 2u)
            {
                const float survive = clamp(ucr_max3(path.throughput), 0.05f, 1.0f);
                if (ucr_rng_at(path.rng, bounceBase + 2u) >= survive)
                {
                    UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_ROULETTE, path.bounce);
                    break;
                }
                path.throughput *= 1.0f / survive;
            }
            path.origin = path.scatterPoint = at;
            path.scatterNormal = none;
            path.scatterTwoSided = true;
            path.lampsSampled = false;
            path.scatterMask = medium.linkMask;
            path.response.kind = UCR_RESPONSE_VOLUME;
            path.segmentStart = 0.0f;
            path.minRoughness = max(path.minRoughness, params.glossyFilter);
            path.coneWidth = path.coneWidth + path.coneSpread * event.t;
            path.coneSpread = min(path.coneSpread + 0.5f, 1.0f);
            rayDiff.valid = false;
            path.primary = false;
            ++path.bounce;
            continue;
        }

        // Scattering inside a volume, before the next surface.
        if (ucr_feature_translucency && ucr_feature_medium && path.inVolume &&
            openpbr_is_homogeneous_volume(path.volume))
        {
            const float tSurface = hit.hit ? hit.t : UCR_RAY_FAR;
            float tEvent = UCR_RAY_FAR;
            // Its own numbers for each stretch of the way: a path that passes a surface inside (a cut-out,
            // or one of a thing that is not there) has not bounced, and with the numbers of the stretch
            // before it would get as far again whenever it got that far.
            const uint32_t stretch = path.passThrough * 0x10000u;
            openpbr_sample_event_distance(path.volume, path.throughput,
                                          min(ucr_rng_at(path.rng, bounceBase + 3u + stretch), 0.99999994f), tEvent);
            if (tEvent < tSurface)
            {
                UCR_STAT(ucr_stats_of(tracer), subsurfaceScatters);
                path.throughput *= openpbr_calculate_weight_for_event_at_distance(path.volume, path.throughput, tEvent);
                path.origin = path.origin + path.direction * tEvent;
                float r0, r1;
                ucr_rng_at2(path.rng, bounceBase + 4u + stretch, r0, r1);
                path.direction = openpbr_sample_anisotropic_phase_function(path.volume, -path.direction, vec2(r0, r1));
                seen.guides.on = false;
                if (ucr_feature_aovs)
                    aov.scatterInVolume();
                path.scatterPoint = path.origin;
                path.scatterMask = UCR_LINK_ALL;
                path.response.kind = UCR_RESPONSE_SUBSURFACE;
                path.segmentStart = 0.0f;
                path.scatterPdf = 0.0f;
                path.lampsSampled = false;
                path.minRoughness = max(path.minRoughness, params.glossyFilter);
                path.coneWidth = path.coneWidth + path.coneSpread * tEvent;
                path.coneSpread = min(path.coneSpread + 0.5f, 1.0f);
                rayDiff.valid = false;
                ++path.bounce;
                path.primary = false;
                if (path.bounce > params.maxBounces)
                {
                    UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_DEPTH, path.bounce);
                    break;
                }
                if (path.bounce >= 2u)
                    ucr_rng_drop_blue_noise(path.rng);
                if (!ucr_walk_medium(params, scene, tracer, textures, bounceBase + 0x30004u + stretch,
                                     path.bounce >= 2u ? params.clampIndirect : 0.0f, volumeRng, aov, path, hit))
                    break;
            }
            else
                path.throughput *=
                    openpbr_calculate_weight_for_surface_at_distance(path.volume, path.throughput, tSurface);
        }

        if (!hit.hit)
        {
            // Sky/HDRI seen in a mirror or clear glass: preserve textured dome edges in the
            // denoiser's albedo guide (matching ucr_write_dome_aovs at the silhouette).
            if (ucr_feature_aovs && seen.guides.on)
            {
                ucr_float3 dome = ucr_make_float3(0.0f, 0.0f, 0.0f);
                for (uint32_t l = 0; l < params.lightCount; ++l)
                    if (scene.lights[l].type == UCR_LIGHT_DOME)
                    {
                        float pdf;
                        dome += ucr_dome_eval(scene.lights[l], scene.lightData, textures, path.direction, pdf);
                    }
                UcrPrimaryAovs mirrored = aovs;
                mirrored.diffuseAlbedo = ucr_make_float3(min(dome.x, 1.0f), min(dome.y, 1.0f), min(dome.z, 1.0f));
                mirrored.specularAlbedo = mirrored.normal = ucr_make_float3(0.0f, 0.0f, 0.0f);
                ucr_follow_guides(seen.guides, mirrored, false, aov);
            }
            // Camera rays see the domes as they are (other rays added them above). A dome covers what is
            // behind the image: with alpha 0 an application would add it to that.
            if (path.primary && (params.flags & UCR_FRAME_DOME_VISIBLE_TO_CAMERA) != 0u)
                for (uint32_t l = 0; l < params.lightCount; ++l)
                    if (scene.lights[l].type == UCR_LIGHT_DOME && (scene.lights[l].flags & UCR_LIGHT_CAMERA_HIDDEN) == 0u)
                    {
                        float pdf;
                        const ucr_float3 shown = path.throughput * ucr_dome_eval(scene.lights[l], scene.lightData,
                                                                                 textures, path.direction, pdf);
                        path.radiance += shown;
                        aovs.alpha = 1.0f;
                        if (ucr_feature_aovs)
                        {
                            aov.add(shown, ucr_light_end(scene.lights[l]));
                            ucr_write_dome_aovs(shown, aov);
                        }
                    }
            UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_MISS, path.bounce);
            break;
        }

        const float lightClamp = path.bounce >= 1u ? params.clampIndirect : 0.0f;
        const bool seenByCamera = path.primary;
        UcrNext next;
        const uint32_t becomes = ucr_shade_hit<Textures>(
            UCR_CALLED_ARGUMENTS(params, scene, textures), hit.t, hit.u, hit.v, hit.instance, hit.primitive, writeAovs,
            path, next, ucr_may_have(UCR_FEATURE_MATERIAL_CODE) && ucr_feature_footprints ? &rayDiff : nullptr,
            ucr_may_have(UCR_FEATURE_CACHE) ? &cache : nullptr, ucr_may_have(UCR_FEATURE_GUIDING) ? &guiding : nullptr,
            ucr_may_have(UCR_FEATURE_AOVS) ? &seen : nullptr,
            ucr_may_have(UCR_FEATURE_AOVS | UCR_FEATURE_INTERACTIVE) ? &aovs : nullptr,
            ucr_may_have(UCR_FEATURE_AOVS) ? &aov : nullptr, ucr_may_have(UCR_FEATURE_NESTED) ? &media : nullptr);
        if (becomes == UCR_HIT_PASSED)
        {
            UCR_STAT(ucr_stats_of(tracer), passThroughRays);
            if (++path.passThrough > UCR_MAX_PASS_THROUGH)
            {
                UCR_STAT_END(ucr_stats_of(tracer), UCR_STAT_END_OTHER, path.bounce);
                break;
            }
            path.segmentStart += hit.t;
            path.coneWidth += path.coneSpread * hit.t;
            if (rayDiff.valid)
            {
                rayDiff.dOdx += rayDiff.dDdx * hit.t;
                rayDiff.dOdy += rayDiff.dDdy * hit.t;
            }
            continue;
        }
        if (seenByCamera)
        {
            aovs.alpha = becomes == UCR_HIT_MATTE ? 0.0f : 1.0f;
            if (writeAovs)
            {
                float clipW = 1.0f;
                const ucr_float3 clip = ucr_transform_point_rows(params.worldToClip, path.scatterPoint, clipW);
                const UcrInstanceGpu inst = scene.instances[hit.instance];
                ucr_write_first_hit(aovs, clamp(0.5f * clip.z + 0.5f, 0.0f, 1.0f), inst.primId, inst.instanceId,
                                    scene.meshes[inst.mesh].faceIds[hit.primitive]);
            }
        }
        if (becomes == UCR_HIT_SHOWN)
            return path.radiance;
        if (becomes == UCR_HIT_ENDS || becomes == UCR_HIT_MATTE)
            break;
        if (next.leaves)
            rayDiff.valid = false;

        // The shadow ray is traced last, when the path is already set up to go on: what was needed of the
        // hit, its material and its closure is used up.
        if (next.lit)
        {
            const float clear =
                ucr_shadow_transmittance(params, scene, tracer, textures, next.shadowOrigin, next.shadowDirection,
                                         next.shadowEnd, next.shadowMask, next.shadowLight);
            // With shadow controls, what is shadowed may still have a share of the light.
            const bool controlled = ucr_feature_light_links && next.shadowLight != UCR_NO_EMITTER;
            ucr_float3 transmittance = ucr_shadowed(scene, next.shadowLight, clear);
            if (volumes && (clear > 0.0f || controlled))
                transmittance *= ucr_volume_transmittance(scene.volumes, params.volumeCount, next.shadowOrigin,
                                                          next.shadowDirection, next.shadowEnd, volumeRng);
            const ucr_float3 reached = next.light * transmittance;
            const float scale = ucr_clamp_indirect_scale(reached, lightClamp);
            path.radiance += reached * scale;
            if (ucr_feature_aovs)
                aov.addSampled(seen.lightDiffuse * transmittance * scale,
                               (next.light - seen.lightDiffuse) * transmittance * scale, !next.above, seen.lightEnd);
        }

        // What follows the light: its path's end is told before the path is told of the next event, and
        // a guide's vertex has gathered it.
        if (ucr_feature_aovs && next.leaves)
            aov.scatter(path.response.diffuse, next.delta, next.through, seen.lobeChoice);
        if (ucr_feature_guiding && next.guideVertex)
            guiding.gathered[guiding.count++] = ucr_luminance(path.radiance);
        if (!next.goesOn)
            break;
    }

    if (ucr_feature_cache && cache.on)
    {
        const ucr_float3 light =
            (path.radiance - cache.before) / max(cache.scale, ucr_make_float3(1e-6f, 1e-6f, 1e-6f));
        if (ucr_is_finite(light))
        {
            ucr_global UcrCacheSample* keep = scene.cache.samples + scene.cache.sample;
            for (int k = 0; k < 3; ++k)
                keep->light[k] = light[k];
            keep->valid = 1.0f;
        }
    }

    // What came back along each training vertex's direction: the radiance gathered after it,
    // over the throughput that carried it.
    if (ucr_feature_guiding && guiding.count > 0u)
    {
        const float total = ucr_luminance(path.radiance);
        for (uint32_t i = 0; i < guiding.count; ++i)
            ucr_guide_add(scene.guide, guiding.cells[i], guiding.directions[i],
                          (total - guiding.gathered[i]) * guiding.scale[i]);
    }
    return path.radiance;
}

// Whether the camera has a lens rather than a pinhole. (A focus on the near plane leaves only lensFar.)
ucr_device_fn bool ucr_has_lens(ucr_constant UcrFrameParams& params)
{
    return params.lensNear[0] != 0.0f || params.lensFar[0] != 0.0f;
}

// A point of the unit disc, evenly, with neighbours staying neighbours (Shirley and Chiu 1997).
ucr_device_fn void ucr_lens_point(float u, float v, ucr_private float& x, ucr_private float& y)
{
    const float a = 2.0f * u - 1.0f, b = 2.0f * v - 1.0f;
    const float quarter = 0.78539816f;
    x = y = 0.0f;
    if (a == 0.0f && b == 0.0f)
        return;
    const bool wide = abs(a) > abs(b);
    const float r = wide ? a : b;
    const float angle = wide ? quarter * (b / a) : quarter * (2.0f - a / b);
    x = r * cos(angle);
    y = r * sin(angle);
}

// A camera ray through the film position (px, py) and the point (lx, ly) of the unit lens, from the
// near to the far plane, at a time of the shutter.
ucr_device_fn void ucr_camera_ray(ucr_constant UcrFrameParams& params,
                                  float px,
                                  float py,
                                  float time,
                                  float lx,
                                  float ly,
                                  ucr_private ucr_float3& origin,
                                  ucr_private ucr_float3& direction)
{
    const float nx = px * params.ndcScale[0] + params.ndcOffset[0];
    const float ny = py * params.ndcScale[1] + params.ndcOffset[1];
    const ucr_float3 atNear = ucr_make_float3(nx + lx * params.lensNear[0], ny + ly * params.lensNear[1], -1.0f);
    const ucr_float3 atFar = ucr_make_float3(nx + lx * params.lensFar[0], ny + ly * params.lensFar[1], 1.0f);
    float w = 1.0f;
    ucr_float3 nearPoint, farPoint;
    if (params.cameraKeys < 2u)
    {
        nearPoint = ucr_transform_point_rows(params.clipToWorld, atNear, w);
        farPoint = ucr_transform_point_rows(params.clipToWorld, atFar, w);
    }
    else
    {
        float f;
        const uint32_t k = ucr_motion_key(params.cameraKeys, time, f) * 16u;
        ucr_constant float* from = params.cameraMotion + k;
        ucr_constant float* to = from + 16u;
        nearPoint = ucr_transform_point_rows(from, atNear, w) * (1.0f - f) +
                    ucr_transform_point_rows(to, atNear, w) * f;
        farPoint = ucr_transform_point_rows(from, atFar, w) * (1.0f - f) +
                   ucr_transform_point_rows(to, atFar, w) * f;
    }
    origin = nearPoint;
    direction = normalize(farPoint - nearPoint);
}

// One-pixel camera ray differentials (dO/dx, dD/dx, dO/dy, dD/dy) for primary texture mipmapping.
ucr_device_fn UcrRayDiff ucr_camera_ray_diff(ucr_constant UcrFrameParams& params,
                                             float px,
                                             float py,
                                             float time,
                                             float lx,
                                             float ly,
                                             ucr_float3 origin,
                                             ucr_float3 direction)
{
    ucr_float3 ox, dx, oy, dy;
    ucr_camera_ray(params, px + 1.0f, py, time, lx, ly, ox, dx);
    ucr_camera_ray(params, px, py + 1.0f, time, lx, ly, oy, dy);
    UcrRayDiff diff;
    diff.dOdx = ox - origin;
    diff.dDdx = dx - direction;
    diff.dOdy = oy - origin;
    diff.dDdy = dy - direction;
    diff.valid = true;
    return diff;
}
