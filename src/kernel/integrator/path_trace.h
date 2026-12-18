// The path tracer, one pixel sample at a time (the megakernel driver of docs/ARCHITECTURE.md
// §7.1). Every surface is an OpenPBR surface whose inputs its material's program computes
// (§8). Backends supply ray queries and texture lookups:
//
//   UcrHit tracer.intersect(ucr_float3 origin, ucr_float3 direction, float tMax)
//   bool tracer.occluded(ucr_float3 origin, ucr_float3 direction, float tMax)
//   bool textures.sample(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
//                        float out[4])
#pragma once

#include "kernel/closure/openpbr.h"
#include "kernel/compat/compat.h"
#include "kernel/material/material_eval.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"
#include "kernel/util/random.h"

#define UCR_RAY_FAR 1e30f
// Cut-out surfaces a path may pass through without counting a bounce.
#define UCR_MAX_PASS_THROUGH 64u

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
    ucr_global const UcrInstr* materialCode;
    ucr_global const float* materialConstants;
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
    ucr_float3 objectPosition;
    ucr_float3 geometricNormal;  // faces the incoming ray
    ucr_float3 shadingNormal;    // on the same side as the geometric normal
    ucr_float3 objectNormal;     // interpolated, as authored
    ucr_float3 tangent;          // world space, along increasing s of "st"
    ucr_float3 bitangent;        // along increasing t
    bool frontFacing;            // the ray hit the side the geometric normal points to
    uint32_t material;
    uint32_t mesh;
    uint32_t instance;
    uint32_t primitive;
    uint32_t i0, i1, i2;         // vertex indices
    float u, v;
};

ucr_device_fn ucr_float3 ucr_instance_point(UcrInstanceGpu inst, ucr_float3 p)
{
    return ucr_make_float3(
        inst.objectToWorld[0] * p.x + inst.objectToWorld[1] * p.y + inst.objectToWorld[2] * p.z + inst.objectToWorld[3],
        inst.objectToWorld[4] * p.x + inst.objectToWorld[5] * p.y + inst.objectToWorld[6] * p.z + inst.objectToWorld[7],
        inst.objectToWorld[8] * p.x + inst.objectToWorld[9] * p.y + inst.objectToWorld[10] * p.z + inst.objectToWorld[11]);
}

ucr_device_fn ucr_float3 ucr_instance_vector(UcrInstanceGpu inst, ucr_float3 d)
{
    return ucr_make_float3(
        inst.objectToWorld[0] * d.x + inst.objectToWorld[1] * d.y + inst.objectToWorld[2] * d.z,
        inst.objectToWorld[4] * d.x + inst.objectToWorld[5] * d.y + inst.objectToWorld[6] * d.z,
        inst.objectToWorld[8] * d.x + inst.objectToWorld[9] * d.y + inst.objectToWorld[10] * d.z);
}

ucr_device_fn ucr_float3 ucr_instance_normal(UcrInstanceGpu inst, ucr_float3 n)
{
    return normalize(ucr_make_float3(
        inst.normalToWorld[0] * n.x + inst.normalToWorld[1] * n.y + inst.normalToWorld[2] * n.z,
        inst.normalToWorld[3] * n.x + inst.normalToWorld[4] * n.y + inst.normalToWorld[5] * n.z,
        inst.normalToWorld[6] * n.x + inst.normalToWorld[7] * n.y + inst.normalToWorld[8] * n.z));
}

// Reads one value of a primvar at a corner of a triangle.
ucr_device_fn void ucr_primvar_corner(UcrPrimvarGpu pv, uint32_t primitive, uint32_t corner,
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
ucr_device_fn int ucr_find_primvar(UcrMeshGpu mesh, uint32_t name)
{
    for (uint32_t p = 0; p < mesh.primvarCount; ++p)
        if (mesh.primvars[p].name == name)
            return int(p);
    return -1;
}

// The primvar interpolated at the hit. Elements the primvar does not have stay as they are in
// out (the fallback).
ucr_device_fn bool ucr_primvar_at(UcrMeshGpu mesh, uint32_t name, uint32_t primitive,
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
    for (uint32_t k = 0; k < pv.width; ++k)
        out[k] = a[k] * w + b[k] * u + c[k] * v;
    return true;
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
        const ucr_float3 n = ucr_load_float3(mesh.normals, n0) * w +
                             ucr_load_float3(mesh.normals, n1) * hit.u +
                             ucr_load_float3(mesh.normals, n2) * hit.v;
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
    const int st = ucr_find_primvar(mesh, UCR_PRIMVAR_ST);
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
    s.material = inst.material;
    return s;
}

// Moves a ray origin off the surface, scaled to the position's magnitude.
ucr_device_fn ucr_float3 ucr_offset_origin(ucr_float3 p, ucr_float3 n)
{
    const float scale = max(max(fabs(p.x), fabs(p.y)), max(fabs(p.z), 1.0f));
    return p + n * (1e-4f * scale);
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
    ucr_private Textures* textures;
    float timeCode;

    bool texture(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV,
                 ucr_private float* out) ucr_method
    {
        return textures->sample(id, u, v, addrU, addrV, out);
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
    // Object-space tangents are not kept; world space stands in.
    void tangent(uint32_t, ucr_private float* out) ucr_method { ucr_put_float3(surface.tangent, out); }
    void bitangent(uint32_t, ucr_private float* out) ucr_method { ucr_put_float3(surface.bitangent, out); }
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

ucr_device_fn ucr_float3 ucr_slot3(ucr_private const float* s, int slot)
{
    return ucr_make_float3(s[slot], s[slot + 1], s[slot + 2]);
}

// A direction slot, or fallback when the material left it at zero.
ucr_device_fn ucr_float3 ucr_slot_direction(ucr_private const float* s, int slot, ucr_float3 fallback)
{
    const ucr_float3 d = ucr_slot3(s, slot);
    const float l = dot(d, d);
    return l > 1e-12f ? d * (1.0f / sqrt(l)) : fallback;
}

ucr_device_fn OpenPBR_ResolvedInputs ucr_resolve_openpbr(ucr_private const float* s)
{
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();
    in.base_weight = s[UCR_SLOT_BASE_WEIGHT];
    in.base_color = ucr_slot3(s, UCR_SLOT_BASE_COLOR);
    in.base_diffuse_roughness = s[UCR_SLOT_BASE_DIFFUSE_ROUGHNESS];
    in.base_metalness = s[UCR_SLOT_BASE_METALNESS];
    in.subsurface_weight = s[UCR_SLOT_SUBSURFACE_WEIGHT];
    in.subsurface_color = ucr_slot3(s, UCR_SLOT_SUBSURFACE_COLOR);
    in.subsurface_radius = s[UCR_SLOT_SUBSURFACE_RADIUS];
    in.subsurface_radius_scale = ucr_slot3(s, UCR_SLOT_SUBSURFACE_RADIUS_SCALE);
    in.subsurface_scatter_anisotropy = s[UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY];
    in.specular_weight = s[UCR_SLOT_SPECULAR_WEIGHT];
    in.specular_color = ucr_slot3(s, UCR_SLOT_SPECULAR_COLOR);
    in.specular_roughness = s[UCR_SLOT_SPECULAR_ROUGHNESS];
    in.specular_roughness_anisotropy = s[UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY];
    in.specular_ior = s[UCR_SLOT_SPECULAR_IOR];
    in.coat_weight = s[UCR_SLOT_COAT_WEIGHT];
    in.coat_color = ucr_slot3(s, UCR_SLOT_COAT_COLOR);
    in.coat_roughness = s[UCR_SLOT_COAT_ROUGHNESS];
    in.coat_roughness_anisotropy = s[UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY];
    in.coat_ior = s[UCR_SLOT_COAT_IOR];
    in.coat_darkening = s[UCR_SLOT_COAT_DARKENING];
    in.fuzz_weight = s[UCR_SLOT_FUZZ_WEIGHT];
    in.fuzz_color = ucr_slot3(s, UCR_SLOT_FUZZ_COLOR);
    in.fuzz_roughness = s[UCR_SLOT_FUZZ_ROUGHNESS];
    in.transmission_weight = s[UCR_SLOT_TRANSMISSION_WEIGHT];
    in.transmission_color = ucr_slot3(s, UCR_SLOT_TRANSMISSION_COLOR);
    in.transmission_depth = s[UCR_SLOT_TRANSMISSION_DEPTH];
    in.transmission_scatter = ucr_slot3(s, UCR_SLOT_TRANSMISSION_SCATTER);
    in.transmission_scatter_anisotropy = s[UCR_SLOT_TRANSMISSION_SCATTER_ANISOTROPY];
    in.transmission_dispersion_scale = s[UCR_SLOT_TRANSMISSION_DISPERSION_SCALE];
    in.transmission_dispersion_abbe_number = s[UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER];
    in.thin_film_weight = s[UCR_SLOT_THIN_FILM_WEIGHT];
    in.thin_film_thickness = s[UCR_SLOT_THIN_FILM_THICKNESS];
    in.thin_film_ior = s[UCR_SLOT_THIN_FILM_IOR];
    in.emission_luminance = s[UCR_SLOT_EMISSION_LUMINANCE];
    in.emission_color = ucr_slot3(s, UCR_SLOT_EMISSION_COLOR);
    in.geometry_opacity = s[UCR_SLOT_GEOMETRY_OPACITY];
    in.geometry_thin_walled = s[UCR_SLOT_GEOMETRY_THIN_WALLED] != 0.0f;
    return in;
}

template <typename Tracer, typename Textures>
ucr_device_fn ucr_float3 ucr_path_trace(ucr_constant UcrFrameParams& params,
                                        UcrSceneView scene,
                                        ucr_private Tracer& tracer,
                                        ucr_private Textures& textures,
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

    // The medium the path is in: the interior of the last volumetric surface it entered.
    bool inVolume = false;
    OpenPBR_HomogeneousVolume volume = openpbr_make_empty_volume();
    uint32_t passThrough = 0;
    bool primary = true;  // nothing scattered the path yet (cut-outs pass it on unchanged)

    for (uint32_t bounce = 0; bounce <= params.maxBounces;)
    {
        const UcrHit hit = tracer.intersect(origin, direction, UCR_RAY_FAR);

        // Scattering inside a volume, before the next surface.
        if (ucr_feature_translucency && inVolume && openpbr_is_homogeneous_volume(volume))
        {
            const float tSurface = hit.hit ? hit.t : UCR_RAY_FAR;
            float tEvent = UCR_RAY_FAR;
            openpbr_sample_event_distance(volume, throughput, min(ucr_rng_next(rng), 0.99999994f), tEvent);
            if (tEvent < tSurface)
            {
                throughput *= openpbr_calculate_weight_for_event_at_distance(volume, throughput, tEvent);
                origin = origin + direction * tEvent;
                const float r0 = ucr_rng_next(rng);
                const float r1 = ucr_rng_next(rng);
                direction = openpbr_sample_anisotropic_phase_function(volume, -direction, vec2(r0, r1));
                ++bounce;
                primary = false;
                continue;
            }
            throughput *= openpbr_calculate_weight_for_surface_at_distance(volume, throughput, tSurface);
        }

        if (!hit.hit)
        {
            if (!primary || (params.flags & UCR_FRAME_DOME_VISIBLE_TO_CAMERA) != 0u)
                radiance += throughput * dome;
            break;
        }

        const UcrSurface surface = ucr_surface_at(scene, hit, direction);
        const UcrMaterialGpu material = scene.materials[surface.material];

        // The material's inputs: folded constants, then the program for what varies.
        float slots[UCR_SLOT_STORAGE];
        for (int i = 0; i < UCR_SLOT_STORAGE; ++i)
            slots[i] = material.slots[i];
        if (material.codeCount > 0u)
        {
            UcrShadingEnv<Textures> env;
            env.mesh = scene.meshes[surface.mesh];
            env.instance = scene.instances[surface.instance];
            env.surface = surface;
            env.textures = &textures;
            env.timeCode = 0.0f;
            ucr_material_run(scene.materialCode + material.codeOffset, material.codeCount,
                             scene.materialConstants + material.constOffset, slots, env);
        }

        // Cut-outs: the path passes through with the probability of transparency.
        if ((material.flags & UCR_MATERIAL_HAS_OPACITY) != 0u)
        {
            const float opacity = clamp(slots[UCR_SLOT_GEOMETRY_OPACITY], 0.0f, 1.0f);
            if (opacity < 1.0f && ucr_rng_next(rng) >= opacity)
            {
                if (++passThrough > UCR_MAX_PASS_THROUGH)
                    break;
                origin = ucr_offset_origin(surface.position, -surface.geometricNormal);
                continue;
            }
        }

        if (primary)
        {
            aovs.alpha = 1.0f;
            if (writeAovs)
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
        }

        if (params.debugView != UCR_DEBUG_VIEW_NONE && params.debugView != UCR_DEBUG_VIEW_SAMPLE_COUNT)
        {
            if (params.debugView == UCR_DEBUG_VIEW_SHADING_NORMAL)
                return ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_NORMAL, surface.shadingNormal) * 0.5f +
                       ucr_make_float3(0.5f, 0.5f, 0.5f);
            if (params.debugView == UCR_DEBUG_VIEW_GEOMETRIC_NORMAL)
                return surface.geometricNormal * 0.5f + ucr_make_float3(0.5f, 0.5f, 0.5f);
            return ucr_slot3(slots, UCR_SLOT_BASE_COLOR);
        }

        OpenPBR_ResolvedInputs inputs = ucr_resolve_openpbr(slots);
        // A volumetric surface is an interface between outside and inside, so it keeps its
        // outward normal and OpenPBR tells the sides apart. Other surfaces face the viewer.
        const bool volumetric = ucr_feature_translucency && !inputs.geometry_thin_walled &&
                                (inputs.transmission_weight > 0.0f || inputs.subsurface_weight > 0.0f);
        const bool transmissive = ucr_feature_translucency && (volumetric || inputs.transmission_weight > 0.0f ||
                                  (inputs.geometry_thin_walled && inputs.subsurface_weight > 0.0f));
        const float side = volumetric && !surface.frontFacing ? -1.0f : 1.0f;
        const ucr_float3 wo = -direction;

        ucr_float3 n = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_NORMAL, surface.shadingNormal);
        if (dot(n, surface.geometricNormal) < 0.0f)
            n = -n;
        // Where the shading normal faces away from the viewer (silhouettes of coarse meshes,
        // steep normal maps) the geometric normal takes over.
        if (dot(n, wo) <= 1e-4f)
            n = surface.geometricNormal;
        const ucr_float3 t = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_TANGENT, surface.tangent);
        const float handed =
            dot(cross(surface.shadingNormal, surface.tangent), surface.bitangent) < 0.0f ? -1.0f : 1.0f;
        inputs.geometry_basis = openpbr_make_basis(n * side, t, handed);
        ucr_float3 cn = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_COAT_NORMAL, n);
        if (dot(cn, surface.geometricNormal) < 0.0f)
            cn = -cn;
        if (dot(cn, wo) <= 1e-4f)
            cn = surface.geometricNormal;
        const ucr_float3 ct = ucr_slot_direction(slots, UCR_SLOT_GEOMETRY_COAT_TANGENT, t);
        inputs.geometry_coat_basis = openpbr_make_basis(cn * side, ct, handed);

        const OpenPBR_PreparedBsdf prepared = openpbr_prepare(
            inputs, throughput, OpenPBR_BaseRgbWavelengths_nm, OpenPBR_VacuumIor, wo);

        radiance += throughput * prepared.emission;
        if (bounce == params.maxBounces)
            break;

        // Next event estimation for one distant light, picked at random (BSDF sampling can
        // never hit one). Only its contribution is kept: the shadow ray is traced once the
        // BSDF is no longer needed, so its large state is not live across a ray query.
        ucr_float3 lightContribution = ucr_make_float3(0.0f, 0.0f, 0.0f);
        ucr_float3 toLight = ucr_make_float3(0.0f, 0.0f, 1.0f);
        if (params.distantLightCount > 0u)
        {
            const uint32_t l =
                min(uint32_t(ucr_rng_next(rng) * float(params.distantLightCount)), params.distantLightCount - 1u);
            const UcrDistantLightGpu light = scene.distantLights[l];
            toLight = ucr_make_float3(light.direction[0], light.direction[1], light.direction[2]);
            if (transmissive || dot(toLight, surface.geometricNormal) > 0.0f)
            {
                const ucr_float3 f = openpbr_get_sum_of_diffuse_specular(openpbr_eval(prepared, toLight));
                if (ucr_luminance(f) > 0.0f)
                    lightContribution = throughput * f * float(params.distantLightCount) *
                                        ucr_make_float3(light.irradiance[0], light.irradiance[1], light.irradiance[2]);
            }
        }

        // Continue the path.
        const float r0 = ucr_rng_next(rng);
        const float r1 = ucr_rng_next(rng);
        const float r2 = ucr_rng_next(rng);
        ucr_float3 wi;
        OpenPBR_DiffuseSpecular weight;
        float pdf = 0.0f;
        OpenPBR_BsdfLobeType lobe;
        openpbr_sample(prepared, ucr_make_float3(r0, r1, r2), wi, weight, pdf, lobe);
        const bool enteredVolume = volumetric && pdf > 0.0f;
        OpenPBR_HomogeneousVolume nextVolume = volume;
        if (enteredVolume)
            nextVolume = prepared.volume;

        if (ucr_luminance(lightContribution) > 0.0f)
        {
            const bool above = dot(toLight, surface.geometricNormal) > 0.0f;
            const ucr_float3 shadowOrigin = ucr_offset_origin(
                surface.position, above ? surface.geometricNormal : -surface.geometricNormal);
            if (!tracer.occluded(shadowOrigin, toLight, UCR_RAY_FAR))
                radiance += lightContribution;
        }

        if (!(pdf > 0.0f))
            break;
        throughput *= openpbr_get_sum_of_diffuse_specular(weight);

        const bool through = dot(wi, surface.geometricNormal) < 0.0f;
        if (through && !transmissive)
            break;
        if (volumetric)
        {
            // Inside after this event: refracted in from outside, or reflected back inside.
            const bool inside = surface.frontFacing ? through : !through;
            inVolume = inside;
            volume = inside ? nextVolume : openpbr_make_empty_volume();
        }

        // Russian roulette from the third bounce on.
        if (bounce >= 2)
        {
            const float survive = clamp(max(max(throughput.x, throughput.y), throughput.z), 0.05f, 1.0f);
            if (ucr_rng_next(rng) >= survive)
                break;
            throughput *= 1.0f / survive;
        }

        origin = ucr_offset_origin(surface.position,
                                   through ? -surface.geometricNormal : surface.geometricNormal);
        direction = wi;
        primary = false;
        ++bounce;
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
