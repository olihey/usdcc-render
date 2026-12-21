// Points and curves are solid in Embree: a ray that starts inside a sphere or a tube hits its wall
// on the way out. OptiX's built-in spheres and curves report no hit to such a ray, and Metal's none
// to one that starts just inside, where a refracted ray does. So their tracers look for that wall
// too, backwards: a ray from beyond it towards the origin enters through it. The forward search
// has already found every triangle and every wall entered before its hit, so what the backward one
// finds nearer than that hit is a wall the ray leaves through.
//
// The scene tables (device/scene_tables.cpp, solidExtent) give a sphere around the points and
// curves that are not hair (whose BSDF has the inside of the fibre, and whose back walls rays pass
// through) and the longest way through one of them. Only a ray that starts inside that sphere can
// start inside one of them, and it leaves it before that far.
#pragma once

#include "kernel/compat/compat.h"

// Where the backward search for walls before end starts: no further than a ray that starts inside
// one of the solids goes before it leaves it, nor than where it leaves the sphere around them.
// 0 when there is nothing to search for (no solids, or a ray from outside the sphere).
ucr_device_fn float ucr_solid_search_from(ucr_float3 centre, float radius, float reach, ucr_float3 origin,
                                          ucr_float3 direction, float end)
{
    if (!(reach > 0.0f))
        return 0.0f;
    const ucr_float3 oc = origin - centre;
    const float a = dot(direction, direction);
    const float b = dot(oc, direction);
    const float c = dot(oc, oc) - radius * radius;
    const float disc = b * b - a * c;
    if (c > 0.0f || disc <= 0.0f || a <= 0.0f)
        return 0.0f;
    const float leave = (-b + sqrt(disc)) / a;
    return min(min(end, reach), leave);
}

// How far from its start the backward search begins to count hits: it starts on the surface the
// forward search hit, which a tracer that reports both sides of a surface would find again there.
// As far as rays are moved off surfaces (ucr_offset_origin).
ucr_device_fn float ucr_solid_search_skip(ucr_float3 p)
{
    return 1e-4f * max(max(fabs(p.x), fabs(p.y)), max(fabs(p.z), 1.0f));
}

// The forward hit's distance against the backward search's, which found a wall at back from far:
// whether that wall is nearer than what the forward search hit (and not that same surface).
ucr_device_fn bool ucr_solid_wall_nearer(bool hit, float hitT, float far, float back)
{
    const float t = far - back;
    return !hit || t < hitT * 0.99999f;
}
