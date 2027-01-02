// UsdLux lights: sampling from a shading point, ray hits for multiple importance sampling, and
// shaping (docs/ARCHITECTURE.md §7.2).
//
// Conventions, as UsdLux defines them: rect and disk lights lie in their local XY plane and emit
// towards -Z from that face only; a cylinder lies along local X and emits from its side, not its
// caps; a sphere emits all round. Sizes are in world space (the observer applies the transform's
// scale). Radiance is intensity * 2^exposure * colour (* colour temperature), divided by the
// world area when normalize is on.
//
// Lights are not geometry: they are never seen by camera rays and never block a ray. A path's
// BSDF ray adds the emission of every light it passes before the surface it hits, weighted
// against next event estimation by the power heuristic.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"

// The scene features of kernel/material/material_types.h that the light code depends on.
#if defined(__METAL_VERSION__)
constant bool ucr_feature_local_lights_fc [[function_constant(4)]];
constant bool ucr_feature_dome_texture_fc [[function_constant(5)]];
constant bool ucr_feature_emitters_fc [[function_constant(6)]];
constant bool ucr_feature_cutouts_fc [[function_constant(7)]];
constant bool ucr_feature_light_walk_fc [[function_constant(19)]];
constant bool ucr_feature_local_lights =
    is_function_constant_defined(ucr_feature_local_lights_fc) ? ucr_feature_local_lights_fc : true;
constant bool ucr_feature_dome_texture =
    is_function_constant_defined(ucr_feature_dome_texture_fc) ? ucr_feature_dome_texture_fc : true;
constant bool ucr_feature_emitters =
    is_function_constant_defined(ucr_feature_emitters_fc) ? ucr_feature_emitters_fc : true;
constant bool ucr_feature_cutouts =
    is_function_constant_defined(ucr_feature_cutouts_fc) ? ucr_feature_cutouts_fc : true;
constant bool ucr_feature_light_walk =
    is_function_constant_defined(ucr_feature_light_walk_fc) ? ucr_feature_light_walk_fc : true;
#else
#ifndef ucr_feature_local_lights
#define ucr_feature_local_lights true
#endif
#ifndef ucr_feature_dome_texture
#define ucr_feature_dome_texture true
#endif
#ifndef ucr_feature_emitters
#define ucr_feature_emitters true
#endif
#ifndef ucr_feature_cutouts
#define ucr_feature_cutouts true
#endif
#ifndef ucr_feature_light_walk
#define ucr_feature_light_walk true
#endif
#endif
// What the kernels OptiX compiles for a scene leave out besides (UCR_FEATURE_LIGHT_*).
#ifndef ucr_feature_few_emitters
#define ucr_feature_few_emitters true
#endif
#ifndef ucr_feature_light_type
#define ucr_feature_light_type(type) true
#define ucr_feature_light_shaping true
#define ucr_feature_light_links true
#define ucr_feature_light_response true
#endif

// Whether a light is of a type (UCR_LIGHT_*): false without looking when the scene has none.
#define ucr_light_is(light, of) (ucr_feature_light_type(of) && (light).type == (of))

// A light sample as next event estimation uses it.
struct UcrLightSample
{
    ucr_float3 direction;  // from the shading point, unit length
    float distance;        // to the point on the light; UCR_LIGHT_INFINITE for distant lights
    ucr_float3 radiance;   // arriving along direction, shaping applied
    float pdf;             // solid angle; 0 when the sample is unusable
    bool delta;            // a point or a zero-angle distant light: no BSDF ray can hit it
    float diffuse;         // the light's multipliers (UcrLightGpu), set by ucr_sample_light
    float specular;
    // The light, when it has shadow controls (UCR_LIGHT_SHADOW_CONTROLS), for its shadow ray;
    // UCR_NO_EMITTER otherwise. Set by ucr_sample_light.
    uint32_t shadowLight;
};

#define UCR_LIGHT_INFINITE 1e30f

#define ucr_light_vec(v) ucr_make_float3((v)[0], (v)[1], (v)[2])

// UsdLux shaping (UsdLuxShapingAPI): the emission towards a direction leaving the light, by its
// angle to the light's axis (its -Z). Focus is |cos|^focus blending focusTint towards white; the
// cone cuts off past its angle, eased in by a smoothstep from coneSmoothStart.
ucr_device_fn ucr_float3 ucr_light_shaping(ucr_in(UcrLightGpu) light, ucr_global const float* data, ucr_float3 leaving)
{
    ucr_float3 scale = ucr_make_float3(1.0f, 1.0f, 1.0f);
    if (!ucr_feature_light_shaping || (light.flags & UCR_LIGHT_SHAPED) == 0u)
        return scale;
    const float cosTheta = clamp(dot(leaving, ucr_light_vec(light.normal)), -1.0f, 1.0f);
    if (light.focus > 0.0f)
    {
        const float f = pow(fabs(cosTheta), light.focus);
        const ucr_float3 tint = ucr_light_vec(light.focusTint);
        scale = tint + (ucr_make_float3(1.0f, 1.0f, 1.0f) - tint) * f;
    }
    const float theta = acos(cosTheta);
    if (light.coneSmoothStart < UCR_PI)
    {
        float cut = 1.0f;
        if (theta > light.coneAngle)
            cut = 0.0f;
        else if (theta > light.coneSmoothStart)
        {
            const float x = (theta - light.coneSmoothStart) / max(light.coneAngle - light.coneSmoothStart, 1e-6f);
            cut = 1.0f - x * x * (3.0f - 2.0f * x);
        }
        scale = scale * cut;
    }
    if ((light.flags & UCR_LIGHT_IES) != 0u)
    {
        // UsdLux's angle scale about theta 0 (positive) or pi (negative); past the profile it is dark.
        float thetaIes = theta;
        if (light.iesAngleScale > 0.0f)
            thetaIes = theta / light.iesAngleScale;
        else if (light.iesAngleScale < 0.0f)
            thetaIes = (theta - UCR_PI) / -light.iesAngleScale + UCR_PI;
        float value = 0.0f;
        if (thetaIes >= 0.0f && thetaIes <= UCR_PI && light.mapHeight >= 2u && light.mapWidth >= 1u)
        {
            float phi = atan2(dot(leaving, ucr_light_vec(light.axisV)), dot(leaving, ucr_light_vec(light.axisU)));
            if (phi < 0.0f)
                phi += 2.0f * UCR_PI;
            const float y = thetaIes * UCR_INV_PI * float(light.mapHeight - 1u);
            const uint32_t r0 = min(uint32_t(y), light.mapHeight - 2u);
            const float ty = min(y - float(r0), 1.0f);
            const float x = phi * (0.5f * UCR_INV_PI) * float(light.mapWidth);
            const uint32_t c0 = min(uint32_t(x), light.mapWidth - 1u);
            const uint32_t c1 = c0 + 1u == light.mapWidth ? 0u : c0 + 1u;
            const float tx = clamp(x - float(c0), 0.0f, 1.0f);
            ucr_global const float* row0 = data + light.dataOffset + r0 * light.mapWidth;
            ucr_global const float* row1 = row0 + light.mapWidth;
            const float v0 = row0[c0] + (row0[c1] - row0[c0]) * tx;
            const float v1 = row1[c0] + (row1[c1] - row1[c0]) * tx;
            value = v0 + (v1 - v0) * ty;
        }
        scale = scale * value;
    }
    return scale;
}

// Whether a light's radiance is scaled by a texture where it leaves it. A scene without shaped or
// textured lights has no code for either.
#define ucr_light_textured(light) (ucr_feature_light_shaping && ((light).flags & UCR_LIGHT_TEXTURED) != 0u)

// A rect light's texture (UsdLux texture:file) at a point of it. The image's first texel, its top
// left one, is at the light's (+X, +Y) and its last at (-X, -Y): it reads from where the light
// shines to, with the light's +Y up. A texture that cannot be read leaves the light its colour.
template <typename Textures>
ucr_device_fn ucr_float3 ucr_light_texture(ucr_in(UcrLightGpu) light, ucr_private Textures& textures, ucr_float3 point)
{
    const ucr_float3 x = point - ucr_light_vec(light.position);
    const float s = 0.5f - 0.5f * dot(x, ucr_light_vec(light.axisU)) / light.halfU;
    const float t = 0.5f + 0.5f * dot(x, ucr_light_vec(light.axisV)) / light.halfV;
    float c[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (!textures.sample(light.texture, s, t, UCR_ADDRESS_CLAMP, UCR_ADDRESS_CLAMP, c))
        return ucr_make_float3(1.0f, 1.0f, 1.0f);
    return ucr_make_float3(max(c[0], 0.0f), max(c[1], 0.0f), max(c[2], 0.0f));
}

// The pdf of directions uniform in a cone, from 1 - cos of its half angle. The difference has to come
// from what the angle is made of: of a cone of a few minutes of arc, 1 less a cosine has no digits left.
ucr_device_fn float ucr_cone_pdf(float oneMinusCos)
{
    return 1.0f / (2.0f * UCR_PI * oneMinusCos);
}

// A direction in such a cone round z, for u0, u1 in [0, 1).
ucr_device_fn ucr_float3 ucr_cone_sample(float oneMinusCos, float u0, float u1)
{
    const float v = u0 * oneMinusCos;
    const float sinT = sqrt(max(0.0f, v * (2.0f - v)));
    const float phi = 2.0f * UCR_PI * u1;
    return ucr_make_float3(cos(phi) * sinT, sin(phi) * sinT, 1.0f - v);
}

// 1 - cos of the half angle of the cone that a sphere of radius r subtends, its centre sqrt(d2) away.
ucr_device_fn float ucr_sphere_cone(float r, float d2)
{
    const float sin2 = r * r / d2;
    return sin2 / (1.0f + sqrt(max(0.0f, 1.0f - sin2)));
}

// The square of half the chord that a ray cuts from a sphere of radius r, negative where it misses:
// toC goes from its origin to the centre, b is toC along its direction d. By the distance of the centre
// from the ray, as a small sphere far away is lost in b * b - dot(toC, toC).
ucr_device_fn float ucr_sphere_chord2(ucr_float3 toC, ucr_float3 d, float b, float r)
{
    const ucr_float3 off = toC - d * b;
    return r * r - dot(off, off);
}

// A rectangle as seen from p, and the solid angle it subtends.
struct UcrSphericalRect
{
    ucr_float3 x, y, z;  // local frame: edges and the normal facing away from p
    float x0, y0, z0, x1, y1;
    float solidAngle;
};

// Below this solid angle a rectangle is sampled uniformly over its area: too few digits are left of
// the angles that sampling it by solid angle takes.
#define UCR_RECT_BY_AREA 1e-4f

ucr_device_fn UcrSphericalRect ucr_spherical_rect(ucr_in(UcrLightGpu) light, ucr_float3 p)
{
    UcrSphericalRect r;
    const ucr_float3 ex = ucr_light_vec(light.axisU);
    const ucr_float3 ey = ucr_light_vec(light.axisV);
    const ucr_float3 corner = ucr_light_vec(light.position) - ex * light.halfU - ey * light.halfV;
    r.x = ex;
    r.y = ey;
    r.z = cross(ex, ey);
    const ucr_float3 d = corner - p;
    r.z0 = dot(d, r.z);
    if (r.z0 > 0.0f)
    {
        r.z = -r.z;
        r.z0 = -r.z0;
    }
    r.x0 = dot(d, r.x);
    r.y0 = dot(d, r.y);
    r.x1 = r.x0 + 2.0f * light.halfU;
    r.y1 = r.y0 + 2.0f * light.halfV;
    // Two triangles, each by van Oosterom and Strackee (1983): the tangent of half its solid angle is
    // the triple product of its corners' directions, here from the rectangle's area, over a sum of
    // cosines. Nothing cancels, however small it is. The two angles add up in one arc tangent.
    const float zz = r.z0 * r.z0;
    const float i00 = 1.0f / sqrt(r.x0 * r.x0 + r.y0 * r.y0 + zz);
    const float i10 = 1.0f / sqrt(r.x1 * r.x1 + r.y0 * r.y0 + zz);
    const float i11 = 1.0f / sqrt(r.x1 * r.x1 + r.y1 * r.y1 + zz);
    const float i01 = 1.0f / sqrt(r.x0 * r.x0 + r.y1 * r.y1 + zz);
    const float xx = r.x0 * r.x1 + zz, yy = r.y0 * r.y1 + zz;
    const float across = 1.0f + (xx + r.y0 * r.y1) * i00 * i11;
    const float d0 = across + (xx + r.y0 * r.y0) * i00 * i10 + (yy + r.x1 * r.x1) * i10 * i11;
    const float d1 = across + (xx + r.y1 * r.y1) * i11 * i01 + (yy + r.x0 * r.x0) * i01 * i00;
    const float triple = -r.z0 * (4.0f * light.halfU * light.halfV) * i00 * i11;
    const float t0 = triple * i10, t1 = triple * i01;
    r.solidAngle = triple > 0.0f ? 2.0f * atan2(t0 * d1 + t1 * d0, d0 * d1 - t0 * t1) : 0.0f;
    return r;
}

// A point of the rectangle for a direction uniform in its solid angle (Ureña et al. 2013, "An
// area-preserving parametrization for spherical rectangles").
ucr_device_fn ucr_float3 ucr_spherical_rect_sample(UcrSphericalRect r, ucr_float3 p, float u, float v)
{
    // The normals of the planes through p and an edge have one component along z that counts.
    const float zz = r.z0 * r.z0;
    const float b0 = -r.y0 / sqrt(zz + r.y0 * r.y0);
    const float b1 = r.y1 / sqrt(zz + r.y1 * r.y1);
    const float b3 = -r.x0 / sqrt(zz + r.x0 * r.x0);
    const float g2 = acos(clamp(-b1 * b3, -1.0f, 1.0f));
    const float g3 = acos(clamp(-b3 * b0, -1.0f, 1.0f));
    const float au = u * r.solidAngle + (2.0f * UCR_PI - g2 - g3);
    const float fu = (cos(au) * b0 - b1) / sin(au);
    float cu = (fu > 0.0f ? 1.0f : -1.0f) / sqrt(fu * fu + b0 * b0);
    cu = clamp(cu, -1.0f, 1.0f);
    float xu = -(cu * r.z0) / max(sqrt(1.0f - cu * cu), 1e-7f);
    xu = clamp(xu, r.x0, r.x1);
    const float dd = sqrt(xu * xu + r.z0 * r.z0);
    const float h0 = r.y0 / sqrt(dd * dd + r.y0 * r.y0);
    const float h1 = r.y1 / sqrt(dd * dd + r.y1 * r.y1);
    const float hv = h0 + v * (h1 - h0);
    const float hv2 = hv * hv;
    const float yv = hv2 < 1.0f - 1e-6f ? (hv * dd) / sqrt(1.0f - hv2) : r.y1;
    return p + r.x * xu + r.y * yv + r.z * r.z0;
}

// Samples a direction towards the light from p. u0, u1 in [0, 1).
ucr_device_fn UcrLightSample ucr_light_sample(ucr_in(UcrLightGpu) light, ucr_global const float* data, ucr_float3 p,
                                              float u0, float u1)
{
    UcrLightSample s;
    s.pdf = 0.0f;
    s.delta = false;
    s.distance = UCR_LIGHT_INFINITE;
    s.direction = ucr_make_float3(0.0f, 0.0f, 1.0f);
    s.radiance = ucr_light_vec(light.radiance);
    const ucr_float3 axis = ucr_light_vec(light.normal);

    if (ucr_light_is(light, UCR_LIGHT_DISTANT))
    {
        // A cone of directions round the light's direction (normal holds the direction
        // towards the light); a delta direction when its angle is zero.
        if (light.oneMinusCosHalfAngle <= 0.0f)
        {
            s.direction = axis;
            s.pdf = 1.0f;
            s.delta = true;
            return s;
        }
        s.direction = ucr_to_world(ucr_make_frame(axis), ucr_cone_sample(light.oneMinusCosHalfAngle, u0, u1));
        s.pdf = ucr_cone_pdf(light.oneMinusCosHalfAngle);
        return s;
    }

    if (!ucr_feature_local_lights)
        return s;
    const ucr_float3 c = ucr_light_vec(light.position);
    if (ucr_light_is(light, UCR_LIGHT_SPHERE))
    {
        const ucr_float3 toC = c - p;
        const float d2 = dot(toC, toC);
        const float r = light.halfU;
        if (r <= 0.0f || d2 <= r * r * 1.0001f)
        {
            // A point, or p on or inside the sphere: nothing to sample usefully.
            if (r > 0.0f)
                return s;
            const float d = sqrt(d2);
            s.direction = toC / d;
            s.distance = d;
            s.radiance = s.radiance * (1.0f / d2) * ucr_light_shaping(light, data, -s.direction);
            s.pdf = 1.0f;
            s.delta = true;
            return s;
        }
        // Uniform in the cone the sphere subtends.
        const float d = sqrt(d2);
        const float cone = ucr_sphere_cone(r, d2);
        s.direction = ucr_to_world(ucr_make_frame(toC / d), ucr_cone_sample(cone, u0, u1));
        // Distance to the near side of the sphere along the direction.
        const float b = dot(toC, s.direction);
        s.distance = b - sqrt(max(0.0f, ucr_sphere_chord2(toC, s.direction, b, r)));
        s.pdf = ucr_cone_pdf(cone);
        s.radiance = s.radiance * ucr_light_shaping(light, data, -s.direction);
        return s;
    }

    if (ucr_light_is(light, UCR_LIGHT_RECT))
    {
        // Only the -Z face emits.
        if (dot(p - c, axis) <= 0.0f)
            return s;
        const UcrSphericalRect r = ucr_spherical_rect(light, p);
        if (!(r.solidAngle > 0.0f))
            return s;
        const bool byArea = r.solidAngle < UCR_RECT_BY_AREA;
        const ucr_float3 toX =
            byArea ? c - p + r.x * ((2.0f * u0 - 1.0f) * light.halfU) + r.y * ((2.0f * u1 - 1.0f) * light.halfV)
                   : ucr_spherical_rect_sample(r, p, u0, u1) - p;
        s.distance = length(toX);
        s.direction = toX / s.distance;
        if (byArea)
        {
            const float cosL = -dot(s.direction, axis);
            if (cosL <= 1e-6f)
                return s;
            s.pdf = s.distance * s.distance / (cosL * light.area);
        }
        else
            s.pdf = 1.0f / r.solidAngle;
        s.radiance = s.radiance * ucr_light_shaping(light, data, -s.direction);
        return s;
    }

    if (!ucr_feature_light_type(UCR_LIGHT_DISK) && !ucr_feature_light_type(UCR_LIGHT_CYLINDER))
        return s;
    if (ucr_light_is(light, UCR_LIGHT_CYLINDER) && light.halfV <= 0.0f)
    {
        // A line, which a cylinder of no radius is: radiance holds the radiant intensity of each unit of
        // its length, seen from its side. At an angle from its axis it has the sine of that, as the side
        // of a thin cylinder has.
        const ucr_float3 ax = ucr_light_vec(light.axisU);
        const ucr_float3 toC = c - p;
        const float along = dot(toC, ax);
        const ucr_float3 foot = toC - ax * along;  // from p to the nearest point of the line's axis
        const float D2 = dot(foot, foot);
        const float D = sqrt(D2);
        if (!(D > 1e-6f))
            return s;  // seen end on
        // A point at an even angle as p sees the line, which takes each part by what arrives from it
        // but for the sine: the light over the chance of the point is intensity * sine / D.
        const float a0 = atan((along - light.halfU) / D), a1 = atan((along + light.halfU) / D);
        // Not tan: CUDA's keeps a table on a thread's stack, which its sin and cos here do not
        // (compat/cuda.h). The angle is between a quarter turn either way, so the cosine is above 0.
        const float angle = a0 + (a1 - a0) * u0;
        const float t = D * sin(angle) / cos(angle);
        const float d2 = D2 + t * t;
        s.distance = sqrt(d2);
        s.direction = (foot + ax * t) / s.distance;
        s.radiance = s.radiance * ((a1 - a0) / s.distance) * ucr_light_shaping(light, data, -s.direction);
        s.pdf = 1.0f;
        s.delta = true;
        return s;
    }
    // Disk and cylinder: uniform over the emitting area, converted to solid angle.
    ucr_float3 x;
    ucr_float3 n;
    if (ucr_light_is(light, UCR_LIGHT_DISK))
    {
        if (dot(p - c, axis) <= 0.0f)
            return s;
        // Concentric mapping of the unit square onto the disk (an ellipse when scaled).
        const float a = 2.0f * u0 - 1.0f, b = 2.0f * u1 - 1.0f;
        float rr = 0.0f, theta = 0.0f;
        if (a != 0.0f || b != 0.0f)
        {
            if (a * a > b * b)
            {
                rr = a;
                theta = (UCR_PI / 4.0f) * (b / a);
            }
            else
            {
                rr = b;
                theta = (UCR_PI / 2.0f) - (UCR_PI / 4.0f) * (a / b);
            }
        }
        x = c + ucr_light_vec(light.axisU) * (rr * cos(theta) * light.halfU) +
            ucr_light_vec(light.axisV) * (rr * sin(theta) * light.halfV);
        n = axis;
    }
    else
    {
        // Cylinder along axisU: a point on its side, the normal pointing out.
        const float along = (2.0f * u0 - 1.0f) * light.halfU;
        const float phi = 2.0f * UCR_PI * u1;
        const ucr_float3 ax = ucr_light_vec(light.axisU);
        const ucr_float3 av = ucr_light_vec(light.axisV);
        const ucr_float3 aw = cross(ax, av);
        n = av * cos(phi) + aw * sin(phi);
        x = c + ax * along + n * light.halfV;
    }
    const ucr_float3 toX = x - p;
    const float d2 = dot(toX, toX);
    s.distance = sqrt(d2);
    s.direction = toX / s.distance;
    const float cosL = -dot(s.direction, n);
    if (cosL <= 1e-6f || light.area <= 0.0f)
        return s;
    s.pdf = d2 / (cosL * light.area);
    s.radiance = s.radiance * ucr_light_shaping(light, data, -s.direction);
    return s;
}

// Where a ray from p along d meets the light's emitting surface before tMax: the distance, the
// radiance arriving and next event estimation's solid-angle pdf for that direction. False when
// it misses. Distant lights are handled with the dome, by direction.
ucr_device_fn bool ucr_light_hit(ucr_in(UcrLightGpu) light, ucr_global const float* data, ucr_float3 p, ucr_float3 d,
                                 float tMax, ucr_private float& t, ucr_private ucr_float3& radiance,
                                 ucr_private float& pdf)
{
    if (!ucr_feature_local_lights)
        return false;
    const ucr_float3 c = ucr_light_vec(light.position);
    const ucr_float3 axis = ucr_light_vec(light.normal);
    radiance = ucr_light_vec(light.radiance);
    if (ucr_light_is(light, UCR_LIGHT_RECT) || ucr_light_is(light, UCR_LIGHT_DISK))
    {
        const float denom = dot(d, axis);
        if (denom >= 0.0f)  // travelling with the emission: sees the back
            return false;
        t = dot(c - p, axis) / denom;
        if (!(t > 0.0f) || t >= tMax)
            return false;
        const ucr_float3 x = p + d * t - c;
        const float a = dot(x, ucr_light_vec(light.axisU)) / light.halfU;
        const float b = dot(x, ucr_light_vec(light.axisV)) / light.halfV;
        if (ucr_light_is(light, UCR_LIGHT_RECT) ? (fabs(a) > 1.0f || fabs(b) > 1.0f) : (a * a + b * b > 1.0f))
            return false;
        pdf = -denom > 1e-6f ? t * t / (-denom * light.area) : 0.0f;
        if (ucr_light_is(light, UCR_LIGHT_RECT))
        {
            const UcrSphericalRect r = ucr_spherical_rect(light, p);
            if (!(r.solidAngle < UCR_RECT_BY_AREA))
                pdf = 1.0f / r.solidAngle;
        }
        radiance = radiance * ucr_light_shaping(light, data, -d);
        return true;
    }
    if (ucr_light_is(light, UCR_LIGHT_SPHERE))
    {
        const float r = light.halfU;
        if (r <= 0.0f)
            return false;
        const ucr_float3 toC = c - p;
        const float d2 = dot(toC, toC);
        if (d2 <= r * r * 1.0001f)
            return false;
        const float b = dot(toC, d);
        const float disc = ucr_sphere_chord2(toC, d, b, r);
        if (disc < 0.0f)
            return false;
        t = b - sqrt(disc);
        if (!(t > 0.0f) || t >= tMax)
            return false;
        pdf = ucr_cone_pdf(ucr_sphere_cone(r, d2));
        radiance = radiance * ucr_light_shaping(light, data, -d);
        return true;
    }
    if (ucr_light_is(light, UCR_LIGHT_CYLINDER))
    {
        // The side of a cylinder along axisU, radius halfV, length 2 halfU.
        const ucr_float3 ax = ucr_light_vec(light.axisU);
        const ucr_float3 o = p - c;
        const ucr_float3 dp = d - ax * dot(d, ax);
        const ucr_float3 op = o - ax * dot(o, ax);
        const float A = dot(dp, dp);
        const float B = 2.0f * dot(dp, op);
        const float C = dot(op, op) - light.halfV * light.halfV;
        if (A < 1e-12f || C <= 0.0f || light.halfV <= 0.0f)  // parallel to the axis, inside, or a line
            return false;
        const float disc = B * B - 4.0f * A * C;
        if (disc < 0.0f)
            return false;
        t = (-B - sqrt(disc)) / (2.0f * A);
        if (!(t > 0.0f) || t >= tMax)
            return false;
        const ucr_float3 x = o + d * t;
        if (fabs(dot(x, ax)) > light.halfU)
            return false;
        const ucr_float3 n = normalize(x - ax * dot(x, ax));
        const float cosL = -dot(d, n);
        if (cosL <= 1e-6f)
            return false;
        pdf = t * t / (cosL * light.area);
        radiance = radiance * ucr_light_shaping(light, data, -d);
        return true;
    }
    return false;
}

// A distant light seen along d: its radiance and pdf when d is inside its cone.
ucr_device_fn bool ucr_distant_light_hit(ucr_in(UcrLightGpu) light, ucr_float3 d, ucr_private ucr_float3& radiance,
                                         ucr_private float& pdf)
{
    if (!ucr_light_is(light, UCR_LIGHT_DISTANT) || light.oneMinusCosHalfAngle <= 0.0f)
        return false;
    // The square of the distance between the ends of two unit vectors is 2 (1 - cos).
    const ucr_float3 apart = d - ucr_light_vec(light.normal);
    if (dot(apart, apart) > 2.0f * light.oneMinusCosHalfAngle)
        return false;
    radiance = ucr_light_vec(light.radiance);
    pdf = ucr_cone_pdf(light.oneMinusCosHalfAngle);
    return true;
}

// The power heuristic (beta 2) for the strategy with pdf a against one with pdf b, written as
// 1 / (1 + (b/a)^2) so large pdfs (near-specular lobes) do not overflow.
ucr_device_fn float ucr_power_heuristic(float a, float b)
{
    if (!(a > 0.0f))
        return 0.0f;
    const float r = b / a;
    return 1.0f / (1.0f + r * r);
}
