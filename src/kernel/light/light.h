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
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"

// The scene features of kernel/material/material_types.h that the light code depends on.
#if defined(__METAL_VERSION__)
constant bool ucr_feature_local_lights_fc [[function_constant(4)]];
constant bool ucr_feature_dome_texture_fc [[function_constant(5)]];
constant bool ucr_feature_emitters_fc [[function_constant(6)]];
constant bool ucr_feature_cutouts_fc [[function_constant(7)]];
constant bool ucr_feature_local_lights =
    is_function_constant_defined(ucr_feature_local_lights_fc) ? ucr_feature_local_lights_fc : true;
constant bool ucr_feature_dome_texture =
    is_function_constant_defined(ucr_feature_dome_texture_fc) ? ucr_feature_dome_texture_fc : true;
constant bool ucr_feature_emitters =
    is_function_constant_defined(ucr_feature_emitters_fc) ? ucr_feature_emitters_fc : true;
constant bool ucr_feature_cutouts =
    is_function_constant_defined(ucr_feature_cutouts_fc) ? ucr_feature_cutouts_fc : true;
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
#endif
// What the kernels OptiX compiles for a scene leave out besides (UCR_FEATURE_LIGHT_*).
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
};

#define UCR_LIGHT_INFINITE 1e30f

#define ucr_light_vec(v) ucr_make_float3((v)[0], (v)[1], (v)[2])

// UsdLux shaping (UsdLuxShapingAPI): the emission towards a direction leaving the light, by its
// angle to the light's axis (its -Z). Focus is |cos|^focus blending focusTint towards white; the
// cone cuts off past its angle, eased in by a smoothstep from coneSmoothStart.
ucr_device_fn ucr_float3 ucr_light_shaping(UcrLightGpu light, ucr_global const float* data, ucr_float3 leaving)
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

// The solid angle a rectangle subtends from p, and what sampling it needs (Ureña et al. 2013,
// "An area-preserving parametrization for spherical rectangles").
struct UcrSphericalRect
{
    ucr_float3 x, y, z;  // local frame: edges and the normal facing away from p
    float x0, y0, z0, x1, y1;
    float b0, b1, k, solidAngle;
};

ucr_device_fn UcrSphericalRect ucr_spherical_rect(UcrLightGpu light, ucr_float3 p)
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
    const ucr_float3 v00 = ucr_make_float3(r.x0, r.y0, r.z0);
    const ucr_float3 v01 = ucr_make_float3(r.x0, r.y1, r.z0);
    const ucr_float3 v10 = ucr_make_float3(r.x1, r.y0, r.z0);
    const ucr_float3 v11 = ucr_make_float3(r.x1, r.y1, r.z0);
    const ucr_float3 n0 = normalize(cross(v00, v10));
    const ucr_float3 n1 = normalize(cross(v10, v11));
    const ucr_float3 n2 = normalize(cross(v11, v01));
    const ucr_float3 n3 = normalize(cross(v01, v00));
    const float g0 = acos(clamp(-dot(n0, n1), -1.0f, 1.0f));
    const float g1 = acos(clamp(-dot(n1, n2), -1.0f, 1.0f));
    const float g2 = acos(clamp(-dot(n2, n3), -1.0f, 1.0f));
    const float g3 = acos(clamp(-dot(n3, n0), -1.0f, 1.0f));
    r.b0 = n0.z;
    r.b1 = n2.z;
    r.k = 2.0f * UCR_PI - g2 - g3;
    r.solidAngle = g0 + g1 - r.k;
    return r;
}

ucr_device_fn ucr_float3 ucr_spherical_rect_sample(UcrSphericalRect r, ucr_float3 p, float u, float v)
{
    const float au = u * r.solidAngle + r.k;
    const float fu = (cos(au) * r.b0 - r.b1) / sin(au);
    float cu = (fu > 0.0f ? 1.0f : -1.0f) / sqrt(fu * fu + r.b0 * r.b0);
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
ucr_device_fn UcrLightSample ucr_light_sample(UcrLightGpu light, ucr_global const float* data, ucr_float3 p,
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
        if (light.cosHalfAngle >= 1.0f)
        {
            s.direction = axis;
            s.pdf = 1.0f;
            s.delta = true;
            return s;
        }
        const float cosT = 1.0f - u0 * (1.0f - light.cosHalfAngle);
        const float sinT = sqrt(max(0.0f, 1.0f - cosT * cosT));
        const float phi = 2.0f * UCR_PI * u1;
        const UcrFrame f = ucr_make_frame(axis);
        s.direction = ucr_to_world(f, ucr_make_float3(cos(phi) * sinT, sin(phi) * sinT, cosT));
        s.pdf = 1.0f / (2.0f * UCR_PI * (1.0f - light.cosHalfAngle));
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
        const float sinMax2 = r * r / d2;
        const float cosMax = sqrt(max(0.0f, 1.0f - sinMax2));
        const float cosT = 1.0f - u0 * (1.0f - cosMax);
        const float sinT = sqrt(max(0.0f, 1.0f - cosT * cosT));
        const float phi = 2.0f * UCR_PI * u1;
        const UcrFrame f = ucr_make_frame(toC / d);
        s.direction = ucr_to_world(f, ucr_make_float3(cos(phi) * sinT, sin(phi) * sinT, cosT));
        // Distance to the near side of the sphere along the direction.
        const float b = dot(toC, s.direction);
        const float disc = max(0.0f, b * b - (d2 - r * r));
        s.distance = b - sqrt(disc);
        s.pdf = 1.0f / (2.0f * UCR_PI * (1.0f - cosMax));
        s.radiance = s.radiance * ucr_light_shaping(light, data, -s.direction);
        return s;
    }

    if (ucr_light_is(light, UCR_LIGHT_RECT))
    {
        // Only the -Z face emits.
        if (dot(p - c, axis) <= 0.0f)
            return s;
        const UcrSphericalRect r = ucr_spherical_rect(light, p);
        if (!(r.solidAngle > 1e-7f))
            return s;
        const ucr_float3 x = ucr_spherical_rect_sample(r, p, u0, u1);
        const ucr_float3 toX = x - p;
        s.distance = length(toX);
        s.direction = toX / s.distance;
        s.pdf = 1.0f / r.solidAngle;
        s.radiance = s.radiance * ucr_light_shaping(light, data, -s.direction);
        return s;
    }

    if (!ucr_feature_light_type(UCR_LIGHT_DISK) && !ucr_feature_light_type(UCR_LIGHT_CYLINDER))
        return s;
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
ucr_device_fn bool ucr_light_hit(UcrLightGpu light, ucr_global const float* data, ucr_float3 p, ucr_float3 d, float tMax,
                                 ucr_private float& t, ucr_private ucr_float3& radiance,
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
        if (ucr_light_is(light, UCR_LIGHT_RECT))
        {
            const UcrSphericalRect r = ucr_spherical_rect(light, p);
            pdf = r.solidAngle > 1e-7f ? 1.0f / r.solidAngle : 0.0f;
        }
        else
            pdf = t * t / (-denom * light.area);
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
        const float disc = b * b - (d2 - r * r);
        if (disc < 0.0f)
            return false;
        t = b - sqrt(disc);
        if (!(t > 0.0f) || t >= tMax)
            return false;
        const float cosMax = sqrt(max(0.0f, 1.0f - r * r / d2));
        pdf = 1.0f / (2.0f * UCR_PI * (1.0f - cosMax));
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
        if (A < 1e-12f || C <= 0.0f)  // parallel to the axis, or inside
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
ucr_device_fn bool ucr_distant_light_hit(UcrLightGpu light, ucr_float3 d, ucr_private ucr_float3& radiance,
                                         ucr_private float& pdf)
{
    if (!ucr_light_is(light, UCR_LIGHT_DISTANT) || light.cosHalfAngle >= 1.0f)
        return false;
    if (dot(d, ucr_light_vec(light.normal)) < light.cosHalfAngle)
        return false;
    radiance = ucr_light_vec(light.radiance);
    pdf = 1.0f / (2.0f * UCR_PI * (1.0f - light.cosHalfAngle));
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
