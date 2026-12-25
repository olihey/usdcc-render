// Picking a light for next event estimation (docs/ARCHITECTURE.md §7.2): the light tree over
// local lights and emissive triangles, descended by each child's importance at the shading
// point (Estevez and Kulla 2018, "Importance Sampling of Many Lights"), against the distant
// lights and textured domes by theirs. Importances are irradiance estimates; the probability of
// a pick is recomputed the same way for MIS when a BSDF ray reaches the light.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/light/light.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"
#include "kernel/volume/volume.h"

struct UcrLightPicker
{
    ucr_global const UcrLightGpu* lights;
    ucr_global const UcrLightTreeNodeGpu* nodes;
    ucr_global const UcrEmitterGpu* emitters;
    uint32_t infiniteCount;
    uint32_t emitterCount;
};

// cos(max(a - b, 0)) from the cosines and sines of a and b.
ucr_device_fn float ucr_cos_sub_clamped(float cosA, float sinA, float cosB, float sinB)
{
    return cosA >= cosB ? 1.0f : cosA * cosB + sinA * sinB;
}

// How much a node may light a point with normal n (both sides when twoSided): its power over the
// squared distance, by the best cosines its bounds allow at the receiver and at the emitters.
ucr_device_fn float ucr_node_importance(UcrLightTreeNodeGpu node, ucr_float3 p, ucr_float3 n, bool twoSided)
{
    if (!(node.energy > 0.0f))
        return 0.0f;
    const ucr_float3 lo = ucr_make_float3(node.bboxMin[0], node.bboxMin[1], node.bboxMin[2]);
    const ucr_float3 hi = ucr_make_float3(node.bboxMax[0], node.bboxMax[1], node.bboxMax[2]);
    const ucr_float3 c = (lo + hi) * 0.5f;
    const ucr_float3 ext = hi - c;
    const float r2 = dot(ext, ext);
    const ucr_float3 v = c - p;
    const float d2 = dot(v, v);
    // Inside the bounds every direction may matter.
    if (d2 <= r2)
        return node.energy / max(r2, 1e-12f);
    const float d = sqrt(d2);
    const ucr_float3 dir = v / d;
    const float sinU = sqrt(r2 / d2);
    const float cosU = sqrt(max(0.0f, 1.0f - sinU * sinU));

    // At the receiver: the angle to the bounds less the angle they subtend.
    float cosI = dot(n, dir);
    if (twoSided)
        cosI = fabs(cosI);
    if (ucr_is_volume_normal(n))
        cosI = 1.0f;
    const float cosIp = ucr_cos_sub_clamped(cosI, sqrt(max(0.0f, 1.0f - cosI * cosI)), cosU, sinU);
    if (cosIp <= 0.0f)
        return 0.0f;

    // At the emitters: the angle from their axis, less the spread of their normals and the
    // angle the bounds subtend; nothing past thetaE beyond that. In cosines, without acos.
    const float cosT = clamp(-dot(ucr_make_float3(node.axis[0], node.axis[1], node.axis[2]), dir), -1.0f, 1.0f);
    float cosP = 1.0f;
    if (cosT < node.cosThetaO)
    {
        const float sinT = sqrt(max(0.0f, 1.0f - cosT * cosT));
        // theta - thetaO, then less thetaU.
        const float c = cosT * node.cosThetaO + sinT * node.sinThetaO;
        const float s = sinT * node.cosThetaO - cosT * node.sinThetaO;
        cosP = c >= cosU ? 1.0f : c * cosU + s * sinU;
    }
    if (cosP <= node.cosThetaE)
        return 0.0f;
    return node.energy * cosIp * cosP / d2;
}

// How much an infinite light (distant or textured dome) may light the point.
ucr_device_fn float ucr_infinite_importance(UcrLightGpu light, ucr_float3 n, bool twoSided)
{
    if (!ucr_light_is(light, UCR_LIGHT_DISTANT))
        return light.power;  // a dome: its mean irradiance
    float cosI = dot(n, ucr_make_float3(light.normal[0], light.normal[1], light.normal[2]));
    if (twoSided)
        cosI = fabs(cosI);
    if (ucr_is_volume_normal(n))
        cosI = 1.0f;
    const float sinA = sqrt(max(0.0f, 1.0f - light.cosHalfAngle * light.cosHalfAngle));
    const float c = ucr_cos_sub_clamped(cosI, sqrt(max(0.0f, 1.0f - cosI * cosI)), light.cosHalfAngle, sinA);
    return light.power * max(c, 0.0f);
}

struct UcrLightPick
{
    uint32_t light;    // a light's index, or UCR_NO_EMITTER for a triangle
    uint32_t emitter;  // the emitter, for a triangle or a local light
    float pdf;         // 0: nothing to pick
};

// Picks a light with u in [0, 1).
ucr_device_fn UcrLightPick ucr_pick_light(UcrLightPicker picker, ucr_float3 p, ucr_float3 n, bool twoSided, float u)
{
    UcrLightPick pick;
    pick.light = UCR_NO_EMITTER;
    pick.emitter = UCR_NO_EMITTER;
    pick.pdf = 0.0f;
    const float tree = picker.emitterCount > 0u ? ucr_node_importance(picker.nodes[0], p, n, twoSided) : 0.0f;
    float infinite = 0.0f;
    for (uint32_t i = 0; i < picker.infiniteCount; ++i)
        infinite += ucr_infinite_importance(picker.lights[i], n, twoSided);
    const float total = tree + infinite;
    if (!(total > 0.0f))
        return pick;

    if (u * total >= tree)
    {
        // An infinite light, by importance.
        float x = u * total - tree;
        for (uint32_t i = 0; i < picker.infiniteCount; ++i)
        {
            const float w = ucr_infinite_importance(picker.lights[i], n, twoSided);
            if (x < w || i + 1u == picker.infiniteCount)
            {
                pick.light = i;
                pick.pdf = w / total;
                return pick;
            }
            x -= w;
        }
        return pick;
    }
    // Down the tree, reusing what is left of u at each step.
    u = u * total / tree;
    float pdf = tree / total;
    uint32_t node = 0;
    for (uint32_t depth = 0; depth < 32u; ++depth)
    {
        const uint32_t child = picker.nodes[node].child;
        if ((child & UCR_TREE_LEAF) != 0u)
        {
            const uint32_t e = child & ~UCR_TREE_LEAF;
            pick.emitter = e;
            pick.light = picker.emitters[e].light;
            pick.pdf = pdf;
            return pick;
        }
        const float il = ucr_node_importance(picker.nodes[child], p, n, twoSided);
        const float ir = ucr_node_importance(picker.nodes[child + 1u], p, n, twoSided);
        if (!(il + ir > 0.0f))
            return pick;
        const float pl = il / (il + ir);
        if (u < pl)
        {
            u = min(u / pl, 0.99999994f);
            pdf *= pl;
            node = child;
        }
        else
        {
            u = min((u - pl) / (1.0f - pl), 0.99999994f);
            pdf *= 1.0f - pl;
            node = child + 1u;
        }
    }
    return pick;
}

// The probability ucr_pick_light picks emitter e (a local light or a triangle) at the point.
ucr_device_fn float ucr_emitter_pick_pdf(UcrLightPicker picker, uint32_t e, ucr_float3 p, ucr_float3 n, bool twoSided)
{
    if (e >= picker.emitterCount)
        return 0.0f;
    const float tree = ucr_node_importance(picker.nodes[0], p, n, twoSided);
    if (!(tree > 0.0f))
        return 0.0f;
    float infinite = 0.0f;
    for (uint32_t i = 0; i < picker.infiniteCount; ++i)
        infinite += ucr_infinite_importance(picker.lights[i], n, twoSided);
    float pdf = tree / (tree + infinite);
    const uint32_t trail = picker.emitters[e].trail;
    uint32_t node = 0;
    for (uint32_t depth = 0; depth < 32u; ++depth)
    {
        const uint32_t child = picker.nodes[node].child;
        if ((child & UCR_TREE_LEAF) != 0u)
            return (child & ~UCR_TREE_LEAF) == e ? pdf : 0.0f;
        const float il = ucr_node_importance(picker.nodes[child], p, n, twoSided);
        const float ir = ucr_node_importance(picker.nodes[child + 1u], p, n, twoSided);
        if (!(il + ir > 0.0f))
            return 0.0f;
        const bool right = ((trail >> depth) & 1u) != 0u;
        pdf *= (right ? ir : il) / (il + ir);
        node = child + (right ? 1u : 0u);
    }
    return 0.0f;
}

// The probability ucr_pick_light picks infinite light i at the point.
ucr_device_fn float ucr_infinite_pick_pdf(UcrLightPicker picker, uint32_t i, ucr_float3 p, ucr_float3 n, bool twoSided)
{
    if (i >= picker.infiniteCount)
        return 0.0f;
    const float tree = picker.emitterCount > 0u ? ucr_node_importance(picker.nodes[0], p, n, twoSided) : 0.0f;
    float infinite = 0.0f;
    for (uint32_t k = 0; k < picker.infiniteCount; ++k)
        infinite += ucr_infinite_importance(picker.lights[k], n, twoSided);
    const float total = tree + infinite;
    return total > 0.0f ? ucr_infinite_importance(picker.lights[i], n, twoSided) / total : 0.0f;
}
