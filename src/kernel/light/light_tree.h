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
ucr_device_fn float ucr_node_importance(ucr_in(UcrLightTreeNodeGpu) node, ucr_float3 p, ucr_float3 n, bool twoSided)
{
    if (!(node.energy > 0.0f))
        return 0.0f;
    const float r2 = node.radius2;
    const ucr_float3 v = ucr_make_float3(node.centre[0], node.centre[1], node.centre[2]) - p;
    const float d2 = dot(v, v);
    // Inside the bounds every direction may matter.
    if (d2 <= r2)
        return node.energy / max(r2, 1e-12f);
    // Next event estimation does this twice for each level of the tree, on OptiX a good part of what a
    // sample of a simple scene takes: so no divisions, and no more square roots than it needs.
    const float inv = ucr_fast_rsqrt(d2);
    const ucr_float3 dir = v * inv;
    const float inv2 = inv * inv;
    const float sin2U = min(r2 * inv2, 1.0f);
    const float cosU = ucr_fast_sqrt(1.0f - sin2U);

    // At the receiver: the angle to the bounds less the angle they subtend.
    float cosI = dot(n, dir);
    if (twoSided)
        cosI = fabs(cosI);
    if (ucr_is_volume_normal(n))
        cosI = 1.0f;
    const float cosIp =
        cosI >= cosU ? 1.0f : cosI * cosU + ucr_fast_sqrt(max(0.0f, (1.0f - cosI * cosI) * sin2U));
    if (cosIp <= 0.0f)
        return 0.0f;

    // At the emitters: the angle from their axis, less the spread of their normals and the
    // angle the bounds subtend; nothing past thetaE beyond that. In cosines, without acos.
    const float cosT = clamp(-dot(ucr_make_float3(node.axis[0], node.axis[1], node.axis[2]), dir), -1.0f, 1.0f);
    float cosP = 1.0f;
    if (cosT < node.cosThetaO)
    {
        const float sinT = ucr_fast_sqrt(max(0.0f, 1.0f - cosT * cosT));
        // theta - thetaO, then less thetaU.
        const float c = cosT * node.cosThetaO + sinT * node.sinThetaO;
        const float s = sinT * node.cosThetaO - cosT * node.sinThetaO;
        cosP = c >= cosU ? 1.0f : c * cosU + s * ucr_fast_sqrt(sin2U);
    }
    if (cosP <= node.cosThetaE)
        return 0.0f;
    return node.energy * cosIp * cosP * inv2;
}

// Whether so many emitters are weighed one by one.
ucr_device_fn bool ucr_few_emitters(ucr_in(UcrLightPicker) picker)
{
    return ucr_feature_few_emitters && picker.emitterCount >= UCR_LIGHTS_WEIGHED_FROM &&
           picker.emitterCount <= UCR_LIGHTS_WEIGHED_IN_TURN;
}

// On a CPU with AVX2 the nodes are weighed four at a time: a function that asks for a leaf's weight has
// those of all of them worked out first (UCR_WEIGH_LEAVES), where the others work it out there.
#if defined(UCR_TARGET_CPU) && UCR_CPU_SIMD
#include "kernel/light/light_tree_sse.h"
#define UCR_WEIGH_LEAVES(picker, p, n, twoSided) \
    float leafWeights[UCR_FEW_NODES];            \
    ucr_leaf_importances_sse(picker.nodes, 2u * picker.emitterCount - 1u, p, n, twoSided, leafWeights);
#define UCR_LEAF_WEIGHT(picker, i, p, n, twoSided) leafWeights[i]
#else
#define UCR_WEIGH_LEAVES(picker, p, n, twoSided)
#define UCR_LEAF_WEIGHT(picker, i, p, n, twoSided) ucr_node_importance(picker.nodes[i], p, n, twoSided)
#endif

// How much the emitters may light the point: the root, or for few of them each leaf by itself. of is one of
// them, whose share goes to one.
ucr_device_fn float ucr_emitters_importance(ucr_in(UcrLightPicker) picker, ucr_float3 p, ucr_float3 n, bool twoSided,
                                            uint32_t of, ucr_private float& one)
{
    one = 0.0f;
    if (picker.emitterCount == 0u)
        return 0.0f;
    if (!ucr_few_emitters(picker))
        return ucr_node_importance(picker.nodes[0], p, n, twoSided);
    float sum = 0.0f;
    UCR_WEIGH_LEAVES(picker, p, n, twoSided)
    for (uint32_t i = 0; i < 2u * picker.emitterCount - 1u; ++i)
    {
        const uint32_t child = picker.nodes[i].child;
        if ((child & UCR_TREE_LEAF) == 0u)
            continue;
        const float w = UCR_LEAF_WEIGHT(picker, i, p, n, twoSided);
        sum += w;
        if (child == (UCR_TREE_LEAF | of))
            one = w;
    }
    return sum;
}

// How much an infinite light (distant or textured dome) may light the point.
ucr_device_fn float ucr_infinite_importance(ucr_in(UcrLightGpu) light, ucr_float3 n, bool twoSided)
{
    if (!ucr_light_is(light, UCR_LIGHT_DISTANT))
        return light.power;  // a dome: its mean irradiance
    float cosI = dot(n, ucr_make_float3(light.normal[0], light.normal[1], light.normal[2]));
    if (twoSided)
        cosI = fabs(cosI);
    if (ucr_is_volume_normal(n))
        cosI = 1.0f;
    const float v = light.oneMinusCosHalfAngle;
    const float sinA = sqrt(max(0.0f, v * (2.0f - v)));
    const float c = ucr_cos_sub_clamped(cosI, sqrt(max(0.0f, 1.0f - cosI * cosI)), 1.0f - v, sinA);
    return light.power * max(c, 0.0f);
}

struct UcrLightPick
{
    uint32_t light;    // a light's index, or UCR_NO_EMITTER for a triangle
    uint32_t emitter;  // the emitter, for a triangle or a local light
    float pdf;         // 0: nothing to pick
};

// Picks a light with u in [0, 1).
ucr_device_fn UcrLightPick ucr_pick_light(ucr_in(UcrLightPicker) picker, ucr_float3 p, ucr_float3 n, bool twoSided,
                                          float u)
{
    UcrLightPick pick;
    pick.light = UCR_NO_EMITTER;
    pick.emitter = UCR_NO_EMITTER;
    pick.pdf = 0.0f;
    float one;
    const float tree = ucr_emitters_importance(picker, p, n, twoSided, UCR_NO_EMITTER, one);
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
    if (ucr_few_emitters(picker))
    {
        // By rounding x may be left over: the last one that lights the point has it then.
        float x = u * total;
        UCR_WEIGH_LEAVES(picker, p, n, twoSided)
        for (uint32_t i = 0; i < 2u * picker.emitterCount - 1u && x >= 0.0f; ++i)
        {
            const uint32_t child = picker.nodes[i].child;
            const float w = (child & UCR_TREE_LEAF) != 0u ? UCR_LEAF_WEIGHT(picker, i, p, n, twoSided) : 0.0f;
            if (!(w > 0.0f))
                continue;
            pick.emitter = child & ~UCR_TREE_LEAF;
            pick.light = picker.emitters[pick.emitter].light;
            pick.pdf = w / total;
            x -= w;
        }
        return pick;
    }
    // Down the tree, reusing what is left of u at each step.
    u = u * total / tree;
    float pdf = tree / total;
    uint32_t child = picker.nodes[0].child;
    for (uint32_t depth = 0; depth < 32u; ++depth)
    {
        if ((child & UCR_TREE_LEAF) != 0u)
        {
            const uint32_t e = child & ~UCR_TREE_LEAF;
            pick.emitter = e;
            pick.light = picker.emitters[e].light;
            pick.pdf = pdf;
            return pick;
        }
        const UcrLightTreeNodeGpu left = picker.nodes[child], right = picker.nodes[child + 1u];
#if defined(UCR_TARGET_CPU) && UCR_CPU_SIMD
        float il, ir;
        ucr_two_importances_sse(picker.nodes + child, p, n, twoSided, il, ir);
#else
        const float il = ucr_node_importance(left, p, n, twoSided);
        const float ir = ucr_node_importance(right, p, n, twoSided);
#endif
        if (!(il + ir > 0.0f))
            return pick;
        const float pl = il / (il + ir);
        if (u < pl)
        {
            u = min(u / pl, 0.99999994f);
            pdf *= pl;
            child = left.child;
        }
        else
        {
            u = min((u - pl) / (1.0f - pl), 0.99999994f);
            pdf *= 1.0f - pl;
            child = right.child;
        }
    }
    return pick;
}

// Two picks in one pass where the emitters are few: those of ucr_pick_light for u / 2 and (1 + u) / 2.
ucr_device_fn void ucr_pick_two_of_few(ucr_in(UcrLightPicker) picker, ucr_float3 p, ucr_float3 n, float u,
                                       ucr_private UcrLightPick& first, ucr_private UcrLightPick& second)
{
    first.light = first.emitter = second.light = second.emitter = UCR_NO_EMITTER;
    first.pdf = second.pdf = 0.0f;
    UCR_WEIGH_LEAVES(picker, p, n, false)
#if defined(UCR_TARGET_CPU) && UCR_CPU_SIMD
    float total = 0.0f;
    for (uint32_t i = 0; i < 2u * picker.emitterCount - 1u; ++i)
        total += leafWeights[i];  // 0 for what is no leaf
#else
    float one;
    float total = ucr_emitters_importance(picker, p, n, false, UCR_NO_EMITTER, one);
#endif
    for (uint32_t i = 0; i < picker.infiniteCount; ++i)
        total += ucr_infinite_importance(picker.lights[i], n, false);
    if (!(total > 0.0f))
        return;
    float x = min(0.5f * u, 0.99999994f) * total, y = min(0.5f + 0.5f * u, 0.99999994f) * total;
    const uint32_t nodes = 2u * picker.emitterCount - 1u;
    for (uint32_t i = 0; i < nodes + picker.infiniteCount && y >= 0.0f; ++i)
    {
        UcrLightPick pick;
        pick.emitter = UCR_NO_EMITTER;
        float w = 0.0f;
        if (i < nodes)
        {
            const uint32_t child = picker.nodes[i].child;
            if ((child & UCR_TREE_LEAF) == 0u)
                continue;
            w = UCR_LEAF_WEIGHT(picker, i, p, n, false);
            pick.emitter = child & ~UCR_TREE_LEAF;
        }
        else
            w = ucr_infinite_importance(picker.lights[i - nodes], n, false);
        if (!(w > 0.0f))
            continue;
        pick.light = i < nodes ? picker.emitters[pick.emitter].light : i - nodes;
        pick.pdf = w / total;
        if (x >= 0.0f)
            first = pick;
        second = pick;
        x -= w;
        y -= w;
    }
}

// The probability ucr_pick_light picks emitter e (a local light or a triangle) at the point.
ucr_device_fn float ucr_emitter_pick_pdf(ucr_in(UcrLightPicker) picker, uint32_t e, ucr_float3 p, ucr_float3 n,
                                         bool twoSided)
{
    if (e >= picker.emitterCount)
        return 0.0f;
    float one;
    const float tree = ucr_emitters_importance(picker, p, n, twoSided, e, one);
    if (!(tree > 0.0f))
        return 0.0f;
    float infinite = 0.0f;
    for (uint32_t i = 0; i < picker.infiniteCount; ++i)
        infinite += ucr_infinite_importance(picker.lights[i], n, twoSided);
    if (ucr_few_emitters(picker))
        return one / (tree + infinite);
    float pdf = tree / (tree + infinite);
    const uint32_t trail = picker.emitters[e].trail;
    uint32_t child = picker.nodes[0].child;
    for (uint32_t depth = 0; depth < 32u; ++depth)
    {
        if ((child & UCR_TREE_LEAF) != 0u)
            return (child & ~UCR_TREE_LEAF) == e ? pdf : 0.0f;
        const UcrLightTreeNodeGpu left = picker.nodes[child], right = picker.nodes[child + 1u];
#if defined(UCR_TARGET_CPU) && UCR_CPU_SIMD
        float il, ir;
        ucr_two_importances_sse(picker.nodes + child, p, n, twoSided, il, ir);
#else
        const float il = ucr_node_importance(left, p, n, twoSided);
        const float ir = ucr_node_importance(right, p, n, twoSided);
#endif
        if (!(il + ir > 0.0f))
            return 0.0f;
        const bool goesRight = ((trail >> depth) & 1u) != 0u;
        pdf *= (goesRight ? ir : il) / (il + ir);
        child = goesRight ? right.child : left.child;
    }
    return 0.0f;
}

// The probability ucr_pick_light picks infinite light i at the point.
ucr_device_fn float ucr_infinite_pick_pdf(ucr_in(UcrLightPicker) picker, uint32_t i, ucr_float3 p, ucr_float3 n,
                                          bool twoSided)
{
    if (i >= picker.infiniteCount)
        return 0.0f;
    float one;
    const float tree = ucr_emitters_importance(picker, p, n, twoSided, UCR_NO_EMITTER, one);
    float infinite = 0.0f;
    for (uint32_t k = 0; k < picker.infiniteCount; ++k)
        infinite += ucr_infinite_importance(picker.lights[k], n, twoSided);
    const float total = tree + infinite;
    return total > 0.0f ? ucr_infinite_importance(picker.lights[i], n, twoSided) / total : 0.0f;
}
