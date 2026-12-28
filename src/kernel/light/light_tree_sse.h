// ucr_node_importance (kernel/light/light_tree.h) of four nodes at once, for CPUs with AVX2
// (UCR_CPU_SIMD). Next event estimation weighs two nodes for each level of the tree, or every leaf where
// they are few: up to a fifth of a sample of a scene with lamps. Every way through that function is
// worked out and the one a node takes is picked, by the same operations in the same order, so the
// numbers are the same to the bit.
//
// Included by light_tree.h, whose function it stands in for.
#pragma once

#include <stddef.h>

// Room for the nodes of UCR_LIGHTS_WEIGHED_IN_TURN emitters, in fours.
#define UCR_FEW_NODES ((2u * UCR_LIGHTS_WEIGHED_IN_TURN + 2u) / 4u * 4u)

ucr_device_inline_fn __m128 ucr_four_importances_sse(const UcrLightTreeNodeGpu& a, const UcrLightTreeNodeGpu& b,
                                                     const UcrLightTreeNodeGpu& c, const UcrLightTreeNodeGpu& d,
                                                     ucr_float3 p, ucr_float3 n, bool twoSided)
{
    // The nodes' members, each of the four in a register.
    static_assert(offsetof(UcrLightTreeNodeGpu, radius2) == offsetof(UcrLightTreeNodeGpu, centre) + 12 &&
                      offsetof(UcrLightTreeNodeGpu, energy) == offsetof(UcrLightTreeNodeGpu, axis) + 12 &&
                      offsetof(UcrLightTreeNodeGpu, sinThetaO) == offsetof(UcrLightTreeNodeGpu, cosThetaO) + 4 &&
                      offsetof(UcrLightTreeNodeGpu, cosThetaE) == offsetof(UcrLightTreeNodeGpu, cosThetaO) + 8 &&
                      sizeof(UcrLightTreeNodeGpu) >= offsetof(UcrLightTreeNodeGpu, cosThetaO) + 16,
                  "members that are read together follow each other");
    __m128 centreX = _mm_loadu_ps(a.centre), centreY = _mm_loadu_ps(b.centre), centreZ = _mm_loadu_ps(c.centre),
           r2 = _mm_loadu_ps(d.centre);
    _MM_TRANSPOSE4_PS(centreX, centreY, centreZ, r2);
    __m128 axisX = _mm_loadu_ps(a.axis), axisY = _mm_loadu_ps(b.axis), axisZ = _mm_loadu_ps(c.axis),
           energy = _mm_loadu_ps(d.axis);
    _MM_TRANSPOSE4_PS(axisX, axisY, axisZ, energy);
    __m128 cosO = _mm_loadu_ps(&a.cosThetaO), sinO = _mm_loadu_ps(&b.cosThetaO), cosE = _mm_loadu_ps(&c.cosThetaO),
           child = _mm_loadu_ps(&d.cosThetaO);
    _MM_TRANSPOSE4_PS(cosO, sinO, cosE, child);

    const auto add = [](__m128 x, __m128 y) { return _mm_add_ps(x, y); };
    const auto sub = [](__m128 x, __m128 y) { return _mm_sub_ps(x, y); };
    const auto mul = [](__m128 x, __m128 y) { return _mm_mul_ps(x, y); };
    const auto dot3 = [&](__m128 ax, __m128 ay, __m128 az, __m128 bx, __m128 by, __m128 bz) {
        return add(add(mul(ax, bx), mul(ay, by)), mul(az, bz));
    };
    const __m128 zero = _mm_setzero_ps(), one = _mm_set1_ps(1.0f), sign = _mm_set1_ps(-0.0f);

    const __m128 vx = sub(centreX, _mm_set1_ps(p.x)), vy = sub(centreY, _mm_set1_ps(p.y)),
                 vz = sub(centreZ, _mm_set1_ps(p.z));
    const __m128 d2 = dot3(vx, vy, vz, vx, vy, vz);
    const __m128 inv = _mm_div_ps(one, _mm_sqrt_ps(d2));
    const __m128 dx = mul(vx, inv), dy = mul(vy, inv), dz = mul(vz, inv);
    const __m128 inv2 = mul(inv, inv);
    const __m128 sin2U = _mm_min_ps(mul(r2, inv2), one);
    const __m128 cosU = _mm_sqrt_ps(sub(one, sin2U));

    // At the receiver.
    __m128 cosI = dot3(_mm_set1_ps(n.x), _mm_set1_ps(n.y), _mm_set1_ps(n.z), dx, dy, dz);
    if (twoSided)
        cosI = _mm_andnot_ps(sign, cosI);
    if (ucr_is_volume_normal(n))
        cosI = one;
    const __m128 besides = _mm_sqrt_ps(_mm_max_ps(zero, mul(sub(one, mul(cosI, cosI)), sin2U)));
    const __m128 cosIp = _mm_blendv_ps(add(mul(cosI, cosU), besides), one, _mm_cmpge_ps(cosI, cosU));

    // At the emitters.
    const __m128 cosT =
        _mm_min_ps(_mm_max_ps(_mm_xor_ps(dot3(axisX, axisY, axisZ, dx, dy, dz), sign), _mm_set1_ps(-1.0f)), one);
    const __m128 sinT = _mm_sqrt_ps(_mm_max_ps(zero, sub(one, mul(cosT, cosT))));
    const __m128 cosTO = add(mul(cosT, cosO), mul(sinT, sinO)), sinTO = sub(mul(sinT, cosO), mul(cosT, sinO));
    const __m128 past = _mm_blendv_ps(add(mul(cosTO, cosU), mul(sinTO, _mm_sqrt_ps(sin2U))), one,
                                      _mm_cmpge_ps(cosTO, cosU));
    const __m128 cosP = _mm_blendv_ps(one, past, _mm_cmplt_ps(cosT, cosO));

    const __m128 dark = _mm_or_ps(_mm_cmple_ps(cosIp, zero), _mm_cmple_ps(cosP, cosE));
    const __m128 outside = _mm_andnot_ps(dark, mul(mul(mul(energy, cosIp), cosP), inv2));
    const __m128 inside = _mm_div_ps(energy, _mm_max_ps(r2, _mm_set1_ps(1e-12f)));
    return _mm_and_ps(_mm_blendv_ps(outside, inside, _mm_cmple_ps(d2, r2)), _mm_cmpgt_ps(energy, zero));
}

// Of a node's two children, which follow each other.
ucr_device_inline_fn void ucr_two_importances_sse(const UcrLightTreeNodeGpu* children, ucr_float3 p, ucr_float3 n,
                                                  bool twoSided, float& left, float& right)
{
    float w[4];
    _mm_storeu_ps(w, ucr_four_importances_sse(children[0], children[1], children[0], children[1], p, n, twoSided));
    left = w[0];
    right = w[1];
}

// Of the leaves among few nodes (up to UCR_FEW_NODES), 0 for the others.
ucr_device_inline_fn void ucr_leaf_importances_sse(const UcrLightTreeNodeGpu* nodes, uint32_t count, ucr_float3 p,
                                                   ucr_float3 n, bool twoSided, float* weights)
{
    const uint32_t last = count - 1u;
    for (uint32_t i = 0; i < count; i += 4u)
        _mm_storeu_ps(weights + i, ucr_four_importances_sse(nodes[i], nodes[min(i + 1u, last)], nodes[min(i + 2u, last)],
                                                            nodes[min(i + 3u, last)], p, n, twoSided));
    for (uint32_t i = 0; i < count; ++i)
        if ((nodes[i].child & UCR_TREE_LEAF) == 0u)
            weights[i] = 0.0f;
}
