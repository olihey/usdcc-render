// Path guiding (docs/ARCHITECTURE.md §7.2): where a path bounces off a rough surface, part of
// its directions are drawn from what earlier paths found arriving there instead of from the
// BSDF alone.
//
// What arrives is learnt per cell of a world-space hash grid. A cell's size grows with its
// distance from the camera (a fixed fraction of it, rounded down to a power of two), so the
// grid is fine where the image sees detail. Each cell models incident indirect luminance as a
// mixture of von Mises-Fisher lobes (a direction, a sharpness kappa and a weight each; Vorba
// et al. 2014, Ruppert et al. 2020), mixed with the uniform distribution so no direction is
// left out. At shading time the mixture is multiplied analytically by a vMF fit to the clamped
// cosine hemisphere around the local shading normal, so curved surfaces never waste guided rays
// behind the hemisphere, and cells whose incoming radiance is nearly uniform stay off. Paths
// add what they brought back over the pdf of the direction they took to the statistics of the
// lobes that direction belongs to (its responsibilities under the current mixture); between
// dispatches a pass refits every cell from them, one step of weighted expectation-maximisation,
// and the statistics decay so later, better fitted samples count more.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"

// The render setting ucr:pathGuiding turns this kernel variant on (material_types.h).
#if defined(__METAL_VERSION__)
constant bool ucr_feature_guiding_fc [[function_constant(8)]];
constant bool ucr_feature_guiding =
    is_function_constant_defined(ucr_feature_guiding_fc) ? ucr_feature_guiding_fc : true;
#else
// Every function that asks has the scene; a frame without guiding has no grid.
#ifndef ucr_feature_guiding
#define ucr_feature_guiding (scene.guide.keys != nullptr)
#endif
#endif

#define UCR_GUIDE_PROBES 8u
#define UCR_GUIDE_NO_CELL 0xffffffffu
// Cells are this fraction of their distance from the camera, rounded down to a power of two.
#define UCR_GUIDE_CELL_SCALE 0.12f
// A cell guides once this many path vertices have added to it, and light came back to this
// many of them: most vertices of a dimly lit scene bring nothing back, and a fit to a few
// samples would send every path one way.
#define UCR_GUIDE_MIN_SAMPLES 256.0f
#define UCR_GUIDE_MIN_LIT 16.0f
// The share of the uniform distribution in every cell's.
#define UCR_GUIDE_UNIFORM 0.1f
// Lobes stay at least this share of the mixture, so none dies out before it is fitted.
#define UCR_GUIDE_MIN_WEIGHT 0.01f
// The sharpest lobe (kappa 400 holds half its mass within 3.4 degrees).
#define UCR_GUIDE_MAX_KAPPA 400.0f
// What the statistics keep at each refit.
#define UCR_GUIDE_DECAY 0.75f
// A splat adds to the lobes that take at least this share of it.
#define UCR_GUIDE_MIN_RESPONSIBILITY 0.05f
// Vertices of one path that train the grid (the first ones, which matter most).
#define UCR_GUIDE_VERTICES 4u

struct UcrGuideView
{
    ucr_global uint32_t* keys;      // per cell: a checksum of its coordinates, 0 when free
    ucr_global float* train;        // per cell, per lobe: sum of w and sum of w * direction
    ucr_global float* counts;       // per cell: vertices that added to it, and those that brought light
    ucr_global const float* model;  // per cell, per lobe: see UcrGuideLobe's layout below
};

// One lobe of a cell's model, 8 floats: direction (3), kappa, its share of the whole
// distribution (with the uniform's taken out), pre-multiplied weight * normalisation,
// its normalisation kappa / (2 pi (1 - exp(-2 kappa))), and in the last lobe the cell's
// adaptive guiding probability (0 when unready or nearly uniform).
#define UCR_GUIDE_KAPPA 3u
#define UCR_GUIDE_WEIGHT 4u
#define UCR_GUIDE_WEIGHT_NORM 5u
#define UCR_GUIDE_NORM 6u
// Unused slot 7 of lobes 0..2 stores per-cell incident irradiance state for adjoint-driven RR.
#define UCR_GUIDE_PREV_SAMPLES (0u * 8u + 7u)
#define UCR_GUIDE_DECAY_COUNT (1u * 8u + 7u)
#define UCR_GUIDE_IRRADIANCE (2u * 8u + 7u)
#define UCR_GUIDE_READY (UCR_GUIDE_MODEL - 1u)

ucr_device_fn uint32_t ucr_guide_mix(uint32_t h)
{
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

// The cell around p, as seen from the camera at c: its slot in the table and its checksum.
ucr_device_fn void ucr_guide_cell(ucr_float3 p, ucr_float3 c, ucr_private uint32_t& slot, ucr_private uint32_t& check)
{
    const float d = max(length(p - c), 1e-4f);
    const float level = floor(log2(d * UCR_GUIDE_CELL_SCALE));
    const float size = exp2(level);
    const int ix = int(floor(p.x / size));
    const int iy = int(floor(p.y / size));
    const int iz = int(floor(p.z / size));
    uint32_t h = ucr_guide_mix(uint32_t(ix) * 0x8da6b343u);
    h = ucr_guide_mix(h ^ (uint32_t(iy) * 0xd8163841u));
    h = ucr_guide_mix(h ^ (uint32_t(iz) * 0xcb1ab31fu));
    h = ucr_guide_mix(h ^ uint32_t(int(level) + 128));
    slot = h & (UCR_GUIDE_CELLS - 1u);
    check = ucr_guide_mix(h ^ 0x9e3779b9u) | 1u;
}

// The cell's index for reading, or UCR_GUIDE_NO_CELL when it has none yet.
ucr_device_fn uint32_t ucr_guide_find(UcrGuideView g, ucr_float3 p, ucr_float3 camera)
{
    uint32_t slot, check;
    ucr_guide_cell(p, camera, slot, check);
    for (uint32_t i = 0; i < UCR_GUIDE_PROBES; ++i)
    {
        const uint32_t s = (slot + i) & (UCR_GUIDE_CELLS - 1u);
        const uint32_t k = g.keys[s];
        if (k == check)
            return s;
        if (k == 0u)
            return UCR_GUIDE_NO_CELL;
    }
    return UCR_GUIDE_NO_CELL;
}

// The cell's index for training, claimed if it is new; UCR_GUIDE_NO_CELL when its probes are full.
ucr_device_fn uint32_t ucr_guide_claim(UcrGuideView g, ucr_float3 p, ucr_float3 camera)
{
    uint32_t slot, check;
    ucr_guide_cell(p, camera, slot, check);
    for (uint32_t i = 0; i < UCR_GUIDE_PROBES; ++i)
    {
        const uint32_t s = (slot + i) & (UCR_GUIDE_CELLS - 1u);
        for (;;)
        {
            const uint32_t k = ucr_atomic_load(g.keys + s);
            if (k == check)
                return s;
            if (k != 0u)
                break;
            if (ucr_atomic_cas(g.keys + s, 0u, check) == 0u)
                return s;
        }
    }
    return UCR_GUIDE_NO_CELL;
}

// Whether the cell has a distribution to sample, and its adaptive selection probability.
ucr_device_fn float ucr_guide_prob(UcrGuideView g, uint32_t cell)
{
    return cell != UCR_GUIDE_NO_CELL ? g.model[cell * UCR_GUIDE_MODEL + UCR_GUIDE_READY] : 0.0f;
}

// Estimated mean incident radiance at the cell for adjoint-driven Russian roulette (< 0 if unready).
ucr_device_fn float ucr_guide_irradiance(UcrGuideView g, uint32_t cell)
{
    return cell != UCR_GUIDE_NO_CELL ? g.model[cell * UCR_GUIDE_MODEL + UCR_GUIDE_IRRADIANCE] : -1.0f;
}

ucr_device_fn float ucr_guide_vmf_norm(float kappa)
{
    if (kappa < 1e-3f)
        return 0.25f * UCR_INV_PI;
    return kappa / (2.0f * UCR_PI * (1.0f - exp(-2.0f * kappa)));
}

// Clamped-cosine hemisphere fitted as a single vMF lobe (Herholz/Ruppert/OpenPGL).
#define UCR_GUIDE_COS_KAPPA 2.18853f
#define UCR_GUIDE_COS_NORM 0.35275417f

ucr_device_fn ucr_float3 ucr_guide_sample_vmf(ucr_float3 axis, float kappa, float xi, float phi)
{
    const float w = kappa < 1e-3f
                        ? 1.0f - 2.0f * xi
                        : clamp(1.0f + log(xi + (1.0f - xi) * exp(-2.0f * kappa)) / kappa, -1.0f, 1.0f);
    const float r = sqrt(max(0.0f, 1.0f - w * w));
    // An orthonormal frame around the axis (Duff et al. 2017).
    const float sign = axis.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + axis.z);
    const float b = axis.x * axis.y * a;
    const ucr_float3 t = ucr_make_float3(1.0f + sign * axis.x * axis.x * a, sign * b, -sign * axis.x);
    const ucr_float3 s = ucr_make_float3(b, sign + axis.y * axis.y * a, -axis.y);
    return normalize(axis * w + (t * cos(phi) + s * sin(phi)) * r);
}

// The solid-angle pdf of direction d in a ready cell (incident radiance mixture).
ucr_device_fn float ucr_guide_pdf(UcrGuideView g, uint32_t cell, ucr_float3 d)
{
    ucr_global const float* m = g.model + cell * UCR_GUIDE_MODEL;
    float pdf = UCR_GUIDE_UNIFORM / (4.0f * UCR_PI);
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k, m += 8)
    {
        const float c = m[0] * d.x + m[1] * d.y + m[2] * d.z;
        pdf += m[UCR_GUIDE_WEIGHT_NORM] * exp(m[UCR_GUIDE_KAPPA] * (c - 1.0f));
    }
    return pdf;
}

// Product integral of one weighted vMF lobe with vMF(d; n, UCR_GUIDE_COS_KAPPA) given dot(mu, n).
// By the triangle inequality kp - kappa - UCR_GUIDE_COS_KAPPA <= 0, so exp() never overflows.
ucr_device_fn float ucr_guide_lobe_prod_weight(float weightNorm, float kappa, float c, ucr_private float& kp)
{
    const float cosK2 = UCR_GUIDE_COS_KAPPA * UCR_GUIDE_COS_KAPPA;
    kp = sqrt(max(0.0f, kappa * kappa + cosK2 + (2.0f * UCR_GUIDE_COS_KAPPA) * kappa * c));
    const float invNp = kp < 1e-3f ? 4.0f * UCR_PI
                                   : (2.0f * UCR_PI / kp) * (kp > 6.5f ? 1.0f : 1.0f - exp(-2.0f * kp));
    return weightNorm * (UCR_GUIDE_COS_NORM * invNp) * exp(kp - kappa - UCR_GUIDE_COS_KAPPA);
}

// Normalisation integral Z of g(d) * vMF(d; n, UCR_GUIDE_COS_KAPPA) over the sphere.
ucr_device_fn float ucr_guide_product_z(UcrGuideView g, uint32_t cell, ucr_float3 n)
{
    ucr_global const float* m = g.model + cell * UCR_GUIDE_MODEL;
    float z = UCR_GUIDE_UNIFORM * (0.25f * UCR_INV_PI);
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k, m += 8)
    {
        const float c = m[0] * n.x + m[1] * n.y + m[2] * n.z;
        float kp;
        z += ucr_guide_lobe_prod_weight(m[UCR_GUIDE_WEIGHT_NORM], m[UCR_GUIDE_KAPPA], c, kp);
    }
    return z;
}

// Exact solid-angle pdf of the cosine-product guiding distribution.
ucr_device_fn float ucr_guide_product_pdf(UcrGuideView g, uint32_t cell, ucr_float3 n, float invZ, ucr_float3 d)
{
    const float cosPdf = UCR_GUIDE_COS_NORM * exp(UCR_GUIDE_COS_KAPPA * (dot(n, d) - 1.0f));
    return ucr_guide_pdf(g, cell, d) * cosPdf * invZ;
}

// Samples directly from the exact analytical product g(d) * vMF(d; n, UCR_GUIDE_COS_KAPPA) / Z.
ucr_device_fn ucr_float3 ucr_guide_product_sample(UcrGuideView g, uint32_t cell, ucr_float3 n, float z,
                                                  float u0, float u1, ucr_private float& pdf)
{
    ucr_global const float* m = g.model + cell * UCR_GUIDE_MODEL;
    const float phi = u1 * (2.0f * UCR_PI);
    const float target = u0 * z;
    float accum = UCR_GUIDE_UNIFORM * (0.25f * UCR_INV_PI);
    ucr_float3 d;
    if (target < accum)
    {
        const float xi = clamp(target / max(accum, 1e-12f), 0.0f, 0.99999994f);
        d = ucr_guide_sample_vmf(n, UCR_GUIDE_COS_KAPPA, xi, phi);
    }
    else
    {
        ucr_float3 chosenAxis = n;
        float chosenKappa = UCR_GUIDE_COS_KAPPA;
        float xi = 0.5f;
        for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k, m += 8)
        {
            const float kappa = m[UCR_GUIDE_KAPPA];
            const float c = m[0] * n.x + m[1] * n.y + m[2] * n.z;
            float kp;
            const float w = ucr_guide_lobe_prod_weight(m[UCR_GUIDE_WEIGHT_NORM], kappa, c, kp);
            const float next = accum + w;
            if (target < next || k + 1u == UCR_GUIDE_LOBES)
            {
                const ucr_float3 r = ucr_make_float3(m[0] * kappa + n.x * UCR_GUIDE_COS_KAPPA,
                                                     m[1] * kappa + n.y * UCR_GUIDE_COS_KAPPA,
                                                     m[2] * kappa + n.z * UCR_GUIDE_COS_KAPPA);
                chosenAxis = kp > 1e-6f ? r / kp : n;
                chosenKappa = kp;
                xi = clamp((target - accum) / max(w, 1e-12f), 0.0f, 0.99999994f);
                break;
            }
            accum = next;
        }
        d = ucr_guide_sample_vmf(chosenAxis, chosenKappa, xi, phi);
    }
    pdf = ucr_guide_product_pdf(g, cell, n, 1.0f / z, d);
    return d;
}

// Adds what came back along direction d to the statistics of the lobes it belongs to.
ucr_device_fn void ucr_guide_add(UcrGuideView g, uint32_t cell, ucr_float3 d, float value)
{
    if (cell == UCR_GUIDE_NO_CELL || !(value > 0.0f) || !isfinite(value))
        return;
    ucr_global const float* m = g.model + cell * UCR_GUIDE_MODEL;
    float share[UCR_GUIDE_LOBES];
    float total = 0.0f;
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k)
    {
        ucr_global const float* l = m + k * 8u;
        const float c = l[0] * d.x + l[1] * d.y + l[2] * d.z;
        share[k] = l[UCR_GUIDE_WEIGHT_NORM] * exp(l[UCR_GUIDE_KAPPA] * (c - 1.0f));
        total += share[k];
    }
    if (!(total > 0.0f))
        return;
    ucr_global float* t = g.train + cell * UCR_GUIDE_STATS;
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k)
    {
        const float r = share[k] / total;
        if (r < UCR_GUIDE_MIN_RESPONSIBILITY)
            continue;
        const float w = value * r;
        ucr_atomic_add(t + k * 4u + 0u, w);
        ucr_atomic_add(t + k * 4u + 1u, w * d.x);
        ucr_atomic_add(t + k * 4u + 2u, w * d.y);
        ucr_atomic_add(t + k * 4u + 3u, w * d.z);
    }
    ucr_atomic_add(g.counts + cell * 2u + 1u, 1.0f);
}

ucr_device_fn void ucr_guide_count(UcrGuideView g, uint32_t cell)
{
    if (cell != UCR_GUIDE_NO_CELL)
        ucr_atomic_add(g.counts + cell * 2u, 1.0f);
}

// A cell's starting model: eight broad lobes towards the corners of a cube, equally weighted,
// so the first responsibilities split the sphere into octants.
ucr_device_fn void ucr_guide_reset(ucr_global float* model, uint32_t cell)
{
    ucr_global float* m = model + cell * UCR_GUIDE_MODEL;
    const float c = 0.57735027f, kappa = 3.0f;
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k)
    {
        ucr_global float* l = m + k * 8u;
        l[0] = (k & 1u) ? c : -c;
        l[1] = (k & 2u) ? c : -c;
        l[2] = (k & 4u) ? c : -c;
        const float weight = (1.0f - UCR_GUIDE_UNIFORM) / float(UCR_GUIDE_LOBES);
        const float norm = ucr_guide_vmf_norm(kappa);
        l[UCR_GUIDE_KAPPA] = kappa;
        l[UCR_GUIDE_WEIGHT] = weight;
        l[UCR_GUIDE_WEIGHT_NORM] = weight * norm;
        l[UCR_GUIDE_NORM] = norm;
        l[7] = 0.0f;
    }
    m[UCR_GUIDE_IRRADIANCE] = -1.0f;
}

// One cell refitted from its statistics (the pass between dispatches): each lobe's weight is
// its share of what came back, its direction the mean of the directions it took weighted by
// it, its kappa from their mean length r (Banerjee et al. 2005: r (3 - r^2) / (1 - r^2)).
// The statistics then decay.
ucr_device_fn void ucr_guide_build(ucr_global const uint32_t* keys, ucr_global float* train,
                                   ucr_global const float* counts, ucr_global float* model, uint32_t cell)
{
    if (keys[cell] == 0u)
        return;
    ucr_global float* t = train + cell * UCR_GUIDE_STATS;
    ucr_global float* m = model + cell * UCR_GUIDE_MODEL;
    float total = 0.0f;
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k)
        total += max(t[k * 4u], 0.0f);
    const float seen = counts[cell * 2u];
    const float deltaN = max(seen - m[UCR_GUIDE_PREV_SAMPLES], 0.0f);
    const float decayedN = m[UCR_GUIDE_DECAY_COUNT] + deltaN;
    m[UCR_GUIDE_PREV_SAMPLES] = seen;
    m[UCR_GUIDE_DECAY_COUNT] = decayedN * UCR_GUIDE_DECAY;
    if (seen >= UCR_GUIDE_MIN_SAMPLES && decayedN > 0.0f && isfinite(total))
        m[UCR_GUIDE_IRRADIANCE] = max(0.0f, (total / decayedN) * (0.5f * UCR_INV_PI));
    if (!(total > 0.0f) || !isfinite(total))
        return;
    float weights[UCR_GUIDE_LOBES];
    float weightSum = 0.0f;
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k)
    {
        ucr_global float* l = m + k * 8u;
        const float w = max(t[k * 4u], 0.0f);
        const ucr_float3 r = ucr_make_float3(t[k * 4u + 1u], t[k * 4u + 2u], t[k * 4u + 3u]);
        const float len = length(r);
        if (w > 1e-4f * total && len > 0.0f)
        {
            const float mean = min(len / w, 0.9999f);
            const float kappa = clamp(mean * (3.0f - mean * mean) / (1.0f - mean * mean), 0.05f, UCR_GUIDE_MAX_KAPPA);
            l[0] = r.x / len;
            l[1] = r.y / len;
            l[2] = r.z / len;
            l[UCR_GUIDE_KAPPA] = kappa;
            l[UCR_GUIDE_NORM] = ucr_guide_vmf_norm(kappa);
        }
        weights[k] = max(w / total, UCR_GUIDE_MIN_WEIGHT);
        weightSum += weights[k];
        for (uint32_t i = 0; i < 4u; ++i)
            t[k * 4u + i] *= UCR_GUIDE_DECAY;
    }
    float peak = 0.0f;
    for (uint32_t k = 0; k < UCR_GUIDE_LOBES; ++k)
    {
        ucr_global float* l = m + k * 8u;
        const float weight = (1.0f - UCR_GUIDE_UNIFORM) * weights[k] / weightSum;
        const float wn = weight * l[UCR_GUIDE_NORM];
        l[UCR_GUIDE_WEIGHT] = weight;
        l[UCR_GUIDE_WEIGHT_NORM] = wn;
        peak = max(peak, wn * (4.0f * UCR_PI));
    }
    const bool ready = counts[cell * 2u] >= UCR_GUIDE_MIN_SAMPLES && counts[cell * 2u + 1u] >= UCR_GUIDE_MIN_LIT;
    // Adaptive guiding probability: 0 when incoming radiance is nearly uniform (open sky/HDRI),
    // ramping up to 0.5 when concentrated (slits, windows, bright indirect patches).
    float prob = ready ? clamp((peak - 3.0f) / 10.0f, 0.0f, 0.5f) : 0.0f;
    if (prob < 0.12f)
        prob = 0.0f;
    m[UCR_GUIDE_READY] = prob;
}
