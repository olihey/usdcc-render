// Chiang et al. (2016) physically based hair BSDF ("A Practical and Controllable Hair and Fur
// Model for Production Path Tracing"), matching MaterialX's ND_chiang_hair_bsdf parameterization.
//
// Single-source header compiled as both C++17 (CPU) and Metal 4 (GPU).
// Convention matches openpbr_eval: eval(wo, wi) returns the measure-weighted scattering density
// S(wo, wi) * |cos(theta_i)| = sum_{p=0..3} M_p * N_p * A_p * tint_p, which integrates to 1.0
// over the full unit sphere S^2 when absorption == 0 and tint == 1.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"
#include "kernel/util/math.h"

struct UcrChiangHairPrepared
{
    ucr_float3 X;      // unit fiber axis (curve_direction orthogonalized against N)
    ucr_float3 uPerp;  // unit projection of wo onto the fiber cross-section plane
    ucr_float3 vPerp;  // cross(X, uPerp)
    float sinThetaO;
    float cosThetaO;
    float sinThetaOp[4];  // cuticle-tilted longitudinal outgoing angles per lobe (p = 0..3)
    float cosThetaOp[4];
    float gammaO;
    float gammaT;
    ucr_float3 Ap[4];    // Fresnel & Beer-Lambert attenuation per lobe (R, TT, TRT, TRRT+)
    ucr_float3 tint[4];  // artistic tints per lobe
    float v[4];          // longitudinal variance per lobe
    float s[4];          // azimuthal logistic scale (already multiplied by sqrt(pi/8))
    float lobePdf[4];    // discrete lobe selection probability
    ucr_float3 emission;
};

ucr_device_fn float ucr_hair_safe_sqrt(float x)
{
    return sqrt(max(x, 0.0f));
}

// Modified Bessel function of the first kind, I_0(x), 16-term power series (accurate to <3e-7 for x <= 12).
ucr_device_fn float ucr_hair_i0(float x)
{
    float val = 1.0f;
    float term = 1.0f;
    const float x2 = x * x;
    for (int k = 1; k <= 16; ++k)
    {
        const float fk = float(k);
        term *= x2 / (4.0f * fk * fk);
        val += term;
    }
    return val;
}

ucr_device_fn float ucr_hair_log_i0(float x)
{
    if (x > 12.0f)
    {
        const float invX = 1.0f / x;
        return x - 0.5f * log(2.0f * UCR_PI * x) + log(1.0f + 0.125f * invX + (9.0f / 128.0f) * invX * invX);
    }
    return log(max(ucr_hair_i0(x), 1e-30f));
}

ucr_device_fn float ucr_hair_logistic(float x, float s)
{
    const float ax = fabs(x);
    const float e = exp(-ax / s);
    const float d = 1.0f + e;
    return e / (s * d * d);
}

ucr_device_fn float ucr_hair_logistic_cdf(float x, float s)
{
    return 1.0f / (1.0f + exp(-x / s));
}

ucr_device_fn float ucr_hair_trimmed_logistic(float x, float s)
{
    const float denom = max(ucr_hair_logistic_cdf(UCR_PI, s) - ucr_hair_logistic_cdf(-UCR_PI, s), 1e-12f);
    return ucr_hair_logistic(x, s) / denom;
}

ucr_device_fn float ucr_hair_phi(int p, float gammaO, float gammaT)
{
    return 2.0f * float(p) * gammaT - 2.0f * gammaO + float(p) * UCR_PI;
}

ucr_device_fn float ucr_hair_wrap_pi(float angle)
{
    const float twoPi = 2.0f * UCR_PI;
    return angle - twoPi * floor((angle + UCR_PI) / twoPi);
}

// Longitudinal scattering function M_p(theta_i, theta_o_p, v).
// Integrates to 1 over sin(theta_i) in [-1, 1] for any unit (sinThetaO, cosThetaO) and v > 0.
ucr_device_fn float ucr_hair_mp(float sinThetaI, float cosThetaI, float sinThetaO, float cosThetaO, float v)
{
    const float invV = 1.0f / v;
    const float a = cosThetaO * cosThetaI * invV;
    const float b = sinThetaO * sinThetaI * invV;
    if (v < 0.1f)
        return exp(ucr_hair_log_i0(a) - b - invV + log(invV));
    return (exp(-b) * ucr_hair_i0(a)) / (2.0f * v * sinh(invV));
}

// Azimuthal scattering function N_p(phi).
// Integrates to 1 over phi in [-pi, pi].
ucr_device_fn float ucr_hair_np(float phi, int p, float s, float gammaO, float gammaT)
{
    if (p >= 3)
        return 0.5f * UCR_INV_PI;
    const float dphi = ucr_hair_wrap_pi(phi - ucr_hair_phi(p, gammaO, gammaT));
    return ucr_hair_trimmed_logistic(dphi, s);
}

// Unpolarized dielectric Fresnel reflectance for air (1) to hair (eta).
ucr_device_fn float ucr_hair_fresnel_dielectric(float cosThetaI, float eta)
{
    cosThetaI = clamp(cosThetaI, -1.0f, 1.0f);
    float etaI = 1.0f;
    float etaT = max(eta, 1.0f);
    if (cosThetaI < 0.0f)
    {
        const float tmp = etaI;
        etaI = etaT;
        etaT = tmp;
        cosThetaI = -cosThetaI;
    }
    const float sinThetaI = ucr_hair_safe_sqrt(1.0f - cosThetaI * cosThetaI);
    const float sinThetaT = (etaI / etaT) * sinThetaI;
    if (sinThetaT >= 1.0f)
        return 1.0f;
    const float cosThetaT = ucr_hair_safe_sqrt(1.0f - sinThetaT * sinThetaT);
    const float rParl = (etaT * cosThetaI - etaI * cosThetaT) / max(etaT * cosThetaI + etaI * cosThetaT, 1e-7f);
    const float rPerp = (etaI * cosThetaI - etaT * cosThetaT) / max(etaI * cosThetaI + etaT * cosThetaT, 1e-7f);
    return 0.5f * (rParl * rParl + rPerp * rPerp);
}

ucr_device_fn UcrChiangHairPrepared ucr_chiang_hair_prepare(ucr_private const float* slots,
                                                            ucr_float3 N,
                                                            ucr_float3 curveDir,
                                                            ucr_float3 wo,
                                                            float minRoughness = 0.0f)
{
    UcrChiangHairPrepared h;

    // Ensure N faces wo, and X (fiber tangent) is unit and orthogonal to N.
    if (dot(N, wo) < 0.0f)
        N = -N;
    const ucr_float3 xProj = curveDir - N * dot(curveDir, N);
    h.X = dot(xProj, xProj) > 1e-12f ? normalize(xProj) : ucr_make_frame(N).t;

    h.sinThetaO = clamp(dot(wo, h.X), -1.0f, 1.0f);
    h.cosThetaO = ucr_hair_safe_sqrt(1.0f - h.sinThetaO * h.sinThetaO);

    const ucr_float3 woPerp = wo - h.X * h.sinThetaO;
    const float woPerpLen2 = dot(woPerp, woPerp);
    h.uPerp = woPerpLen2 > 1e-12f ? woPerp * (1.0f / sqrt(woPerpLen2)) : N;
    h.vPerp = cross(h.X, h.uPerp);

    // Fiber offset angle gammaO from the hit normal on the cylinder circumference.
    const float cosGammaO = clamp(dot(N, h.uPerp), 0.0f, 1.0f);
    const float sinGammaO = clamp(-dot(N, h.vPerp), -1.0f, 1.0f);
    h.gammaO = atan2(sinGammaO, cosGammaO);

    const float ior = max(slots[UCR_HAIR_SLOT_IOR], 1.0001f);
    const float sinThetaT = h.sinThetaO / ior;
    const float cosThetaT = max(ucr_hair_safe_sqrt(1.0f - sinThetaT * sinThetaT), 1e-4f);
    const float etaP = ucr_hair_safe_sqrt(ior * ior - h.sinThetaO * h.sinThetaO) / max(h.cosThetaO, 1e-4f);
    const float sinGammaT = clamp(sinGammaO / max(etaP, 1e-4f), -1.0f, 1.0f);
    const float cosGammaT = ucr_hair_safe_sqrt(1.0f - sinGammaT * sinGammaT);
    h.gammaT = asin(sinGammaT);

    // Attenuation terms Ap[0..3]: R, TT, TRT, TRRT+.
    const float f = ucr_hair_fresnel_dielectric(h.cosThetaO * cosGammaO, ior);
    const ucr_float3 zero3 = ucr_make_float3(0.0f, 0.0f, 0.0f);
    const ucr_float3 sigmaA = max(
        ucr_make_float3(slots[UCR_HAIR_SLOT_ABSORPTION + 0], slots[UCR_HAIR_SLOT_ABSORPTION + 1],
                        slots[UCR_HAIR_SLOT_ABSORPTION + 2]),
        zero3);
    const float pathLen = 2.0f * cosGammaT / cosThetaT;
    const ucr_float3 T = exp(-sigmaA * pathLen);

    const float oneMinusF = 1.0f - f;
    h.Ap[0] = ucr_make_float3(f, f, f);
    h.Ap[1] = T * (oneMinusF * oneMinusF);
    h.Ap[2] = h.Ap[1] * T * f;
    const ucr_float3 num3 = h.Ap[2] * T * f;
    const ucr_float3 den3 = ucr_make_float3(1.0f, 1.0f, 1.0f) - T * f;
    h.Ap[3] = ucr_make_float3(den3.x > 1e-6f ? num3.x / den3.x : 0.0f,
                              den3.y > 1e-6f ? num3.y / den3.y : 0.0f,
                              den3.z > 1e-6f ? num3.z / den3.z : 0.0f);

    h.tint[0] = max(ucr_make_float3(slots[UCR_HAIR_SLOT_TINT_R + 0], slots[UCR_HAIR_SLOT_TINT_R + 1],
                                    slots[UCR_HAIR_SLOT_TINT_R + 2]),
                    zero3);
    h.tint[1] = max(ucr_make_float3(slots[UCR_HAIR_SLOT_TINT_TT + 0], slots[UCR_HAIR_SLOT_TINT_TT + 1],
                                    slots[UCR_HAIR_SLOT_TINT_TT + 2]),
                    zero3);
    h.tint[2] = max(ucr_make_float3(slots[UCR_HAIR_SLOT_TINT_TRT + 0], slots[UCR_HAIR_SLOT_TINT_TRT + 1],
                                    slots[UCR_HAIR_SLOT_TINT_TRT + 2]),
                    zero3);
    h.tint[3] = h.tint[2];

    // Cuticle tilt: MaterialX cuticle_angle in [0, 1] remaps to alpha in [-pi/2, pi/2] (default 0.5 -> 0).
    // Applying the tilt to theta_o preserves exact normalization int_{-1}^{1} M_p d(sinThetaI) = 1.
    const float alpha = clamp(slots[UCR_HAIR_SLOT_CUTICLE_ANGLE], 0.0f, 1.0f) * UCR_PI - 0.5f * UCR_PI;
    const float thetaO = asin(h.sinThetaO);
    const float halfPi = 0.5f * UCR_PI - 1e-5f;
    for (int p = 0; p < 4; ++p)
    {
        if (alpha == 0.0f || p == 3)
        {
            h.sinThetaOp[p] = h.sinThetaO;
            h.cosThetaOp[p] = h.cosThetaO;
        }
        else
        {
            const float m = 2.0f - float(p) * 3.0f;  // R: +2, TT: -1, TRT: -4
            const float tp = clamp(thetaO + m * alpha, -halfPi, halfPi);
            h.sinThetaOp[p] = sin(tp);
            h.cosThetaOp[p] = cos(tp);
        }
    }

    // Longitudinal variance v and scaled azimuthal logistic scale s (Chiang 2016 Appendix A, sqrt(pi/8)).
    const float minV = max(1e-4f, minRoughness * minRoughness);
    const float kSqrtPiOver8 = 0.6266570686577501f;
    h.v[0] = clamp(slots[UCR_HAIR_SLOT_ROUGHNESS_R + 0], minV, 100.0f);
    h.v[1] = clamp(slots[UCR_HAIR_SLOT_ROUGHNESS_TT + 0], minV, 100.0f);
    h.v[2] = clamp(slots[UCR_HAIR_SLOT_ROUGHNESS_TRT + 0], minV, 100.0f);
    h.v[3] = h.v[2];
    h.s[0] = clamp(slots[UCR_HAIR_SLOT_ROUGHNESS_R + 1], 1e-3f, 10.0f) * kSqrtPiOver8;
    h.s[1] = clamp(slots[UCR_HAIR_SLOT_ROUGHNESS_TT + 1], 1e-3f, 10.0f) * kSqrtPiOver8;
    h.s[2] = clamp(slots[UCR_HAIR_SLOT_ROUGHNESS_TRT + 1], 1e-3f, 10.0f) * kSqrtPiOver8;
    h.s[3] = h.s[2];

    float weightSum = 0.0f;
    for (int p = 0; p < 4; ++p)
    {
        h.lobePdf[p] = max(ucr_luminance(h.Ap[p] * h.tint[p]), 0.0f);
        weightSum += h.lobePdf[p];
    }
    if (weightSum > 0.0f)
    {
        const float invSum = 1.0f / weightSum;
        for (int p = 0; p < 4; ++p)
            h.lobePdf[p] *= invSum;
    }
    else
    {
        for (int p = 0; p < 4; ++p)
            h.lobePdf[p] = 0.0f;
    }

    h.emission = ucr_make_float3(slots[UCR_SLOT_EMISSION_COLOR + 0], slots[UCR_SLOT_EMISSION_COLOR + 1],
                                 slots[UCR_SLOT_EMISSION_COLOR + 2]) *
                 max(slots[UCR_SLOT_EMISSION_LUMINANCE], 0.0f);
    return h;
}

ucr_device_fn ucr_float3 ucr_chiang_hair_eval(ucr_private const UcrChiangHairPrepared& h, ucr_float3 wi)
{
    const float sinThetaI = clamp(dot(wi, h.X), -1.0f, 1.0f);
    const float cosThetaI = ucr_hair_safe_sqrt(1.0f - sinThetaI * sinThetaI);
    const float phi = atan2(dot(wi, h.vPerp), dot(wi, h.uPerp));
    ucr_float3 sum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    for (int p = 0; p < 4; ++p)
    {
        const float mp = ucr_hair_mp(sinThetaI, cosThetaI, h.sinThetaOp[p], h.cosThetaOp[p], h.v[p]);
        const float np = ucr_hair_np(phi, p, h.s[p], h.gammaO, h.gammaT);
        sum += h.Ap[p] * h.tint[p] * (mp * np);
    }
    return sum;
}

ucr_device_fn float ucr_chiang_hair_pdf(ucr_private const UcrChiangHairPrepared& h, ucr_float3 wi)
{
    const float sinThetaI = clamp(dot(wi, h.X), -1.0f, 1.0f);
    const float cosThetaI = ucr_hair_safe_sqrt(1.0f - sinThetaI * sinThetaI);
    const float phi = atan2(dot(wi, h.vPerp), dot(wi, h.uPerp));
    float pdf = 0.0f;
    for (int p = 0; p < 4; ++p)
    {
        if (h.lobePdf[p] <= 0.0f)
            continue;
        const float mp = ucr_hair_mp(sinThetaI, cosThetaI, h.sinThetaOp[p], h.cosThetaOp[p], h.v[p]);
        const float np = ucr_hair_np(phi, p, h.s[p], h.gammaO, h.gammaT);
        pdf += h.lobePdf[p] * mp * np;
    }
    return pdf;
}

// Importance-samples the Chiang hair BSDF mixture across R, TT, TRT, and TRRT+.
// Returns sampled direction wi, exact solid-angle pdf, and Monte Carlo weight eval(wi) / pdf.
ucr_device_fn void ucr_chiang_hair_sample(ucr_private const UcrChiangHairPrepared& h,
                                          ucr_float3 u,
                                          ucr_private ucr_float3& wi,
                                          ucr_private ucr_float3& sampleWeight,
                                          ucr_private float& pdf)
{
    wi = ucr_make_float3(0.0f, 0.0f, 1.0f);
    sampleWeight = ucr_make_float3(0.0f, 0.0f, 0.0f);
    pdf = 0.0f;

    // Discrete lobe pick with exact uniform remapping of u.x.
    const float uPick = min(u.x, 0.99999994f);
    int p = 0;
    float cdf = 0.0f;
    for (; p < 3; ++p)
    {
        if (uPick < cdf + h.lobePdf[p])
            break;
        cdf += h.lobePdf[p];
    }
    if (!(h.lobePdf[p] > 0.0f))
        return;
    const float u1 = clamp((uPick - cdf) / h.lobePdf[p], 1e-6f, 0.99999994f);
    const float u2 = clamp(u.y, 1e-6f, 0.99999994f);
    const float u3 = clamp(u.z, 1e-6f, 0.99999994f);

    // Longitudinal sampling from exact M_p (Chiang et al. 2016 eq. 7).
    const float vp = h.v[p];
    const float cosTheta = clamp(1.0f + vp * log(u1 + (1.0f - u1) * exp(-2.0f / vp)), -1.0f, 1.0f);
    const float sinTheta = ucr_hair_safe_sqrt(1.0f - cosTheta * cosTheta);
    const float cosPhiL = cos(2.0f * UCR_PI * u2);
    const float sinThetaI = clamp(-cosTheta * h.sinThetaOp[p] + sinTheta * cosPhiL * h.cosThetaOp[p], -1.0f, 1.0f);
    const float cosThetaI = ucr_hair_safe_sqrt(1.0f - sinThetaI * sinThetaI);

    // Azimuthal sampling from exact trimmed logistic N_p (Chiang et al. 2016 eq. 8).
    float phi;
    if (p >= 3)
    {
        phi = (2.0f * u3 - 1.0f) * UCR_PI;
    }
    else
    {
        const float sp = h.s[p];
        const float cdfLo = ucr_hair_logistic_cdf(-UCR_PI, sp);
        const float cdfHi = ucr_hair_logistic_cdf(UCR_PI, sp);
        const float k = max(cdfHi - cdfLo, 1e-12f);
        const float pCdf = clamp(u3 * k + cdfLo, 1e-6f, 1.0f - 1e-6f);
        const float dphi = clamp(-sp * log(1.0f / pCdf - 1.0f), -UCR_PI, UCR_PI);
        phi = ucr_hair_phi(p, h.gammaO, h.gammaT) + dphi;
    }

    wi = normalize(h.X * sinThetaI + (h.uPerp * cos(phi) + h.vPerp * sin(phi)) * cosThetaI);
    pdf = ucr_chiang_hair_pdf(h, wi);
    if (pdf > 0.0f && isfinite(pdf))
        sampleWeight = ucr_chiang_hair_eval(h, wi) / pdf;
    else
        pdf = 0.0f;
}
