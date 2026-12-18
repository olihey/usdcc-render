// M1's surface model for UsdPreviewSurface constants: a Lambert base and a GGX specular lobe with
// Schlick Fresnel, metallic or specular workflow. Clearcoat and transmission wait for the
// OpenPBR closure (docs/ARCHITECTURE.md §8).
//
// Directions are in the shading frame: z is the shading normal, wo points away from the surface
// towards where the light goes.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"

struct UcrPreviewBsdf
{
    ucr_float3 diffuse;  // albedo of the Lambert lobe
    ucr_float3 f0;       // specular reflectance at normal incidence
    float alpha;         // GGX roughness, roughness squared
    float specularProbability;
};

ucr_device_fn ucr_float3 ucr_schlick(ucr_float3 f0, float cosTheta)
{
    const float m = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    const float m5 = m * m * m * m * m;
    return f0 + (ucr_make_float3(1.0f, 1.0f, 1.0f) - f0) * m5;
}

ucr_device_fn UcrPreviewBsdf ucr_preview_bsdf_setup(UcrMaterialGpu m, float cosOut)
{
    const ucr_float3 base = ucr_make_float3(m.baseColor[0], m.baseColor[1], m.baseColor[2]);
    UcrPreviewBsdf b;
    if ((m.flags & UCR_MATERIAL_SPECULAR_WORKFLOW) != 0u)
    {
        b.diffuse = base;
        b.f0 = ucr_make_float3(m.specularColor[0], m.specularColor[1], m.specularColor[2]);
    }
    else
    {
        const float r = (m.ior - 1.0f) / (m.ior + 1.0f);
        const ucr_float3 dielectric = ucr_make_float3(r * r, r * r, r * r);
        const float metallic = clamp(m.metallic, 0.0f, 1.0f);
        b.diffuse = base * (1.0f - metallic);
        b.f0 = mix(dielectric, base, metallic);
    }
    const float roughness = clamp(m.roughness, 0.0f, 1.0f);
    b.alpha = max(roughness * roughness, 1e-3f);

    const float specular = ucr_luminance(ucr_schlick(b.f0, cosOut));
    const float diffuse = ucr_luminance(b.diffuse);
    b.specularProbability = clamp(specular / max(specular + diffuse, 1e-6f), 0.1f, 0.9f);
    if (diffuse <= 0.0f)
        b.specularProbability = 1.0f;
    return b;
}

ucr_device_fn float ucr_ggx_d(float alpha, float cosH)
{
    const float a2 = alpha * alpha;
    const float d = cosH * cosH * (a2 - 1.0f) + 1.0f;
    return a2 / (UCR_PI * d * d);
}

ucr_device_fn float ucr_ggx_lambda(float alpha, float cosTheta)
{
    const float c2 = max(cosTheta * cosTheta, 1e-8f);
    const float t2 = (1.0f - c2) / c2;
    return 0.5f * (sqrt(1.0f + alpha * alpha * t2) - 1.0f);
}

// Returns f * cos(wi) and the pdf of sampling wi with ucr_preview_bsdf_sample.
ucr_device_fn ucr_float3 ucr_preview_bsdf_eval(UcrPreviewBsdf b,
                                               ucr_float3 wo,
                                               ucr_float3 wi,
                                               ucr_private float& pdf)
{
    pdf = 0.0f;
    if (wo.z <= 0.0f || wi.z <= 0.0f)
        return ucr_make_float3(0.0f, 0.0f, 0.0f);

    const ucr_float3 h = normalize(wo + wi);
    const float d = ucr_ggx_d(b.alpha, h.z);
    const float lambdaO = ucr_ggx_lambda(b.alpha, wo.z);
    const float lambdaI = ucr_ggx_lambda(b.alpha, wi.z);
    const float g2 = 1.0f / (1.0f + lambdaO + lambdaI);
    const float g1 = 1.0f / (1.0f + lambdaO);
    const ucr_float3 f = ucr_schlick(b.f0, max(dot(wi, h), 0.0f));

    const ucr_float3 specular = f * (d * g2 / (4.0f * wo.z));
    const ucr_float3 diffuse =
        b.diffuse * ((1.0f - ucr_luminance(ucr_schlick(b.f0, wo.z))) * UCR_INV_PI * wi.z);

    // Visible-normal sampling: pdf(wi) = G1(wo) D / (4 cos(wo)).
    const float specularPdf = g1 * d / (4.0f * wo.z);
    const float diffusePdf = wi.z * UCR_INV_PI;
    pdf = b.specularProbability * specularPdf + (1.0f - b.specularProbability) * diffusePdf;
    return specular + diffuse;
}

// Samples the GGX visible normals (Heitz 2018) or the cosine hemisphere. Returns false when no
// direction above the surface was found.
ucr_device_fn bool ucr_preview_bsdf_sample(UcrPreviewBsdf b,
                                           ucr_float3 wo,
                                           float u0,
                                           float u1,
                                           float u2,
                                           ucr_private ucr_float3& wi)
{
    if (u0 < b.specularProbability)
    {
        const ucr_float3 vh = normalize(ucr_make_float3(b.alpha * wo.x, b.alpha * wo.y, wo.z));
        const float lensq = vh.x * vh.x + vh.y * vh.y;
        const ucr_float3 t1 = lensq > 0.0f
                                  ? ucr_make_float3(-vh.y, vh.x, 0.0f) / sqrt(lensq)
                                  : ucr_make_float3(1.0f, 0.0f, 0.0f);
        const ucr_float3 t2 = cross(vh, t1);
        const float r = sqrt(u1);
        const float phi = 2.0f * UCR_PI * u2;
        const float p1 = r * cos(phi);
        float p2 = r * sin(phi);
        const float s = 0.5f * (1.0f + vh.z);
        p2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - p1 * p1)) + s * p2;
        const ucr_float3 nh =
            t1 * p1 + t2 * p2 + vh * sqrt(max(0.0f, 1.0f - p1 * p1 - p2 * p2));
        const ucr_float3 h =
            normalize(ucr_make_float3(b.alpha * nh.x, b.alpha * nh.y, max(nh.z, 1e-6f)));
        wi = ucr_reflect(-wo, h);
    }
    else
    {
        const float r = sqrt(u1);
        const float phi = 2.0f * UCR_PI * u2;
        wi = ucr_make_float3(r * cos(phi), r * sin(phi), sqrt(max(0.0f, 1.0f - u1)));
    }
    return wi.z > 0.0f;
}
