// What cuda_parity_test runs on the GPU and on the CPU: kernel functions on arrays of inputs, one
// family at a time. This header is compiled twice, by the host's compiler and as CUDA
// (cuda_parity_kernels.cu), so both sides run the same lines on the same bytes.
#pragma once

#include "kernel/closure/chiang_hair.h"
#include "kernel/closure/openpbr.h"
#include "kernel/light/light.h"
#include "kernel/material/material_eval.h"
#include "kernel/scene/texture_sample.h"
#include "kernel/util/random.h"

// The sampler: every kind of draw of a pixel's sample.
struct ParityRngJob
{
    uint32_t x, y, sample, seed;
};
struct ParityRngResult
{
    float v[16];
};

ucr_device_fn ParityRngResult parity_rng(ParityRngJob job, ucr_global const uint32_t* blueNoise)
{
    // Every second seed with the blue noise table, as the first bounces of a path have it.
    UcrRng rng = ucr_rng_init(job.x, job.y, job.sample, job.seed, (job.seed & 1u) != 0u ? blueNoise : nullptr);
    ParityRngResult r;
    r.v[0] = ucr_rng_next(rng);
    ucr_rng_next2(rng, r.v[1], r.v[2]);
    ucr_rng_next3(rng, r.v[3], r.v[4], r.v[5]);
    r.v[6] = ucr_rng_aside(rng);
    r.v[7] = ucr_rng_time(rng);
    ucr_rng_lens(rng, r.v[8], r.v[9]);
    ucr_rng_wavelengths(rng, r.v[10], r.v[11], r.v[12]);
    ucr_rng_drop_blue_noise(rng);
    r.v[13] = ucr_rng_next(rng);
    ucr_rng_next2(rng, r.v[14], r.v[15]);
    return r;
}

// A BSDF at one pair of directions and one sample.
struct ParityBsdfJob
{
    float p[32];  // the inputs, in parity_bsdf_inputs' order (hair: its slots)
    float wo[3];
    float wi[3];
    float u[3];
    float pad;
    float n[3];        // hair: the normal
    uint32_t flags;    // PARITY_BSDF_*
    float curve[3];    // hair: the curve's direction
    float pad1;
};
#define PARITY_BSDF_THIN_WALLED 0x1u

struct ParityBsdfResult
{
    float eval[3];
    float pdf;
    float sampled[3];
    float samplePdf;
    float weight[3];
    uint32_t lobe;
};

ucr_device_fn OpenPBR_ResolvedInputs parity_bsdf_inputs(ucr_private const ParityBsdfJob& job)
{
    ucr_private const float* p = job.p;
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();
    in.base_weight = p[0];
    in.base_color = vec3(p[1], p[2], p[3]);
    in.base_diffuse_roughness = p[4];
    in.base_metalness = p[5];
    in.specular_weight = p[6];
    in.specular_color = vec3(p[7], p[8], p[9]);
    in.specular_roughness = p[10];
    in.specular_roughness_anisotropy = p[11];
    in.specular_ior = p[12];
    in.coat_weight = p[13];
    in.coat_color = vec3(p[14], p[15], p[16]);
    in.coat_roughness = p[17];
    in.coat_ior = p[18];
    in.coat_darkening = p[19];
    in.fuzz_weight = p[20];
    in.fuzz_color = vec3(p[21], p[22], p[23]);
    in.fuzz_roughness = p[24];
    in.transmission_weight = p[25];
    in.transmission_color = vec3(p[26], p[27], p[28]);
    in.thin_film_weight = p[29];
    in.thin_film_thickness = p[30];
    in.transmission_dispersion_scale = p[31];
    in.geometry_opacity = 1.0f;
    in.geometry_thin_walled = (job.flags & PARITY_BSDF_THIN_WALLED) != 0u;
    in.geometry_basis = openpbr_make_basis(vec3(0.0f, 0.0f, 1.0f), vec3(1.0f, 0.0f, 0.0f), 1.0f);
    in.geometry_coat_basis = in.geometry_basis;
    return in;
}

ucr_device_fn ParityBsdfResult parity_bsdf(ParityBsdfJob job)
{
    const OpenPBR_ResolvedInputs in = parity_bsdf_inputs(job);
    const vec3 wo = vec3(job.wo[0], job.wo[1], job.wo[2]), wi = vec3(job.wi[0], job.wi[1], job.wi[2]);
    const OpenPBR_PreparedBsdf prepared =
        openpbr_prepare(in, vec3(1.0f), OpenPBR_BaseRgbWavelengths_nm, OpenPBR_VacuumIor, wo);
    ParityBsdfResult r;
    const vec3 f = openpbr_get_sum_of_diffuse_specular(openpbr_eval(prepared, wi));
    r.eval[0] = f.x;
    r.eval[1] = f.y;
    r.eval[2] = f.z;
    r.pdf = openpbr_pdf(prepared, wi);
    vec3 sampled = vec3(0.0f);
    OpenPBR_DiffuseSpecular weight;
    float pdf = 0.0f;
    OpenPBR_BsdfLobeType lobe = OpenPBR_BsdfLobeTypeNone;
    openpbr_sample(prepared, vec3(job.u[0], job.u[1], job.u[2]), sampled, weight, pdf, lobe);
    const vec3 w = pdf > 0.0f ? openpbr_get_sum_of_diffuse_specular(weight) : vec3(0.0f);
    if (!(pdf > 0.0f))
        sampled = vec3(0.0f);
    r.sampled[0] = sampled.x;
    r.sampled[1] = sampled.y;
    r.sampled[2] = sampled.z;
    r.samplePdf = pdf;
    r.weight[0] = w.x;
    r.weight[1] = w.y;
    r.weight[2] = w.z;
    r.lobe = pdf > 0.0f ? uint32_t(lobe) : 0u;
    return r;
}

ucr_device_fn ParityBsdfResult parity_hair(ParityBsdfJob job)
{
    float slots[UCR_SLOT_STORAGE];
    for (int i = 0; i < int(UCR_SLOT_STORAGE); ++i)
        slots[i] = i < 32 ? job.p[i] : 0.0f;
    const UcrChiangHairPrepared hair =
        ucr_chiang_hair_prepare(slots, ucr_make_float3(job.n[0], job.n[1], job.n[2]),
                                ucr_make_float3(job.curve[0], job.curve[1], job.curve[2]),
                                ucr_make_float3(job.wo[0], job.wo[1], job.wo[2]));
    const ucr_float3 wi = ucr_make_float3(job.wi[0], job.wi[1], job.wi[2]);
    ParityBsdfResult r;
    const ucr_float3 f = ucr_chiang_hair_eval(hair, wi);
    r.eval[0] = f.x;
    r.eval[1] = f.y;
    r.eval[2] = f.z;
    r.pdf = ucr_chiang_hair_pdf(hair, wi);
    ucr_float3 sampled = ucr_make_float3(0.0f, 0.0f, 0.0f), w = ucr_make_float3(0.0f, 0.0f, 0.0f);
    float pdf = 0.0f;
    ucr_chiang_hair_sample(hair, ucr_make_float3(job.u[0], job.u[1], job.u[2]), sampled, w, pdf);
    if (!(pdf > 0.0f))
    {
        sampled = ucr_make_float3(0.0f, 0.0f, 0.0f);
        w = sampled;
    }
    r.sampled[0] = sampled.x;
    r.sampled[1] = sampled.y;
    r.sampled[2] = sampled.z;
    r.samplePdf = pdf;
    r.weight[0] = w.x;
    r.weight[1] = w.y;
    r.weight[2] = w.z;
    r.lobe = 0u;
    return r;
}

// A light: a sample of it from a point, and a ray from that point against it.
struct ParityLightJob
{
    UcrLightGpu light;
    float p[3];
    float u0;
    float d[3];
    float u1;
};
struct ParityLightResult
{
    float direction[3];
    float distance;
    float radiance[3];
    float pdf;
    float hitRadiance[3];
    float hitT;
    float hitPdf;
    uint32_t delta;
    uint32_t hit;
    uint32_t pad;
};

ucr_device_fn ParityLightResult parity_light(ParityLightJob job)
{
    const ucr_float3 p = ucr_make_float3(job.p[0], job.p[1], job.p[2]);
    const UcrLightSample s = ucr_light_sample(job.light, nullptr, p, job.u0, job.u1);
    ParityLightResult r;
    const bool usable = s.pdf > 0.0f;
    r.direction[0] = usable ? s.direction.x : 0.0f;
    r.direction[1] = usable ? s.direction.y : 0.0f;
    r.direction[2] = usable ? s.direction.z : 0.0f;
    r.distance = usable ? s.distance : 0.0f;
    r.radiance[0] = usable ? s.radiance.x : 0.0f;
    r.radiance[1] = usable ? s.radiance.y : 0.0f;
    r.radiance[2] = usable ? s.radiance.z : 0.0f;
    r.pdf = usable ? s.pdf : 0.0f;
    r.delta = usable && s.delta ? 1u : 0u;
    float t = 0.0f, pdf = 0.0f;
    ucr_float3 radiance = ucr_make_float3(0.0f, 0.0f, 0.0f);
    const bool hit = job.light.type != UCR_LIGHT_DISTANT &&
                     ucr_light_hit(job.light, nullptr, p, ucr_make_float3(job.d[0], job.d[1], job.d[2]), 1e30f, t,
                                   radiance, pdf);
    r.hit = hit ? 1u : 0u;
    r.hitT = hit ? t : 0.0f;
    r.hitPdf = hit ? pdf : 0.0f;
    r.hitRadiance[0] = hit ? radiance.x : 0.0f;
    r.hitRadiance[1] = hit ? radiance.y : 0.0f;
    r.hitRadiance[2] = hit ? radiance.z : 0.0f;
    r.pad = 0u;
    return r;
}

// A texture lookup.
struct ParityTextureJob
{
    uint32_t id;
    uint32_t addrU;
    uint32_t addrV;
    float u;
    float v;
    float dUvDx[2];
    float dUvDy[2];
    float lodBias;
};
struct ParityTextureResult
{
    float rgba[4];
    uint32_t found;
};

template <typename Textures>
ucr_device_fn ParityTextureResult parity_texture(ParityTextureJob job, Textures textures)
{
    ParityTextureResult r;
    r.rgba[0] = r.rgba[1] = r.rgba[2] = r.rgba[3] = 0.0f;
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    r.found = textures.sample(job.id, job.u, job.v, job.addrU, job.addrV,
                              ucr_make_float2(job.dUvDx[0], job.dUvDx[1]),
                              ucr_make_float2(job.dUvDy[0], job.dUvDy[1]), job.lodBias, out)
                  ? 1u
                  : 0u;
    if (r.found != 0u)
        for (int c = 0; c < 4; ++c)
            r.rgba[c] = out[c];
    return r;
}

// A material's program, as tests/material_eval_kernel.metal runs it: primvars are the inputs.
struct ParityMaterialJob
{
    uint32_t codeOffset;
    uint32_t codeCount;
    uint32_t constOffset;
    uint32_t primvarOffset;  // the first of its four-float primvars
    uint32_t primvarCount;
    float timeCode;
    uint32_t pad0;
    uint32_t pad1;
    float initialSlots[UCR_SLOT_STORAGE];
};

struct ParityMaterialEnv
{
    ucr_global const float* primvars;
    uint32_t primvarCount;
    float timeCode;

    bool texture(uint32_t, float, float, uint32_t, uint32_t, ucr_private float*, float = 0.0f) { return false; }
    bool primvar(uint32_t id, ucr_private float* out)
    {
        if (id >= primvarCount)
            return false;
        for (int c = 0; c < 4; ++c)
            out[c] = primvars[size_t(id) * 4 + size_t(c)];
        return true;
    }
    void position(uint32_t space, ucr_private float* out)
    {
        out[0] = space == UCR_SPACE_OBJECT ? 0.37f : 1.37f;
        out[1] = -0.61f;
        out[2] = space == UCR_SPACE_OBJECT ? 0.83f : 2.83f;
        out[3] = 0.0f;
    }
    void normal(uint32_t, ucr_private float* out)
    {
        out[0] = 0.26726124f;
        out[1] = 0.53452248f;
        out[2] = 0.80178373f;
        out[3] = 0.0f;
    }
    void tangent(uint32_t, ucr_private float* out)
    {
        out[0] = 0.96362411f;
        out[1] = -0.14824986f;
        out[2] = -0.22237479f;
        out[3] = 0.0f;
    }
    void bitangent(uint32_t, ucr_private float* out)
    {
        out[0] = 0.0f;
        out[1] = 0.83205029f;
        out[2] = -0.55470020f;
        out[3] = 0.0f;
    }
    void viewDirection(uint32_t, ucr_private float* out)
    {
        out[0] = 0.48f;
        out[1] = -0.6f;
        out[2] = -0.64f;
        out[3] = 0.0f;
    }
    float time() { return timeCode; }
    void transform(uint32_t, uint32_t, uint32_t, ucr_private float*) {}
};

// Writes the UCR_SLOT_STORAGE slots the program leaves.
ucr_device_fn void parity_material(ParityMaterialJob job, ucr_global const UcrInstr* code,
                                   ucr_global const float* constants, ucr_global const float* primvars,
                                   ucr_global float* outSlots)
{
    float slots[UCR_SLOT_STORAGE];
    for (int i = 0; i < int(UCR_SLOT_STORAGE); ++i)
        slots[i] = job.initialSlots[i];
    ParityMaterialEnv env;
    env.primvars = primvars + size_t(job.primvarOffset) * 4;
    env.primvarCount = job.primvarCount;
    env.timeCode = job.timeCode;
    if (job.codeCount > 0u)
        ucr_material_run(code + job.codeOffset, job.codeCount, constants + job.constOffset, slots, env);
    for (int i = 0; i < int(UCR_SLOT_STORAGE); ++i)
        outSlots[i] = slots[i];
}
