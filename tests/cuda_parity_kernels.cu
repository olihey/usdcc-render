// The GPU side of cuda_parity_test: one CUDA kernel for each family of cuda_parity_jobs.h, a
// thread for each job.
#include "cuda_parity_jobs.h"
#include "device/optix/texture_objects.h"

static uint32_t parity_index()
{
    return blockIdx.x * blockDim.x + threadIdx.x;
}

extern "C" __global__ void parity_rng_kernel(const ParityRngJob* jobs, ParityRngResult* results, uint32_t count,
                                             const uint32_t* blueNoise)
{
    const uint32_t i = parity_index();
    if (i < count)
        results[i] = parity_rng(jobs[i], blueNoise);
}

extern "C" __global__ void parity_bsdf_kernel(const ParityBsdfJob* jobs, ParityBsdfResult* results, uint32_t count)
{
    const uint32_t i = parity_index();
    if (i < count)
        results[i] = parity_bsdf(jobs[i]);
}

extern "C" __global__ void parity_hair_kernel(const ParityBsdfJob* jobs, ParityBsdfResult* results, uint32_t count)
{
    const uint32_t i = parity_index();
    if (i < count)
        results[i] = parity_hair(jobs[i]);
}

extern "C" __global__ void parity_light_kernel(const ParityLightJob* jobs, ParityLightResult* results, uint32_t count)
{
    const uint32_t i = parity_index();
    if (i < count)
        results[i] = parity_light(jobs[i]);
}

extern "C" __global__ void parity_texture_kernel(const ParityTextureJob* jobs, ParityTextureResult* results,
                                                 uint32_t count, const UcrBufferTextures* textures)
{
    const uint32_t i = parity_index();
    if (i < count)
        results[i] = parity_texture(jobs[i], *textures);
}

extern "C" __global__ void parity_texture_hardware_kernel(const ParityTextureJob* jobs, ParityTextureResult* results,
                                                          uint32_t count, const UcrOptixTextures* textures)
{
    const uint32_t i = parity_index();
    if (i < count)
        results[i] = parity_texture(jobs[i], *textures);
}

extern "C" __global__ void parity_material_kernel(const ParityMaterialJob* jobs, float* outSlots, uint32_t count,
                                                  const UcrInstr* code, const float* constants,
                                                  const float* primvars)
{
    const uint32_t i = parity_index();
    if (i < count)
        parity_material(jobs[i], code, constants, primvars, outSlots + size_t(i) * UCR_SLOT_STORAGE);
}
