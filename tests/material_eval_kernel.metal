// Compute kernel that runs ucr_material_run on the Metal GPU for material_oracle_test,
// compiled with the same flags as the renderer's own Metal kernels.
#include "kernel/material/material_eval.h"

struct UcrTestJob
{
    uint32_t codeOffset;
    uint32_t codeCount;
    uint32_t constOffset;
    uint32_t primvarOffset;  // first vec4 in primvars[]
    uint32_t primvarCount;
    float timeCode;
    uint32_t pad0;
    uint32_t pad1;
    float initialSlots[UCR_SLOT_STORAGE];
};

struct UcrTestGpuEnv
{
    device const float4* primvars;
    uint32_t primvarOffset;
    uint32_t primvarCount;
    float timeCode;

    bool texture(uint32_t, float, float, uint32_t, uint32_t, thread float*, float = 0.0f) thread
    {
        return false;
    }
    bool primvar(uint32_t id, thread float* out) thread
    {
        if (id >= primvarCount)
            return false;
        const float4 v = primvars[primvarOffset + id];
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
        return true;
    }
    void position(uint32_t space, thread float* out) thread
    {
        if (space == UCR_SPACE_OBJECT)
        {
            out[0] = 0.37f; out[1] = -0.61f; out[2] = 0.83f; out[3] = 0.0f;
        }
        else
        {
            out[0] = 1.37f; out[1] = -0.61f; out[2] = 2.83f; out[3] = 0.0f;
        }
    }
    void normal(uint32_t, thread float* out) thread
    {
        out[0] = 0.26726124f; out[1] = 0.53452248f; out[2] = 0.80178373f; out[3] = 0.0f;
    }
    void tangent(uint32_t, thread float* out) thread
    {
        out[0] = 0.96362411f; out[1] = -0.14824986f; out[2] = -0.22237479f; out[3] = 0.0f;
    }
    void bitangent(uint32_t, thread float* out) thread
    {
        out[0] = 0.0f; out[1] = 0.83205029f; out[2] = -0.55470020f; out[3] = 0.0f;
    }
    void viewDirection(uint32_t, thread float* out) thread
    {
        out[0] = 0.48f; out[1] = -0.6f; out[2] = -0.64f; out[3] = 0.0f;
    }
    float time() thread { return timeCode; }
    void transform(uint32_t, uint32_t, uint32_t, thread float*) thread {}
};

kernel void ucr_test_eval_materials(device const UcrTestJob* jobs [[buffer(0)]],
                                    device const UcrInstr* code [[buffer(1)]],
                                    device const float* constants [[buffer(2)]],
                                    device const float4* primvars [[buffer(3)]],
                                    device float* outSlots [[buffer(4)]],
                                    constant uint32_t& jobCount [[buffer(5)]],
                                    uint tid [[thread_position_in_grid]])
{
    if (tid >= jobCount)
        return;
    const UcrTestJob job = jobs[tid];
    float slots[UCR_SLOT_STORAGE];
    for (int i = 0; i < UCR_SLOT_STORAGE; ++i)
        slots[i] = job.initialSlots[i];
    UcrTestGpuEnv env;
    env.primvars = primvars;
    env.primvarOffset = job.primvarOffset;
    env.primvarCount = job.primvarCount;
    env.timeCode = job.timeCode;
    if (job.codeCount > 0u)
    {
        ucr_material_run(code + job.codeOffset, job.codeCount, constants + job.constOffset, slots, env);
    }
    device float* dst = outSlots + size_t(tid) * UCR_SLOT_STORAGE;
    for (int i = 0; i < UCR_SLOT_STORAGE; ++i)
        dst[i] = slots[i];
}
