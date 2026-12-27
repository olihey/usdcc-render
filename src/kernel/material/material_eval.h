// The bytecode interpreter for material programs (docs/ARCHITECTURE.md §8.1). The same code runs
// in the kernels and on the host, where the compiler uses it to fold constants, so a folded
// value and a value computed per hit cannot differ.
//
// Env supplies what depends on the backend and the hit:
//   bool env.texture(uint32_t id, float u, float v, uint32_t addrU, uint32_t addrV, float out[4], float lodBias)
//   bool env.primvar(uint32_t id, float out[4])
//   void env.position(uint32_t space, float out[4])   and normal, tangent, bitangent, viewDirection alike
//   void env.transform(uint32_t kind, uint32_t from, uint32_t to, float v[4])
//   float env.time()
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/material/material_types.h"
#include "kernel/material/mx_noise.h"

#define UCR_MAT_PI 3.14159265358979323846f

ucr_device_fn float ucr_mat_sign(float v)
{
    return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
}

ucr_device_fn float ucr_mat_round(float v)
{
    // GLSL round: halfway cases away from zero, as std::round.
    return v >= 0.0f ? floor(v + 0.5f) : -floor(-v + 0.5f);
}

// MaterialX mx_blackbody: Planckian locus approximation, CIE xy to linear Rec.709.
ucr_device_fn void ucr_mat_blackbody(float kelvin, ucr_private float* out)
{
    kelvin = clamp(kelvin, 800.0f, 25000.0f);
    const float t = 1000.0f / kelvin;
    const float t2 = t * t, t3 = t2 * t;
    const float xc = kelvin < 4000.0f ? -0.2661239f * t3 - 0.2343580f * t2 + 0.8776956f * t + 0.179910f
                                      : -3.0258469f * t3 + 2.1070379f * t2 + 0.2226347f * t + 0.240390f;
    const float xc2 = xc * xc, xc3 = xc2 * xc;
    float yc;
    if (kelvin < 2222.0f)
        yc = -1.1063814f * xc3 - 1.34811020f * xc2 + 2.18555832f * xc - 0.20219683f;
    else if (kelvin < 4000.0f)
        yc = -0.9549476f * xc3 - 1.37418593f * xc2 + 2.09137015f * xc - 0.16748867f;
    else
        yc = 3.0817580f * xc3 - 5.87338670f * xc2 + 3.75112997f * xc - 0.37001483f;
    if (yc <= 0.0f)
    {
        out[0] = out[1] = out[2] = 1.0f;
        return;
    }
    const float X = xc / yc, Y = 1.0f, Z = (1.0f - xc - yc) / yc;
    out[0] = max(3.2406f * X - 1.5372f * Y - 0.4986f * Z, 0.0f);
    out[1] = max(-0.9689f * X + 1.8758f * Y + 0.0415f * Z, 0.0f);
    out[2] = max(0.0557f * X - 0.2040f * Y + 1.0570f * Z, 0.0f);
}

ucr_device_fn float ucr_mat_fract(float v)
{
    return v - floor(v);
}

ucr_device_fn float ucr_mat_mod(float a, float b)
{
    return a - b * floor(a / b);
}

ucr_device_fn float ucr_mat_smoothstep(float low, float high, float x)
{
    // MaterialX mx_smoothstep_float: a step when low >= high.
    if (x >= high)
        return 1.0f;
    if (x <= low)
        return 0.0f;
    const float t = (x - low) / (high - low);
    return t * t * (3.0f - 2.0f * t);
}

// MaterialX mx_rgbtohsv / mx_hsvtorgb (hue in [0, 1)).
ucr_device_fn void ucr_mat_rgb_to_hsv(ucr_private float* c)
{
    const float r = c[0], g = c[1], b = c[2];
    const float mincomp = min(r, min(g, b));
    const float maxcomp = max(r, max(g, b));
    const float delta = maxcomp - mincomp;
    float h = 0.0f, s = 0.0f;
    const float v = maxcomp;
    if (maxcomp > 0.0f)
        s = delta / maxcomp;
    if (s > 0.0f)
    {
        if (r >= maxcomp)
            h = (g - b) / delta;
        else if (g >= maxcomp)
            h = 2.0f + (b - r) / delta;
        else
            h = 4.0f + (r - g) / delta;
        h *= 1.0f / 6.0f;
        if (h < 0.0f)
            h += 1.0f;
    }
    c[0] = h;
    c[1] = s;
    c[2] = v;
}

ucr_device_fn void ucr_mat_hsv_to_rgb(ucr_private float* c)
{
    float h = c[0];
    const float s = c[1], v = c[2];
    if (s < 0.0001f)
    {
        c[0] = c[1] = c[2] = v;
        return;
    }
    h = 6.0f * (h - floor(h));
    const int hi = int(h);
    const float f = h - float(hi);
    const float p = v * (1.0f - s);
    const float q = v * (1.0f - s * f);
    const float t = v * (1.0f - s * (1.0f - f));
    float r, g, b;
    if (hi == 0) { r = v; g = t; b = p; }
    else if (hi == 1) { r = q; g = v; b = p; }
    else if (hi == 2) { r = p; g = v; b = t; }
    else if (hi == 3) { r = p; g = q; b = v; }
    else if (hi == 4) { r = t; g = p; b = v; }
    else { r = v; g = p; b = q; }
    c[0] = r;
    c[1] = g;
    c[2] = b;
}

ucr_device_fn float ucr_mat_unary(uint32_t op, float x)
{
    switch (op)
    {
    case UCR_OP_ABS: return fabs(x);
    case UCR_OP_SIGN: return ucr_mat_sign(x);
    case UCR_OP_FLOOR: return floor(x);
    case UCR_OP_CEIL: return ceil(x);
    case UCR_OP_ROUND: return ucr_mat_round(x);
    case UCR_OP_FRACT: return ucr_mat_fract(x);
    case UCR_OP_SQRT: return sqrt(x);
    case UCR_OP_EXP: return exp(x);
    case UCR_OP_LN: return log(x);
    case UCR_OP_SIN: return ucr_wide_sin(x);
    case UCR_OP_COS: return ucr_wide_cos(x);
    case UCR_OP_TAN: return tan(x);
    case UCR_OP_ASIN: return asin(x);
    case UCR_OP_ACOS: return acos(x);
    case UCR_OP_NOT: return x != 0.0f ? 0.0f : 1.0f;
    default: return x;
    }
}

ucr_device_fn float ucr_mat_binary(uint32_t op, float a, float b)
{
    switch (op)
    {
    case UCR_OP_ADD: return a + b;
    case UCR_OP_SUB: return a - b;
    case UCR_OP_MUL: return a * b;
    case UCR_OP_DIV: return a / b;
    case UCR_OP_MOD: return ucr_mat_mod(a, b);
    case UCR_OP_POW: return pow(a, b);
    case UCR_OP_MIN: return min(a, b);
    case UCR_OP_MAX: return max(a, b);
    case UCR_OP_ATAN2: return atan2(a, b);
    case UCR_OP_AND: return (a != 0.0f && b != 0.0f) ? 1.0f : 0.0f;
    case UCR_OP_OR: return (a != 0.0f || b != 0.0f) ? 1.0f : 0.0f;
    case UCR_OP_XOR: return ((a != 0.0f) != (b != 0.0f)) ? 1.0f : 0.0f;
    default: return a;
    }
}

// One instruction, on the registers r: opcode op on w floats, from the registers a, b, c and e to d.
// constants is the material's own block. Kernels compiled for a scene call it with instructions that are
// known then (device/optix/material_programs.h), which leaves of it what each one does. Its parts are
// arguments of their own for that: a compiler drops the other cases before it copies them.
template <typename Env>
ucr_device_inline_fn void ucr_material_step(uint32_t op, uint32_t w, uint32_t d, uint32_t a, uint32_t b, uint32_t c,
                                            uint32_t e, uint32_t imm, float lodBias,
                                            ucr_global const float* constants, ucr_private float (*r)[4],
                                            ucr_private float* slots, ucr_private Env& env)
{
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    switch (op)
    {
    case UCR_OP_CONST:
        for (uint32_t k = 0; k < w; ++k)
            t[k] = constants[imm + k];
        break;
    case UCR_OP_STORE:
        for (uint32_t k = 0; k < w; ++k)
            slots[imm + k] = r[a][k];
        return;
    case UCR_OP_SPLAT:
        t[0] = t[1] = t[2] = t[3] = r[a][0];
        break;
    case UCR_OP_EXTRACT:
        t[0] = r[a][imm & 3u];
        break;
    case UCR_OP_COMBINE:
        t[0] = r[a][0];
        if (w > 1) t[1] = r[b][0];
        if (w > 2) t[2] = r[c][0];
        if (w > 3) t[3] = r[e][0];
        break;
    case UCR_OP_MOVE:
        for (uint32_t k = 0; k < 4; ++k)
            t[k] = k < w ? r[a][k] : 0.0f;
        if (imm == 2u && w < 4)
            t[3] = 1.0f;
        break;
    case UCR_OP_ADD: case UCR_OP_SUB: case UCR_OP_MUL: case UCR_OP_DIV: case UCR_OP_MOD:
    case UCR_OP_POW: case UCR_OP_MIN: case UCR_OP_MAX: case UCR_OP_ATAN2:
    case UCR_OP_AND: case UCR_OP_OR: case UCR_OP_XOR:
        for (uint32_t k = 0; k < w; ++k)
            t[k] = ucr_mat_binary(op, r[a][k], r[b][k]);
        break;
    case UCR_OP_ABS: case UCR_OP_SIGN: case UCR_OP_FLOOR: case UCR_OP_CEIL:
    case UCR_OP_ROUND: case UCR_OP_FRACT: case UCR_OP_SQRT: case UCR_OP_EXP: case UCR_OP_LN:
    case UCR_OP_SIN: case UCR_OP_COS: case UCR_OP_TAN: case UCR_OP_ASIN: case UCR_OP_ACOS:
    case UCR_OP_NOT:
        for (uint32_t k = 0; k < w; ++k)
            t[k] = ucr_mat_unary(op, r[a][k]);
        break;
    case UCR_OP_CLAMP:
        for (uint32_t k = 0; k < w; ++k)
            t[k] = min(max(r[a][k], r[b][k]), r[c][k]);
        break;
    case UCR_OP_MIX:
        for (uint32_t k = 0; k < w; ++k)
            t[k] = r[a][k] + (r[b][k] - r[a][k]) * r[c][k];
        break;
    case UCR_OP_SMOOTHSTEP:
        for (uint32_t k = 0; k < w; ++k)
            t[k] = ucr_mat_smoothstep(r[b][k], r[c][k], r[a][k]);
        break;
    case UCR_OP_SELECT_GT: case UCR_OP_SELECT_GE: case UCR_OP_SELECT_EQ:
    {
        const float x = r[a][0], y = r[b][0];
        const bool take = op == UCR_OP_SELECT_GT ? x > y : (op == UCR_OP_SELECT_GE ? x >= y : x == y);
        // Both values, then one of them: a register chosen at run time would put them all in memory.
        for (uint32_t k = 0; k < 4; ++k)
        {
            const float yes = r[c][k], no = r[e][k];
            t[k] = take ? yes : no;
        }
        break;
    }
    case UCR_OP_DOT:
        for (uint32_t k = 0; k < w; ++k)
            t[0] += r[a][k] * r[b][k];
        break;
    case UCR_OP_CROSS:
        t[0] = r[a][1] * r[b][2] - r[a][2] * r[b][1];
        t[1] = r[a][2] * r[b][0] - r[a][0] * r[b][2];
        t[2] = r[a][0] * r[b][1] - r[a][1] * r[b][0];
        break;
    case UCR_OP_LENGTH:
        for (uint32_t k = 0; k < w; ++k)
            t[0] += r[a][k] * r[a][k];
        t[0] = sqrt(t[0]);
        break;
    case UCR_OP_NORMALIZE:
    {
        float l = 0.0f;
        for (uint32_t k = 0; k < w; ++k)
            l += r[a][k] * r[a][k];
        l = l > 0.0f ? 1.0f / sqrt(l) : 0.0f;
        for (uint32_t k = 0; k < w; ++k)
            t[k] = r[a][k] * l;
        break;
    }
    case UCR_OP_LUMINANCE:
    {
        const float y = r[a][0] * r[b][0] + r[a][1] * r[b][1] + r[a][2] * r[b][2];
        t[0] = t[1] = t[2] = y;
        t[3] = r[a][3];
        break;
    }
    case UCR_OP_RGB_TO_HSV:
    case UCR_OP_HSV_TO_RGB:
        for (uint32_t k = 0; k < 4; ++k)
            t[k] = r[a][k];
        if (op == UCR_OP_RGB_TO_HSV)
            ucr_mat_rgb_to_hsv(t);
        else
            ucr_mat_hsv_to_rgb(t);
        break;
    case UCR_OP_POSITION:
        env.position(imm, t);
        break;
    case UCR_OP_NORMAL:
        env.normal(imm, t);
        break;
    case UCR_OP_TANGENT:
        env.tangent(imm, t);
        break;
    case UCR_OP_BITANGENT:
        env.bitangent(imm, t);
        break;
    case UCR_OP_VIEWDIRECTION:
        env.viewDirection(imm, t);
        break;
    case UCR_OP_PRIMVAR:
        if (!env.primvar(imm, t))
            for (uint32_t k = 0; k < 4; ++k)
                t[k] = r[a][k];
        break;
    case UCR_OP_TIME:
        t[0] = env.time();
        break;
    case UCR_OP_TRANSFORM:
        for (uint32_t k = 0; k < 4; ++k)
            t[k] = r[a][k];
        env.transform(imm & 0xfu, (imm >> 4) & 0xfu, (imm >> 8) & 0xfu, t);
        break;
    case UCR_OP_NOISE:
        ucr_mx_noise(int(imm), int(w), r[a], t);
        break;
    case UCR_OP_FRACTAL:
        ucr_mx_fractal(int(imm), int(w), r[a], int(r[b][0]), r[c][0], r[e][0], t);
        break;
    case UCR_OP_CELLNOISE:
        t[0] = ucr_mx_cell_noise(int(imm), r[a]);
        break;
    case UCR_OP_WORLEY:
        ucr_mx_worley(int(imm), int(w), r[a], r[b][0], int(r[c][0]), t);
        break;
    case UCR_OP_BLACKBODY:
        ucr_mat_blackbody(r[a][0], t);
        break;
    case UCR_OP_FLAKE:
        ucr_mx_flake(r[a], r[b][0], r[b][1], r[b][2], int(imm), t);
        break;
    case UCR_OP_IMAGE:
        if (!env.texture(imm, r[a][0], r[a][1], c, e, t, lodBias))
            for (uint32_t k = 0; k < 4; ++k)
                t[k] = r[b][k];
        break;
    default:
        break;
    }
    for (uint32_t k = 0; k < 4; ++k)
        r[d][k] = t[k];
}

// Runs code[0 .. count) and writes into slots.
template <typename Env>
ucr_device_fn void ucr_material_run(ucr_global const UcrInstr* code,
                                    uint32_t count,
                                    ucr_global const float* constants,
                                    ucr_private float* slots,
                                    ucr_private Env& env)
{
    float r[UCR_MAT_MAX_REGISTERS][4];
    for (uint32_t pc = 0; pc < count; ++pc)
    {
        const UcrInstr in = code[pc];
        ucr_material_step(ucr_instr_opcode(in), ucr_instr_width(in), in.dst, ucr_instr_arg(in, 0),
                          ucr_instr_arg(in, 1), ucr_instr_arg(in, 2), ucr_instr_arg(in, 3), in.imm,
                          ucr_instr_lod_bias(in), constants, r, slots, env);
    }
}
