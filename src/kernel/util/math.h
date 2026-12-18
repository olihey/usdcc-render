// Small helpers shared by the kernels.
#pragma once

#include "kernel/compat/compat.h"

#define UCR_PI 3.14159265358979323846f
#define UCR_INV_PI 0.31830988618379067154f

ucr_device_fn float ucr_luminance(ucr_float3 c)
{
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

ucr_device_fn ucr_float3 ucr_load_float3(UCR_PTR(float) p, uint32_t index)
{
    return ucr_make_float3(p[index * 3 + 0], p[index * 3 + 1], p[index * 3 + 2]);
}

ucr_device_fn ucr_float3 ucr_reflect(ucr_float3 i, ucr_float3 n)
{
    return i - n * (2.0f * dot(n, i));
}

// An orthonormal basis around n (Duff et al. 2017).
struct UcrFrame
{
    ucr_float3 t;
    ucr_float3 b;
    ucr_float3 n;
};

ucr_device_fn UcrFrame ucr_make_frame(ucr_float3 n)
{
    const float sign = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + n.z);
    const float b = n.x * n.y * a;
    UcrFrame f;
    f.t = ucr_make_float3(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    f.b = ucr_make_float3(b, sign + n.y * n.y * a, -n.y);
    f.n = n;
    return f;
}

ucr_device_fn ucr_float3 ucr_to_local(UcrFrame f, ucr_float3 v)
{
    return ucr_make_float3(dot(v, f.t), dot(v, f.b), dot(v, f.n));
}

ucr_device_fn ucr_float3 ucr_to_world(UcrFrame f, ucr_float3 v)
{
    return f.t * v.x + f.b * v.y + f.n * v.z;
}

// Applies a row-major 4x4 matrix for row vectors (Hydra's convention) to a point, with the
// perspective divide.
ucr_device_fn ucr_float3 ucr_transform_point_rows(ucr_constant float* m, ucr_float3 p, ucr_private float& w)
{
    const float x = p.x * m[0] + p.y * m[4] + p.z * m[8] + m[12];
    const float y = p.x * m[1] + p.y * m[5] + p.z * m[9] + m[13];
    const float z = p.x * m[2] + p.y * m[6] + p.z * m[10] + m[14];
    w = p.x * m[3] + p.y * m[7] + p.z * m[11] + m[15];
    return ucr_make_float3(x, y, z) / w;
}
