// Stand-in for the CUDA toolkit's <cuda_fp16.h> when the kernels are compiled by NVRTC. OptiX's
// device headers include it for two things: the vector types and what makes them, which the
// toolkit's brings along, and the half type, which they name where they tell the element types
// of cooperative vectors apart. The kernels use no half of CUDA's (ucr_half in
// kernel/compat/cuda.h reads theirs), so it is the type alone, with the toolkit's name and size.
#pragma once

#include "vector_functions.h"
#include "vector_types.h"

struct alignas(2) __half
{
    unsigned short __x;
};
typedef __half half;
