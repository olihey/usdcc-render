// Stand-in for the CUDA toolkit's <vector_types.h> when the kernels are compiled by NVRTC, which
// has the vector types (float3, uint3 and the rest) declared already: nothing is left for it to
// declare. With this and cuda_fp16.h, compiling the kernels takes no header of the toolkit, so a
// machine needs only OptiX's to compile them for a scene (device/optix/kernel_compiler.h).
#pragma once
