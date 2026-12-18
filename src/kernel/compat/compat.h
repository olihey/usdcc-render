// What every kernel header includes first. It picks the target's compatibility layer, so the
// code after it reads the same as MSL, as C++ on the CPU and, later, as CUDA
// (docs/ARCHITECTURE.md §5).
//
// Rules for kernel code:
// - Pointers to film and scene memory are ucr_global, read-only parameter blocks ucr_constant.
// - Functions are ucr_device_fn: no virtual functions, exceptions, recursion or allocation.
// - Types shared with the host use fixed-size scalars and plain arrays, never MSL vector types,
//   so their layout is the same on both sides.
#pragma once

#if defined(__METAL_VERSION__)
#include "kernel/compat/metal.h"
#else
#include "kernel/compat/cpu.h"
#endif
