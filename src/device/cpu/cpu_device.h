// The CPU backend: the kernels compiled as C++, run over tiles of the film with TBB, rays traced by
// Embree. It is the reference the GPU backends are tested against (tests/parity_test.cpp), so it runs
// the same code on the same random numbers. It has no denoiser for interactive frames, so it renders
// them only for tests (FrameRequest::interactiveCapture), shown as they were traced.
#pragma once

#include "device/device.h"

#include <memory>

namespace ucr {

std::unique_ptr<Device> createCpuDevice();

}  // namespace ucr
