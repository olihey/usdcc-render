// The OptiX backend: the kernels compiled as CUDA (device/optix/kernels.cu), the megakernel one ray
// generation program a pixel as on Metal, rays traced by OptiX on NVIDIA's RT cores. Its scene
// tables, random numbers and texture filtering are the CPU backend's, so the two make the same
// images to rounding (tests/parity_test.cpp checks that). Its interactive frames are denoised by
// OptiX's temporal denoiser (optix_interactive.h) where Metal's are by MetalFX.
#pragma once

#include "device/device.h"

#include <memory>
#include <string>

namespace ucr {

// Null where there is no NVIDIA driver, GPU or OptiX, or the compiled kernels are not in
// options.kernelDirectory; why says which.
std::unique_ptr<Device> createOptixDevice(const DeviceOptions& options, std::string* why);

}  // namespace ucr
