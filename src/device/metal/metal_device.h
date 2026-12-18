// The Metal backend. Plain C++ here; the Objective-C++ lives in metal_device.mm.
#pragma once

#include "device/device.h"

#include <memory>
#include <string>

namespace ucr {

// Returns null and fills reason when this Mac cannot run the backend (no Metal 4 GPU, or the
// kernels cannot be loaded or compiled).
std::unique_ptr<Device> createMetalDevice(const DeviceOptions& options, std::string* reason);

}  // namespace ucr
