// The kernels (device/optix/kernels.cu, compiled to PTX when the project is built) as an
// OptiX pipeline: its programs, the built-in intersection programs of curves and spheres, and the
// shader binding table of each ray generation program.
#pragma once

#include "device/optix/optix_common.h"

#include <string>
#include <vector>

namespace ucr::optix {

// The ray generation programs, each launched on its own.
enum Program : uint32_t
{
    kFilmPixel,
    kGuideClear,
    kGuideBuild,
    kReweight,
    kAdaptiveError,
    kAdaptiveStop,
    kProgramCount,
};

class Pipeline
{
public:
    Pipeline() = default;
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // For scenes that move while the shutter is open, or for those that do not.
    bool create(OptixDeviceContext context, const std::vector<char>& kernels, bool moving, std::string* why);
    bool ready() const { return _pipeline != nullptr; }
    // Runs program over width x height threads, reading the launch parameters at params.
    bool launch(Program program, CUdeviceptr params, size_t bytes, unsigned width, unsigned height,
                std::string* why) const;

private:
    OptixModule _module = nullptr;
    OptixModule _curves = nullptr;
    OptixModule _spheres = nullptr;
    std::vector<OptixProgramGroup> _groups;
    OptixPipeline _pipeline = nullptr;
    Buffer _records;
    OptixShaderBindingTable _sbt[kProgramCount] = {};
};

}  // namespace ucr::optix
