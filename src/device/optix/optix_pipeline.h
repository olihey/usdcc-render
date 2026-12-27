// The kernels (device/optix/kernels.cu, compiled to PTX when the project is built) as an
// OptiX pipeline: its programs, the built-in intersection programs of curves and spheres, and the
// shader binding table of each ray generation program.
#pragma once

#include "device/optix/optix_common.h"

#include <string>
#include <vector>

namespace ucr::optix {

// The ray generation programs, each launched on its own. Those of the film are in one pipeline,
// those of interactive frames in another (kernels.cu says why).
enum Program : uint32_t
{
    kFilmPixel,
    kGuideClear,
    kGuideBuild,
    kReweight,
    kAdaptiveError,
    kAdaptiveStop,
    kBlend,           // the film's first samples faded in over the last interactive frame
    kFilmResolve,     // the samples of one launch added to the film
    kInteractive,     // an interactive frame (kernel/integrator/interactive.h)
    kPad,             // its layers' edges repeated to the denoiser's size
    kPresent,         // its denoised image to the film's
    kCacheGradient,   // the radiance cache learns
    kCacheUpdate,
    kProgramCount,
};
constexpr Program kFirstInteractive = kInteractive;

class Pipeline
{
public:
    Pipeline() = default;
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // For scenes that move while the shutter is open, or for those that do not; with curves and points, or
    // for scenes of triangles alone, which such a pipeline traces faster; with the programs of
    // interactive frames (ucr_interactive.ptx) or those of the film (ucr_kernels.ptx).
    // With features, the module is compiled for that value of UcrOptixLaunch::features alone (a bound
    // value), which every launch of the pipeline then has to have: what kernels built to read the
    // features (UCR_OPTIX_BOUND_FEATURES) do for the others is left out.
    bool create(OptixDeviceContext context, const std::vector<char>& kernels, bool moving, bool curves,
                bool interactive, std::string* why, const uint64_t* features = nullptr);
    bool ready() const { return _pipeline != nullptr; }
    // Runs program over width x height x depth threads, reading the launch parameters at params.
    bool launch(Program program, CUdeviceptr params, size_t bytes, unsigned width, unsigned height,
                std::string* why, unsigned depth = 1) const;

private:
    OptixModule _module = nullptr;
    OptixModule _curves = nullptr;
    OptixModule _spheres = nullptr;
    std::vector<OptixProgramGroup> _groups;
    OptixPipeline _pipeline = nullptr;
    Buffer _records;
    OptixShaderBindingTable _sbt[kProgramCount] = {};
    bool _has[kProgramCount] = {};
};

}  // namespace ucr::optix
