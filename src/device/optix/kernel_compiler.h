// The film's kernels compiled for the features of one scene and frame (UCR_FEATURE_*), where the
// image is rendered: NVRTC compiles the sources that come with the plugin (resources/kernels) with
// UCR_OPTIX_FEATURES set, the fast BSDF for the kinds of the scene's materials (UCR_BSDF_KINDS of
// kernel/closure/bsdf.h), and every function inlined (UCR_CUDA_FORCE_INLINE) but the few that are
// better called (UCR_CUDA_CALLS, kernel/compat/cuda.h). Asked to, the kernels also reorder threads
// after a trace (UCR_OPTIX_REORDER, kernels.cu): kernels of their own, kept beside the others.
// What a scene lacks is then gone before the compiler decides what a path carries; binding
// the features of the kernels for every scene (optix_pipeline.h) takes it out after, of PTX. A
// path tracer for one scene is 1.4 to 6 times as fast as the one for all; a bound one 1.3 to 1.7.
//
// A compile takes OptiX's headers on the machine, which OptiX's licence keeps out of what the
// plugin may bring, and NVRTC, which an installed plugin has beside the kernels (resources/nvrtc)
// or finds in a CUDA toolkit. No header of the toolkit: kernel/compat/cuda_std stands in for the
// two that the kernels and OptiX's headers include. Where one is missing there is no compiler, and
// the device binds the features instead.
//
// Compiling takes a quarter of a minute, so the PTX is kept: in UCR_KERNEL_CACHE, else in
// usdcc-render/kernels of the user's cache folder (LOCALAPPDATA, XDG_CACHE_HOME or ~/.cache), under
// a name made of everything it depends on. OptiX keeps what it makes of the PTX in a cache of its own.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ucr::optix {

class KernelCompiler
{
public:
    // Finds the sources in kernelDirectory/kernels, NVRTC and OptiX's headers; false, with what
    // is missing. Reads the sources for the name kernels are kept under, but loads nothing yet.
    bool find(const std::string& kernelDirectory, std::string* why);
    // The kernels for features as PTX, from the cache or compiled now; cached says which. reorder:
    // the ones that reorder threads after a trace. One call at a time, from any thread.
    // kinds: of the materials, for the fast BSDF (bsdfKinds of device/scene_tables.h; 0 without it).
    // called: the closures of the large kinds are functions that are called (UCR_CLOSURES_CALLED).
    bool compile(uint64_t features, uint64_t kinds, bool called, const std::string& programs, bool reorder,
                 std::vector<char>* ptx, bool* cached, std::string* why);

private:
    std::string _sources;               // the folder with device/, kernel/ and third_party/
    std::vector<std::string> _options;  // NVRTC's, as the kernels for every scene were built
    std::string _optix;                 // the folder of optix.h
    std::string _library;               // NVRTC
    std::string _cache;                 // the folder PTX is kept in; empty: nowhere
    std::string _key;                   // of the sources, the options and the compiler
};

}  // namespace ucr::optix
