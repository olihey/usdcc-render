// The Metal backend's pipelines, all compiled off the render thread (docs/ARCHITECTURE.md §6).
//
// The path tracer is specialised for a set of features (UCR_FEATURE_*) and, with the fast BSDF, for
// the kinds of the scene's materials. A scene starts on the generic variant, which covers every
// feature with the reference BSDF and comes from the binary archive made when the plugin is built
// (archive_tool.mm); the variant for just what it uses is compiled in the background and takes over
// as soon as it is there. The two render the same image but for rounding and, where the scene's has
// the fast BSDF, the odd path that it sends another way (kernel/closure/bsdf.h).
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kernel/material/material_types.h"

#include <cstdint>
#include <memory>

namespace ucr {

constexpr const char* kPipelineArchiveName = "ucr_pipelines.mtl4archive";

// What a path tracer variant is compiled for.
struct PathTraceUses
{
    uint64_t features = 0;  // UCR_FEATURE_*, of the scene and the frame
    // The kinds of the scene's materials, for the fast BSDF (bsdfKinds of device/scene_tables.h, at
    // most UCR_METAL_BSDF_KINDS of them); 0 for the reference.
    uint32_t kinds = 0;

    bool operator==(const PathTraceUses& other) const { return features == other.features && kinds == other.kinds; }
};

class API_AVAILABLE(macos(26.0)) PipelineCache
{
public:
    // archive may be nil; what it lacks is compiled (and kept by the system's own cache).
    bool init(id<MTLDevice> device, id<MTL4Compiler> compiler, id<MTLLibrary> library,
              id<MTL4Archive> archive);

    // The path tracer to render with: the variant for exactly these uses when it is ready, else the
    // ready one with the fewest features beyond them, whose BSDF is the reference or the fast one
    // for these kinds. Waits only while there is none. Nil when every candidate failed to compile.
    //
    // For benchmarks: exact waits for the variant of exactly these uses, and ablate
    // (UCR_ABLATE_* of kernel/util/bench.h) asks for one that leaves work out, which is always
    // waited for. used gets what the variant returned is for.
    id<MTLComputePipelineState> pathTrace(const PathTraceUses& uses, uint32_t ablate = 0, bool exact = false,
                                          PathTraceUses* used = nullptr);
    // The variant for exactly these, or nil while it is being compiled; the first call asks for it.
    id<MTLComputePipelineState> pathTraceIfReady(const PathTraceUses& uses, uint32_t ablate);
    // Starts compiling a variant, or a kernel without variants.
    void requestPathTrace(const PathTraceUses& uses, uint32_t ablate = 0);
    void requestPlain(NSString* name);
    // A kernel without variants; waits for it. Nil when it failed to compile.
    id<MTLComputePipelineState> plain(NSString* name);

    // Pipelines still compiling.
    int pending() const;

    // For archive_tool.mm: compiles what the archive holds.
    static bool compileForArchive(id<MTL4Compiler> compiler, id<MTLLibrary> library);

private:
    struct State;
    std::shared_ptr<State> _state;  // shared with compiles that outlive the cache
    id<MTL4Compiler> _compiler = nil;
    id<MTLLibrary> _library = nil;
    MTL4CompilerTaskOptions* _options = nil;
};

}  // namespace ucr
