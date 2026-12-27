// The Metal backend's pipelines, all compiled off the render thread (docs/ARCHITECTURE.md §6).
//
// The path tracer is specialised for a set of features (UCR_FEATURE_*). A scene starts on the
// generic variant, which covers every feature and comes from the binary archive made when the
// plugin is built (archive_tool.mm); the variant for just its features is compiled in the
// background and takes over as soon as it is there.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kernel/material/material_types.h"

#include <cstdint>
#include <memory>

namespace ucr {

constexpr const char* kPipelineArchiveName = "ucr_pipelines.mtl4archive";

class API_AVAILABLE(macos(26.0)) PipelineCache
{
public:
    // archive may be nil; what it lacks is compiled (and kept by the system's own cache).
    bool init(id<MTLDevice> device, id<MTL4Compiler> compiler, id<MTLLibrary> library,
              id<MTL4Archive> archive);

    // The path tracer to render features with: the variant for exactly them when it is ready,
    // else the ready one with the fewest features beyond them. Waits only while there is none.
    // Nil when every candidate failed to compile.
    //
    // For benchmarks: exact waits for the variant of exactly these features, and ablate
    // (UCR_ABLATE_* of kernel/util/bench.h) asks for one that leaves work out, which is always
    // waited for. used gets the features of the variant returned.
    id<MTLComputePipelineState> pathTrace(uint32_t features, uint32_t ablate = 0, bool exact = false,
                                          uint32_t* used = nullptr);
    // The variant for exactly these, or nil while it is being compiled; the first call asks for it.
    id<MTLComputePipelineState> pathTraceIfReady(uint32_t features, uint32_t ablate);
    // Starts compiling a variant, or a kernel without variants.
    void requestPathTrace(uint32_t features, uint32_t ablate = 0);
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
