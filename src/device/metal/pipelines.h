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
#include <string>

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
    id<MTLComputePipelineState> pathTrace(uint32_t features);
    // Starts compiling a variant, or a kernel without variants.
    void requestPathTrace(uint32_t features);
    void requestPlain(NSString* name);
    // A kernel without variants; waits for it. Nil when it failed to compile.
    id<MTLComputePipelineState> plain(NSString* name);
    // Another kernel specialised for exactly these features (the wavefront driver's stages); waits
    // for it. Nil when it failed to compile.
    id<MTLComputePipelineState> specialized(NSString* name, uint32_t features);

    // Pipelines still compiling.
    int pending() const;

    // For archive_tool.mm: compiles what the archive holds.
    static bool compileForArchive(id<MTL4Compiler> compiler, id<MTLLibrary> library);

private:
    void request(const std::string& key, MTL4ComputePipelineDescriptor* descriptor);
    id<MTLComputePipelineState> wait(const std::string& key);

    struct State;
    std::shared_ptr<State> _state;  // shared with compiles that outlive the cache
    id<MTL4Compiler> _compiler = nil;
    id<MTLLibrary> _library = nil;
    MTL4CompilerTaskOptions* _options = nil;
};

}  // namespace ucr
