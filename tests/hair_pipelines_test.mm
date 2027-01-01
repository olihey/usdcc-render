// Scenes with hair get their own kernels (docs/ARCHITECTURE.md §6) and do not stay on the generic one.
// Apple's compiler (macOS 27.3) crashed on one in six of them, by where the path tracer let rays through the
// back wall of a strand (ucr_shade_hit); those scenes stayed on the generic one. Which ones crash changes with
// any edit of the kernels, so these are some that did, of every kind of frame.
#include "device/metal/pipelines.h"

#include <cstdio>

int main(int argc, char** argv)
{
    @autoreleasepool
    {
        if (argc != 2)
            return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (@available(macOS 26.0, *))
        {
            if (device && [device supportsFamily:MTLGPUFamilyMetal4])
            {
                NSError* error = nil;
                id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
                id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
                ucr::PipelineCache cache;
                if (!library || !compiler || !cache.init(device, compiler, library, nil))
                {
                    std::printf("FAIL no library or compiler: %s\n", error.localizedDescription.UTF8String);
                    return 1;
                }
                // Alone first: a crash takes down whatever else is being compiled.
                while (cache.pending() > 0)
                    [NSThread sleepForTimeInterval:0.05];
                const uint64_t scene = UCR_FEATURE_HAIR | UCR_FEATURE_CURVES | UCR_FEATURE_LOCAL_LIGHTS | 0x2200000u |
                                       UCR_FEATURE_LIGHT_CHOICE | UCR_FEATURE_FEW_EMITTERS;  // rect lights and a dome
                const uint64_t lens = UCR_FEATURE_LENS, metal = UCR_FEATURE_METALLIC;
                const struct
                {
                    const char* name;
                    ucr::PathTraceUses uses;
                } variants[] = {
                    {"denoised, with metal", {scene | lens | metal | UCR_FEATURE_AOVS, 0x88u}},
                    {"denoised, with linked lights", {scene | lens | UCR_FEATURE_LIGHT_LINKS | UCR_FEATURE_AOVS, 0x80u}},
                    {"denoised, with volumes", {scene | UCR_FEATURE_VOLUMES | UCR_FEATURE_AOVS, 0x80u}},
                    {"interactive", {scene | lens | metal | UCR_FEATURE_INTERACTIVE, 0x88u}},
                    {"with emitters", {scene | lens | metal | UCR_FEATURE_EMITTERS, 0x88u}},
                    {"with volumes", {scene | lens | metal | UCR_FEATURE_VOLUMES, 0x88u}},
                    {"moving, denoised", {scene | lens | UCR_FEATURE_MOTION | UCR_FEATURE_AOVS, 0x80u}},
                    {"moving, denoised, with glass",
                     {scene | metal | UCR_FEATURE_TRANSLUCENCY | UCR_FEATURE_MOTION | UCR_FEATURE_AOVS, 0x8480u}},
                    {"guided, with glass and volumes",
                     {scene | lens | metal | UCR_FEATURE_TRANSLUCENCY | UCR_FEATURE_LIGHT_LINKS | UCR_FEATURE_VOLUMES |
                          UCR_FEATURE_GUIDING,
                      0x8480u}},
                };
                int failures = 0;
                for (const auto& variant : variants)
                {
                    const bool ok = cache.pathTrace(variant.uses, 0u, true) != nil;
                    std::printf("%s %s\n", ok ? "ok  " : "FAIL", variant.name);
                    failures += ok ? 0 : 1;
                }
                return failures ? 1 : 0;
            }
        }
        std::printf("skipped: no Metal 4 device\n");
        return 77;
    }
}
