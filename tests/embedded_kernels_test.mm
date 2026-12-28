// The Metal kernels as the library embeds them where it is built without the Metal toolchain
// (UCR_METAL_KERNELS=SOURCE, as the packages are): one string made by cmake/embed_kernel.py, which
// Metal compiles at start-up. Where it does not compile, the renderer falls back to the CPU, so this
// compiles it as MetalDevice::loadKernels does, but by the device: that takes no Metal 4 GPU, which
// hosted CI runners lack.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>

#include "ucr_metal_kernel_source.h"

int main()
{
    @autoreleasepool
    {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device)
        {
            std::printf("FAIL: no Metal device to compile with\n");
            return 1;
        }
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeFast;
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(ucrMetalKernelSource) options:options error:&error];
        if (!library)
        {
            std::printf("FAIL: the embedded kernels do not compile: %s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        std::printf("%lu functions compiled on %s\n", static_cast<unsigned long>(library.functionNames.count),
                    device.name.UTF8String);
        return library.functionNames.count > 0 ? 0 : 1;
    }
}
