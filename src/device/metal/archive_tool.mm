// Run by the build: ucr_archive_tool <ucr_kernels.metallib> <out.mtl4archive> compiles the
// generic pipelines for this machine's GPU into a binary archive, so the first image of a
// fresh install waits for no compile. Other GPUs and macOS versions miss it and compile in the
// background instead. Writes an empty file, and succeeds, where there is no Metal 4 device.
#include "device/metal/pipelines.h"

#include <cstdio>

int main(int argc, char** argv)
{
    @autoreleasepool
    {
        if (argc != 3)
            return 2;
        NSURL* output = [NSURL fileURLWithPath:@(argv[2])];
        [NSFileManager.defaultManager removeItemAtURL:output error:nil];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        bool ok = false;
        if (@available(macOS 26.0, *))
        {
            if (device && [device supportsFamily:MTLGPUFamilyMetal4])
            {
                MTL4PipelineDataSetSerializerDescriptor* capture = [MTL4PipelineDataSetSerializerDescriptor new];
                capture.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
                id<MTL4PipelineDataSetSerializer> serializer =
                    [device newPipelineDataSetSerializerWithDescriptor:capture];
                MTL4CompilerDescriptor* descriptor = [MTL4CompilerDescriptor new];
                descriptor.pipelineDataSetSerializer = serializer;
                id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:descriptor error:&error];
                id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
                ok = compiler && library && ucr::PipelineCache::compileForArchive(compiler, library) &&
                     [serializer serializeAsArchiveAndFlushToURL:output error:&error];
            }
        }
        if (!ok)
        {
            std::fprintf(stderr, "no pipeline archive (%s); pipelines will be compiled on first use\n",
                         error ? error.localizedDescription.UTF8String : "no Metal 4 device");
            [NSData.data writeToURL:output atomically:YES];
        }
        return 0;
    }
}
