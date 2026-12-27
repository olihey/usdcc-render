#include "device/metal/pipelines.h"

#include <condition_variable>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ucr {
namespace {

// Features a variant must have exactly as asked for: they change what the kernel writes or is bound
// to, not only which scenes it can render.
constexpr uint32_t kModeFeatures =
    UCR_FEATURE_GUIDING | UCR_FEATURE_INTERACTIVE | UCR_FEATURE_AOVS | UCR_FEATURE_MOTION | UCR_FEATURE_REUSE |
    UCR_FEATURE_CACHE | UCR_FEATURE_SHADOW_GROUPS;

NSArray<NSString*>* plainKernels()
{
    return @[
        @"ucr_guide_clear_kernel", @"ucr_guide_build_kernel", @"ucr_adaptive_error_kernel",
        @"ucr_adaptive_stop_kernel", @"ucr_present_kernel", @"ucr_blend_kernel", @"ucr_reweight_kernel",
        @"ucr_cache_gradient_kernel", @"ucr_cache_update_kernel", @"ucr_survivor_grid_kernel"
    ];
}

// ucr_ablate_fc of kernel/util/bench.h.
constexpr NSUInteger kAblateConstant = 32;
static_assert(UCR_FEATURE_COUNT <= kAblateConstant, "the feature bits are the constants before it");

uint64_t variantKey(uint32_t features, uint32_t ablate)
{
    return uint64_t(ablate) << 32 | features;
}

API_AVAILABLE(macos(26.0))
MTL4ComputePipelineDescriptor* pathTraceDescriptor(id<MTLLibrary> library, uint32_t features, uint32_t ablate = 0)
{
    MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
    function.name = @"ucr_path_trace_kernel";
    function.library = library;
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    for (NSUInteger bit = 0; bit < UCR_FEATURE_COUNT; ++bit)
    {
        const bool on = (features >> bit) & 1u;
        [constants setConstantValue:&on type:MTLDataTypeBool atIndex:bit];
    }
    // Left undefined otherwise, so that the variants of a render that is no benchmark are the
    // ones they were (and the archive's).
    if (ablate != 0u)
        [constants setConstantValue:&ablate type:MTLDataTypeUInt atIndex:kAblateConstant];
    MTL4SpecializedFunctionDescriptor* specialized = [MTL4SpecializedFunctionDescriptor new];
    specialized.functionDescriptor = function;
    specialized.constantValues = constants;
    MTL4ComputePipelineDescriptor* descriptor = [MTL4ComputePipelineDescriptor new];
    descriptor.computeFunctionDescriptor = specialized;
    return descriptor;
}

API_AVAILABLE(macos(26.0))
MTL4ComputePipelineDescriptor* plainDescriptor(id<MTLLibrary> library, NSString* name)
{
    MTL4LibraryFunctionDescriptor* function = [MTL4LibraryFunctionDescriptor new];
    function.name = name;
    function.library = library;
    MTL4ComputePipelineDescriptor* descriptor = [MTL4ComputePipelineDescriptor new];
    descriptor.computeFunctionDescriptor = function;
    return descriptor;
}

}  // namespace

struct PipelineCache::State
{
    struct Entry
    {
        bool done = false;
        id<MTLComputePipelineState> pipeline = nil;  // nil when done: it failed
    };
    std::mutex mutex;
    std::condition_variable changed;
    std::unordered_map<uint64_t, Entry> pathTrace;  // by variantKey
    std::unordered_map<std::string, Entry> plain;
};

bool PipelineCache::init(id<MTLDevice>, id<MTL4Compiler> compiler, id<MTLLibrary> library,
                         id<MTL4Archive> archive)
{
    _state = std::make_shared<State>();
    _compiler = compiler;
    _library = library;
    _options = [MTL4CompilerTaskOptions new];
    if (archive)
        _options.lookupArchives = @[archive];
    // Ready before a scene asks for them, so that none is waited for mid-image.
    requestPathTrace(UCR_FEATURE_GENERIC);
    for (NSString* name in plainKernels())
        requestPlain(name);
    return _compiler && _library;
}

void PipelineCache::requestPathTrace(uint32_t features, uint32_t ablate)
{
    const uint64_t key = variantKey(features, ablate);
    {
        std::lock_guard<std::mutex> lock(_state->mutex);
        if (!_state->pathTrace.emplace(key, State::Entry{}).second)
            return;
    }
    std::shared_ptr<State> state = _state;
    [_compiler newComputePipelineStateWithDescriptor:pathTraceDescriptor(_library, features, ablate)
                                 compilerTaskOptions:_options
                                   completionHandler:^(id<MTLComputePipelineState> pipeline, NSError* error) {
                                       if (!pipeline)
                                           NSLog(@"usdcc-render: path tracer for features 0x%x: %@", features,
                                                 error.localizedDescription);
                                       std::lock_guard<std::mutex> lock(state->mutex);
                                       state->pathTrace[key] = {true, pipeline};
                                       state->changed.notify_all();
                                   }];
}

void PipelineCache::requestPlain(NSString* name)
{
    const std::string key = name.UTF8String;
    {
        std::lock_guard<std::mutex> lock(_state->mutex);
        if (!_state->plain.emplace(key, State::Entry{}).second)
            return;
    }
    std::shared_ptr<State> state = _state;
    [_compiler newComputePipelineStateWithDescriptor:plainDescriptor(_library, name)
                                 compilerTaskOptions:_options
                                   completionHandler:^(id<MTLComputePipelineState> pipeline, NSError* error) {
                                       if (!pipeline)
                                           NSLog(@"usdcc-render: %@: %@", name, error.localizedDescription);
                                       std::lock_guard<std::mutex> lock(state->mutex);
                                       state->plain[key] = {true, pipeline};
                                       state->changed.notify_all();
                                   }];
}

id<MTLComputePipelineState> PipelineCache::pathTrace(uint32_t features, uint32_t ablate, bool exact, uint32_t* used)
{
    const uint32_t mode = features & kModeFeatures;
    if (used)
        *used = features;
    if (exact || ablate != 0u)
    {
        // A benchmark's: the one variant, however long it takes to compile.
        requestPathTrace(features, ablate);
        const uint64_t key = variantKey(features, ablate);
        std::unique_lock<std::mutex> lock(_state->mutex);
        _state->changed.wait(lock, [&] { return _state->pathTrace[key].done; });
        return _state->pathTrace[key].pipeline;
    }
    requestPathTrace(features);
    requestPathTrace(UCR_FEATURE_GENERIC | mode);
    std::unique_lock<std::mutex> lock(_state->mutex);
    for (;;)
    {
        id<MTLComputePipelineState> best = nil;
        int bestCount = 0;
        bool pending = false;
        for (const auto& [key, entry] : _state->pathTrace)
        {
            const uint32_t have = uint32_t(key);
            if (key >> 32 != 0u || (have & features) != features || (have & kModeFeatures) != mode)
                continue;
            pending = pending || !entry.done;
            const int count = __builtin_popcount(have);
            if (entry.pipeline && (!best || count < bestCount))
            {
                best = entry.pipeline;
                bestCount = count;
                if (used)
                    *used = have;
            }
        }
        if (best || !pending)
            return best;
        _state->changed.wait(lock);
    }
}

id<MTLComputePipelineState> PipelineCache::pathTraceIfReady(uint32_t features, uint32_t ablate)
{
    requestPathTrace(features, ablate);
    std::lock_guard<std::mutex> lock(_state->mutex);
    return _state->pathTrace[variantKey(features, ablate)].pipeline;
}

id<MTLComputePipelineState> PipelineCache::plain(NSString* name)
{
    requestPlain(name);
    const std::string key = name.UTF8String;
    std::unique_lock<std::mutex> lock(_state->mutex);
    _state->changed.wait(lock, [&] { return _state->plain[key].done; });
    return _state->plain[key].pipeline;
}

int PipelineCache::pending() const
{
    std::lock_guard<std::mutex> lock(_state->mutex);
    int count = 0;
    for (const auto& entry : _state->pathTrace)
        count += entry.second.done ? 0 : 1;
    for (const auto& entry : _state->plain)
        count += entry.second.done ? 0 : 1;
    return count;
}

bool PipelineCache::compileForArchive(id<MTL4Compiler> compiler, id<MTLLibrary> library)
{
    NSMutableArray<MTL4ComputePipelineDescriptor*>* descriptors = [NSMutableArray new];
    for (uint32_t mode : {0u, UCR_FEATURE_GUIDING, UCR_FEATURE_INTERACTIVE,
                          UCR_FEATURE_INTERACTIVE | UCR_FEATURE_REUSE, UCR_FEATURE_AOVS, UCR_FEATURE_MOTION,
                          UCR_FEATURE_AOVS | UCR_FEATURE_MOTION, UCR_FEATURE_AOVS | UCR_FEATURE_GUIDING})
        [descriptors addObject:pathTraceDescriptor(library, UCR_FEATURE_GENERIC | mode)];
    for (NSString* name in plainKernels())
        [descriptors addObject:plainDescriptor(library, name)];
    for (MTL4ComputePipelineDescriptor* descriptor in descriptors)
    {
        NSError* error = nil;
        if (![compiler newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:nil error:&error])
        {
            NSLog(@"usdcc-render: %@", error.localizedDescription);
            return false;
        }
    }
    return true;
}

}  // namespace ucr
