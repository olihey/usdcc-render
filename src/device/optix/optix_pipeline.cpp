#include "device/optix/launch.h"
#include "device/optix/optix_pipeline.h"

#include "device/optix/optix_accel.h"

#include <optix_stack_size.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ucr::optix {
namespace {

constexpr const char* kRayGeneration[kProgramCount] = {
    "__raygen__ucr_film_pixel",      "__raygen__ucr_guide_clear",    "__raygen__ucr_guide_build",
    "__raygen__ucr_reweight",        "__raygen__ucr_adaptive_error", "__raygen__ucr_adaptive_stop",
    "__raygen__ucr_blend",           "__raygen__ucr_film_resolve",   "__raygen__ucr_interactive",
    "__raygen__ucr_pad",             "__raygen__ucr_present",        "__raygen__ucr_cache_gradient",
    "__raygen__ucr_cache_update",
};

// What a call wrote to its log, after what went wrong.
bool withLog(bool ok, const char* log, size_t size, std::string* why)
{
    if (!ok && size > 1 && log[0] != '\0')
        *why += std::string(": ") + std::string(log, strnlen(log, size));
    return ok;
}

}  // namespace

Pipeline::~Pipeline()
{
    if (_pipeline)
        optixPipelineDestroy(_pipeline);
    for (OptixProgramGroup group : _groups)
        if (group)
            optixProgramGroupDestroy(group);
    for (OptixModule module : {_module, _curves, _spheres})
        if (module)
            optixModuleDestroy(module);
}

bool Pipeline::create(OptixDeviceContext context, const std::vector<char>& kernels, bool moving, bool curves,
                      bool interactive, std::string* why, const uint64_t* features)
{
    OptixModuleCompileOptions moduleOptions{};
    moduleOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_DEFAULT;
    // The built-in modules read no launch parameters: theirs are compiled without the bound value.
    const OptixModuleCompileOptions builtinOptions = moduleOptions;
    OptixModuleCompileBoundValueEntry bound{};
    if (features)
    {
        bound.pipelineParamOffsetInBytes = offsetof(UcrOptixLaunch, features);
        bound.sizeInBytes = sizeof(UcrOptixLaunch::features);
        bound.boundValuePtr = features;
        bound.annotation = "the features of the scene and the frame";
        moduleOptions.boundValues = &bound;
        moduleOptions.numBoundValues = 1;
    }

    OptixPipelineCompileOptions pipelineOptions{};
    pipelineOptions.usesMotionBlur = moving ? 1 : 0;
    // Instances over meshes; a moving instance is a motion transform between the two.
    pipelineOptions.traversableGraphFlags =
        moving ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pipelineOptions.numPayloadValues = 1;  // a ray's link mask, for the any-hit program
    pipelineOptions.numAttributeValues = 2;
    pipelineOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineOptions.pipelineLaunchParamsVariableName = "ucr_launch";
    pipelineOptions.pipelineLaunchParamsSizeInBytes = sizeof(UcrOptixLaunch);
    pipelineOptions.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    if (curves)
        pipelineOptions.usesPrimitiveTypeFlags |=
            OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BEZIER | OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;

    char log[4096];
    size_t logSize = sizeof(log);
    if (!withLog(optixOk(optixModuleCreate(context, &moduleOptions, &pipelineOptions, kernels.data(), kernels.size(),
                                           log, &logSize, &_module),
                         "optixModuleCreate", why),
                 log, logSize, why))
        return false;

    OptixBuiltinISOptions beziers{};
    beziers.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER;
    beziers.usesMotionBlur = moving ? 1 : 0;
    beziers.buildFlags = kGeometryBuildFlags;
    beziers.curveEndcapFlags = OPTIX_CURVE_ENDCAP_ON;
    OptixBuiltinISOptions spheres{};
    spheres.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE;
    spheres.usesMotionBlur = moving ? 1 : 0;
    spheres.buildFlags = kGeometryBuildFlags;
    if (curves && (!optixOk(optixBuiltinISModuleGet(context, &builtinOptions, &pipelineOptions, &beziers, &_curves),
                            "optixBuiltinISModuleGet", why) ||
                   !optixOk(optixBuiltinISModuleGet(context, &builtinOptions, &pipelineOptions, &spheres, &_spheres),
                            "optixBuiltinISModuleGet", why)))
        return false;

    // Ray generation programs, the miss program, then the hit groups in HitGroup's order.
    std::vector<OptixProgramGroupDesc> descs;
    std::vector<Program> programs;
    for (uint32_t p = 0; p < kProgramCount; ++p)
        if ((p >= kFirstInteractive) == interactive)
        {
            OptixProgramGroupDesc desc{};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
            desc.raygen.module = _module;
            desc.raygen.entryFunctionName = kRayGeneration[p];
            descs.push_back(desc);
            programs.push_back(Program(p));
        }
    const size_t raygens = programs.size();
    {
        OptixProgramGroupDesc desc{};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        desc.miss.module = _module;
        desc.miss.entryFunctionName = "__miss__ucr_none";
        descs.push_back(desc);
    }
    const uint32_t hitGroups = curves ? uint32_t(kHitGroupCount) : 1u;
    for (uint32_t group = 0; group < hitGroups; ++group)
    {
        OptixProgramGroupDesc desc{};
        desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        desc.hitgroup.moduleAH = _module;
        desc.hitgroup.entryFunctionNameAH = "__anyhit__ucr_link";
        desc.hitgroup.moduleIS = group == kHitCurves ? _curves : group == kHitSpheres ? _spheres : nullptr;
        descs.push_back(desc);
    }
    static_assert(kHitTriangles == 0 && kHitCurves == 1 && kHitSpheres == 2, "hit groups as made above");
    OptixProgramGroupOptions groupOptions{};
    _groups.assign(descs.size(), nullptr);
    logSize = sizeof(log);
    if (!withLog(optixOk(optixProgramGroupCreate(context, descs.data(), unsigned(descs.size()), &groupOptions, log,
                                                 &logSize, _groups.data()),
                         "optixProgramGroupCreate", why),
                 log, logSize, why))
        return false;

    OptixPipelineLinkOptions link{};
    link.maxTraceDepth = 1;
    logSize = sizeof(log);
    if (!withLog(optixOk(optixPipelineCreate(context, &pipelineOptions, &link, _groups.data(), unsigned(_groups.size()),
                                             log, &logSize, &_pipeline),
                         "optixPipelineCreate", why),
                 log, logSize, why))
        return false;

    OptixStackSizes sizes{};
    for (OptixProgramGroup group : _groups)
        if (!optixOk(optixUtilAccumulateStackSizes(group, &sizes, _pipeline), "optixUtilAccumulateStackSizes", why))
            return false;
    // What a thread carries across each trace (docs/PERFORMANCE_PLAN.md, phase 1).
    if (const char* verbose = std::getenv("UCR_VERBOSE"); verbose && *verbose && std::strcmp(verbose, "0") != 0)
        std::fprintf(stderr, "usdcc-render: OptiX ray generation carries %u bytes across a trace\n", sizes.cssRG);
    unsigned int fromTraversal = 0, fromState = 0, continuation = 0;
    if (!optixOk(optixUtilComputeStackSizes(&sizes, 1, 0, 0, &fromTraversal, &fromState, &continuation),
                 "optixUtilComputeStackSizes", why) ||
        !optixOk(optixPipelineSetStackSize(_pipeline, fromTraversal, fromState, continuation, moving ? 3u : 2u),
                 "optixPipelineSetStackSize", why))
        return false;

    // Records with a header and nothing else: the programs read everything from the launch.
    constexpr size_t kRecord = OPTIX_SBT_RECORD_HEADER_SIZE;
    static_assert(kRecord % OPTIX_SBT_RECORD_ALIGNMENT == 0, "records follow each other");
    std::vector<unsigned char> records(_groups.size() * kRecord);
    for (size_t i = 0; i < _groups.size(); ++i)
        if (!optixOk(optixSbtRecordPackHeader(_groups[i], records.data() + i * kRecord), "optixSbtRecordPackHeader",
                     why))
            return false;
    if (!_records.upload(records, why))
        return false;
    const CUdeviceptr base = _records.ptr();
    for (size_t i = 0; i < raygens; ++i)
    {
        _has[programs[i]] = true;
        OptixShaderBindingTable& sbt = _sbt[programs[i]];
        sbt.raygenRecord = base + i * kRecord;
        sbt.missRecordBase = base + raygens * kRecord;
        sbt.missRecordStrideInBytes = unsigned(kRecord);
        sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = base + (raygens + 1) * kRecord;
        sbt.hitgroupRecordStrideInBytes = unsigned(kRecord);
        sbt.hitgroupRecordCount = hitGroups;
    }
    return true;
}

bool Pipeline::launch(Program program, CUdeviceptr params, size_t bytes, unsigned width, unsigned height,
                      std::string* why, unsigned depth) const
{
    if (width == 0 || height == 0)
        return true;
    if (!_has[program])
    {
        *why = std::string(kRayGeneration[program]) + " is not in this pipeline";
        return false;
    }
    return optixOk(optixLaunch(_pipeline, 0, params, bytes, &_sbt[program], width, height, depth), "optixLaunch", why);
}

}  // namespace ucr::optix
