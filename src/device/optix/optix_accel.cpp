#include "device/optix/optix_accel.h"

#include "device/scene_tables.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <unordered_map>

namespace ucr::optix {
namespace {

// Builds one acceleration structure into out, which the caller compacts once it knows how small it
// gets (sizeAt receives that).
bool buildAccel(OptixDeviceContext context, const OptixAccelBuildOptions& options, const OptixBuildInput& input,
                Buffer& scratch, Buffer& out, CUdeviceptr sizeAt, OptixTraversableHandle* handle, std::string* why)
{
    OptixAccelBufferSizes sizes{};
    if (!optixOk(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes), "optixAccelComputeMemoryUsage",
                 why) ||
        !scratch.reserve(sizes.tempSizeInBytes, why) || !out.reserve(sizes.outputSizeInBytes, why))
        return false;
    OptixAccelEmitDesc emit{};
    emit.result = sizeAt;
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    return optixOk(optixAccelBuild(context, 0, &options, &input, 1, scratch.ptr(), sizes.tempSizeInBytes, out.ptr(),
                                   sizes.outputSizeInBytes, handle, sizeAt ? &emit : nullptr, sizeAt ? 1u : 0u),
                   "optixAccelBuild", why);
}

OptixAccelBuildOptions meshOptions(uint32_t keys)
{
    OptixAccelBuildOptions options{};
    options.buildFlags = kGeometryBuildFlags;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;
    if (keys > 1)
    {
        options.motionOptions.numKeys = static_cast<unsigned short>(keys);
        options.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        options.motionOptions.timeBegin = 0.0f;
        options.motionOptions.timeEnd = 1.0f;
    }
    return options;
}

// What OptiX builds the mesh's primitives from, and the build input saying so. The arrays the input
// points to live in here too.
struct MeshInput
{
    OptixBuildInput input{};
    std::vector<CUdeviceptr> vertexBuffers, widthBuffers;
    unsigned int flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
};

// Spheres and straight curves need vertices of their own, made here; the rest is read from the mesh.
bool describe(MeshGeometry& mesh, MeshInput* in, std::string* why)
{
    const MeshDesc& desc = *mesh.desc;
    const uint32_t keys = std::max(desc.keys, 1u);
    OptixBuildInput& input = in->input;
    if (!desc.isCurves())
    {
        const size_t vertices = desc.vertexCount();
        const CUdeviceptr positions = CUdeviceptr(uintptr_t(mesh.device(desc.positions.data())));
        for (uint32_t k = 0; k < keys; ++k)
            in->vertexBuffers.push_back(positions + CUdeviceptr(k * vertices * 3 * sizeof(float)));
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        OptixBuildInputTriangleArray& t = input.triangleArray;
        t.vertexBuffers = in->vertexBuffers.data();
        t.numVertices = unsigned(vertices);
        t.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        t.vertexStrideInBytes = 3 * sizeof(float);
        t.indexBuffer = CUdeviceptr(uintptr_t(mesh.device(desc.triangles.data())));
        t.numIndexTriplets = unsigned(desc.triangleCount());
        t.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        t.indexStrideInBytes = 3 * sizeof(uint32_t);
        t.flags = &in->flags;
        t.numSbtRecords = 1;
        mesh.hitGroup = kHitTriangles;
        return positions != 0 && t.indexBuffer != 0;
    }

    const size_t controls = desc.controls.size() / 4 / keys;
    const size_t segments = desc.segments.size();
    const uint32_t last = desc.segmentControls - 1;
    if (desc.spheres)
    {
        // Each stands between its first and last control point, as Embree's do.
        std::vector<float> spheres(keys * segments * 4);
        for (uint32_t k = 0; k < keys; ++k)
            for (size_t i = 0; i < segments; ++i)
            {
                const float* a = desc.controls.data() + (k * controls + desc.segments[i]) * 4;
                const float* b = a + last * 4;
                for (int c = 0; c < 4; ++c)
                    spheres[(k * segments + i) * 4 + c] = 0.5f * (a[c] + b[c]);
            }
        if (!mesh.vertices.upload(spheres, why))
            return false;
        for (uint32_t k = 0; k < keys; ++k)
        {
            in->vertexBuffers.push_back(mesh.vertices.ptr() + CUdeviceptr(k * segments * 4 * sizeof(float)));
            in->widthBuffers.push_back(in->vertexBuffers.back() + 3 * sizeof(float));
        }
        input.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
        OptixBuildInputSphereArray& s = input.sphereArray;
        s.vertexBuffers = in->vertexBuffers.data();
        s.vertexStrideInBytes = 4 * sizeof(float);
        s.numVertices = unsigned(segments);
        s.radiusBuffers = in->widthBuffers.data();
        s.radiusStrideInBytes = 4 * sizeof(float);
        s.singleRadius = 0;
        s.flags = &in->flags;
        s.numSbtRecords = 1;
        mesh.hitGroup = kHitSpheres;
        return true;
    }

    CUdeviceptr vertices = CUdeviceptr(uintptr_t(mesh.device(desc.controls.data())));
    CUdeviceptr indices = CUdeviceptr(uintptr_t(mesh.device(desc.segments.data())));
    size_t perKey = controls;
    if (last == 1)
    {
        // A straight segment as a Bezier one: its control points a third of the way apart, as the
        // kernels' surface makes them (kernel/integrator/path_trace.h), radii too.
        perKey = segments * 4;
        std::vector<float> beziers(keys * perKey * 4);
        std::vector<uint32_t> starts(segments);
        for (uint32_t k = 0; k < keys; ++k)
            for (size_t i = 0; i < segments; ++i)
            {
                const float* a = desc.controls.data() + (k * controls + desc.segments[i]) * 4;
                const float* b = a + 4;
                float* out = beziers.data() + (k * perKey + i * 4) * 4;
                for (int c = 0; c < 4; ++c)
                {
                    out[c] = a[c];
                    out[4 + c] = a[c] + (b[c] - a[c]) / 3.0f;
                    out[8 + c] = a[c] + (b[c] - a[c]) * (2.0f / 3.0f);
                    out[12 + c] = b[c];
                }
                starts[i] = uint32_t(i * 4);
            }
        const size_t vertexBytes = beziers.size() * sizeof(float);
        if (!mesh.vertices.reserve(vertexBytes + starts.size() * sizeof(uint32_t), why) ||
            !cudaOk(cuMemcpyHtoD(mesh.vertices.ptr(), beziers.data(), vertexBytes), "cuMemcpyHtoD", why) ||
            !cudaOk(cuMemcpyHtoD(mesh.vertices.ptr() + vertexBytes, starts.data(), starts.size() * sizeof(uint32_t)),
                    "cuMemcpyHtoD", why))
            return false;
        vertices = mesh.vertices.ptr();
        indices = mesh.vertices.ptr() + vertexBytes;
    }
    if (!vertices || !indices)
        return false;
    for (uint32_t k = 0; k < keys; ++k)
    {
        in->vertexBuffers.push_back(vertices + CUdeviceptr(k * perKey * 4 * sizeof(float)));
        in->widthBuffers.push_back(in->vertexBuffers.back() + 3 * sizeof(float));
    }
    input.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
    OptixBuildInputCurveArray& c = input.curveArray;
    c.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BEZIER;
    c.numPrimitives = unsigned(segments);
    c.vertexBuffers = in->vertexBuffers.data();
    c.numVertices = unsigned(perKey);
    c.vertexStrideInBytes = 4 * sizeof(float);
    c.widthBuffers = in->widthBuffers.data();
    c.widthStrideInBytes = 4 * sizeof(float);
    c.indexBuffer = indices;
    c.indexStrideInBytes = sizeof(uint32_t);
    c.flag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    c.endcapFlags = OPTIX_CURVE_ENDCAP_ON;
    mesh.hitGroup = kHitCurves;
    return true;
}

bool hasPrimitives(const MeshDesc& mesh)
{
    return mesh.isCurves() ? !mesh.segments.empty() && !mesh.controls.empty()
                           : mesh.triangleCount() > 0 && mesh.vertexCount() > 0;
}

}  // namespace

UcrMeshGpu MeshGeometry::record() const
{
    UcrMeshGpu gpu = meshRecord(*desc);
    gpu.positions = device(desc->positions.data());
    gpu.normals = device(desc->normals.data());
    gpu.triangles = device(desc->triangles.data());
    gpu.faceIds = device(desc->faceIds.data());
    gpu.primvars = primvars.as<const UcrPrimvarGpu>();
    gpu.segments = device(desc->segments.data());
    gpu.controls = device(desc->controls.data());
    return gpu;
}

bool Geometry::buildMeshes(OptixDeviceContext context, const SceneDesc& scene, std::string* why)
{
    std::unordered_map<const MeshDesc*, std::shared_ptr<MeshGeometry>> known;
    for (const auto& mesh : _meshes)
        known.emplace(mesh->desc.get(), mesh);

    // The new ones are built first, each with the size it compacts to written beside the others',
    // so that one read brings all of them back.
    std::vector<std::shared_ptr<MeshGeometry>> meshes(scene.meshes.size());
    std::vector<std::shared_ptr<MeshGeometry>> built;
    Buffer sizes;
    if (!sizes.reserve(scene.meshes.size() * sizeof(uint64_t) + sizeof(uint64_t), why))
        return false;
    for (size_t i = 0; i < scene.meshes.size(); ++i)
    {
        const auto found = known.find(scene.meshes[i].get());
        if (found != known.end())
        {
            meshes[i] = found->second;
            continue;
        }
        auto mesh = std::make_shared<MeshGeometry>();
        mesh->desc = scene.meshes[i];
        meshes[i] = mesh;
        const MeshDesc& desc = *mesh->desc;
        if (!mesh->block.upload(desc.block, desc.blockSize, why))
            return false;
        if (desc.frame)
        {
            for (const auto& other : _meshes)
                if (other->desc->frame == desc.frame)
                    mesh->frame = other->frame;
            if (!mesh->frame)
            {
                mesh->frame = std::make_shared<Buffer>();
                if (!mesh->frame->upload(desc.frame->block, desc.frame->blockSize, why))
                    return false;
            }
        }
        std::vector<UcrPrimvarGpu> primvars;
        for (const MeshDesc::Primvar& from : desc.primvars)
        {
            UcrPrimvarGpu pv{};
            pv.data = mesh->device(from.data.data());
            pv.name = from.name;
            pv.width = from.width;
            pv.interpolation = from.interpolation;
            primvars.push_back(pv);
        }
        if (!mesh->primvars.upload(primvars, why))
            return false;
        if (!hasPrimitives(desc))
            continue;
        MeshInput input;
        if (!describe(*mesh, &input, why))
        {
            if (why->empty())
                *why = "a mesh's arrays are not in its memory block";
            return false;
        }
        if (!buildAccel(context, meshOptions(desc.keys), input.input, _scratch, mesh->gas,
                        sizes.ptr() + built.size() * sizeof(uint64_t), &mesh->handle, why))
            return false;
        built.push_back(mesh);
    }
    if (!built.empty())
    {
        std::vector<uint64_t> compacted(built.size());
        if (!cudaOk(cuMemcpyDtoH(compacted.data(), sizes.ptr(), compacted.size() * sizeof(uint64_t)), "cuMemcpyDtoH",
                    why))
            return false;
        std::vector<Buffer> smaller(built.size());
        for (size_t i = 0; i < built.size(); ++i)
        {
            MeshGeometry& mesh = *built[i];
            if (compacted[i] == 0 || compacted[i] >= mesh.gas.bytes())
                continue;
            if (!smaller[i].reserve(size_t(compacted[i]), why) ||
                !optixOk(optixAccelCompact(context, 0, mesh.handle, smaller[i].ptr(), size_t(compacted[i]), &mesh.handle),
                         "optixAccelCompact", why))
                return false;
        }
        // The compactions read the first copies; those go once they are done.
        if (!cudaOk(cuCtxSynchronize(), "cuCtxSynchronize", why))
            return false;
        for (size_t i = 0; i < built.size(); ++i)
            if (smaller[i].ptr())
                built[i]->gas = std::move(smaller[i]);
    }
    _meshes = std::move(meshes);
    return true;
}

bool Geometry::buildInstances(OptixDeviceContext context, const SceneDesc& scene,
                              const std::vector<UcrInstanceGpu>& instances, std::string* why)
{
    // Link masks to OptiX's 8 bits of instance mask, where they fit.
    uint32_t used = 0;
    for (const UcrInstanceGpu& inst : instances)
        used |= inst.linkMask;
    std::fill(std::begin(linkVisibility), std::end(linkVisibility), uint8_t(0));
    int bits = 0;
    for (uint32_t rest = used; rest != 0u; rest &= rest - 1u)
        ++bits;
    linkAnyHit = bits > 8 ? 1u : 0u;
    if (!linkAnyHit)
    {
        uint32_t slot = 0;
        for (uint32_t bit = 0; bit < 32; ++bit)
            if ((used >> bit) & 1u)
                linkVisibility[bit] = uint8_t(1u << slot++);
    }
    const auto visibility = [&](uint32_t linkMask) {
        if (linkAnyHit)
            return linkMask != 0u ? 255u : 0u;
        uint32_t visible = 0;
        for (uint32_t bit = 0; bit < 32; ++bit)
            if ((linkMask >> bit) & 1u)
                visible |= linkVisibility[bit];
        return visible;
    };

    // Moving instances are motion transforms over their mesh, keys at even times of the shutter.
    std::vector<size_t> transformAt(instances.size(), SIZE_MAX);
    size_t transformBytes = 0;
    for (size_t i = 0; i < instances.size(); ++i)
        if (instances[i].motionKeys > 1 && _meshes[instances[i].mesh]->handle)
        {
            transformAt[i] = transformBytes;
            const size_t bytes =
                sizeof(OptixMatrixMotionTransform) + (instances[i].motionKeys - 2) * 12 * sizeof(float);
            transformBytes += (bytes + OPTIX_TRANSFORM_BYTE_ALIGNMENT - 1) / OPTIX_TRANSFORM_BYTE_ALIGNMENT *
                              OPTIX_TRANSFORM_BYTE_ALIGNMENT;
        }
    std::vector<unsigned char> transforms(transformBytes);
    for (size_t i = 0; i < instances.size(); ++i)
    {
        if (transformAt[i] == SIZE_MAX)
            continue;
        const UcrInstanceGpu& inst = instances[i];
        auto* t = reinterpret_cast<OptixMatrixMotionTransform*>(transforms.data() + transformAt[i]);
        t->child = _meshes[inst.mesh]->handle;
        t->motionOptions.numKeys = static_cast<unsigned short>(inst.motionKeys);
        t->motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        t->motionOptions.timeBegin = 0.0f;
        t->motionOptions.timeEnd = 1.0f;
        // SceneDesc::motion has each key as Embree reads it, a 3x4 matrix column by column; OptiX's
        // is row by row.
        float* keys = &t->transform[0][0];
        for (uint32_t k = 0; k < inst.motionKeys; ++k)
        {
            const float* from = scene.motion.data() + (inst.motionOffset + k) * 12;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c)
                    keys[k * 12 + r * 4 + c] = from[c * 3 + r];
        }
    }
    if (!_transforms.upload(transforms, why))
        return false;

    std::vector<OptixInstance> placed, solid;
    placed.reserve(instances.size());
    for (size_t i = 0; i < instances.size(); ++i)
    {
        const UcrInstanceGpu& inst = instances[i];
        const MeshGeometry& mesh = *_meshes[inst.mesh];
        if (!mesh.handle)
            continue;
        OptixInstance out{};
        out.instanceId = unsigned(i);
        out.sbtOffset = mesh.hitGroup;
        out.visibilityMask = visibility(inst.linkMask);
        out.flags = OPTIX_INSTANCE_FLAG_NONE;
        if (transformAt[i] != SIZE_MAX)
        {
            out.transform[0] = out.transform[5] = out.transform[10] = 1.0f;
            if (!optixOk(optixConvertPointerToTraversableHandle(context, _transforms.ptr() + transformAt[i],
                                                                OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM,
                                                                &out.traversableHandle),
                         "optixConvertPointerToTraversableHandle", why))
                return false;
        }
        else
        {
            std::memcpy(out.transform, inst.objectToWorld, sizeof(out.transform));
            out.traversableHandle = mesh.handle;
        }
        placed.push_back(out);
        if (isSolid(*mesh.desc, scene.materials, inst.material))
            solid.push_back(out);
    }

    _handle = _solidHandle = 0;
    if (solid.empty())
    {
        _solidInstances.release();
        _solidIas.release();
    }
    else
    {
        if (!_solidInstances.upload(solid, why))
            return false;
        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        input.instanceArray.instances = _solidInstances.ptr();
        input.instanceArray.numInstances = unsigned(solid.size());
        OptixAccelBuildOptions options{};
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        options.operation = OPTIX_BUILD_OPERATION_BUILD;
        if (!buildAccel(context, options, input, _scratch, _solidIas, 0, &_solidHandle, why))
            return false;
    }
    if (placed.empty())
    {
        _instances.release();
        _ias.release();
        return true;
    }
    if (!_instances.upload(placed, why))
        return false;
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances = _instances.ptr();
    input.instanceArray.numInstances = unsigned(placed.size());
    OptixAccelBuildOptions options{};
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    options.operation = OPTIX_BUILD_OPERATION_BUILD;
    return buildAccel(context, options, input, _scratch, _ias, 0, &_handle, why);
}

bool Geometry::build(OptixDeviceContext context, const SceneDesc& scene, const std::vector<UcrInstanceGpu>& instances,
                     std::string* why)
{
    if (!buildMeshes(context, scene, why) || !buildInstances(context, scene, instances, why))
        return false;
    // Builds read their inputs while they run; the scratch memory is the next one's.
    return cudaOk(cuCtxSynchronize(), "cuCtxSynchronize", why);
}

void Geometry::clear()
{
    _meshes.clear();
    _instances.release();
    _transforms.release();
    _ias.release();
    _solidInstances.release();
    _solidIas.release();
    _scratch.release();
    _handle = _solidHandle = 0;
}

size_t Geometry::bytes() const
{
    size_t bytes = _instances.bytes() + _transforms.bytes() + _ias.bytes() + _solidInstances.bytes() + _solidIas.bytes();
    for (const auto& mesh : _meshes)
        bytes += mesh->block.bytes() + (mesh->frame ? mesh->frame->bytes() : 0) + mesh->primvars.bytes() + mesh->vertices.bytes() + mesh->gas.bytes();
    return bytes;
}

}  // namespace ucr::optix
