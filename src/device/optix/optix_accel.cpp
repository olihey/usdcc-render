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

// A box in world space.
struct Box
{
    double lo[3] = {1e300, 1e300, 1e300};
    double hi[3] = {-1e300, -1e300, -1e300};
    bool empty() const { return lo[0] > hi[0]; }
    void add(const double p[3])
    {
        for (int c = 0; c < 3; ++c)
        {
            lo[c] = std::min(lo[c], p[c]);
            hi[c] = std::max(hi[c], p[c]);
        }
    }
    void add(const Box& b)
    {
        if (!b.empty())
        {
            add(b.lo);
            add(b.hi);
        }
    }
};

// Where an instance of points or curves can be while the shutter is open.
Box worldBounds(const MeshDesc& desc, const UcrInstanceGpu& inst, const std::vector<float>& motion)
{
    Box object;
    float radius = 0.0f;
    for (size_t i = 0; i + 3 < desc.controls.size(); i += 4)
    {
        const double p[3] = {desc.controls[i], desc.controls[i + 1], desc.controls[i + 2]};
        object.add(p);
        radius = std::max(radius, desc.controls[i + 3]);
    }
    Box world;
    if (object.empty())
        return world;
    for (int c = 0; c < 3; ++c)
    {
        object.lo[c] -= radius;
        object.hi[c] += radius;
    }
    // A key's 3x4 matrix, row by row as UcrInstanceGpu has it.
    const auto place = [&](const float* rows) {
        for (int corner = 0; corner < 8; ++corner)
        {
            const double p[3] = {(corner & 1) ? object.hi[0] : object.lo[0], (corner & 2) ? object.hi[1] : object.lo[1],
                                 (corner & 4) ? object.hi[2] : object.lo[2]};
            double q[3];
            for (int r = 0; r < 3; ++r)
                q[r] = rows[r * 4] * p[0] + rows[r * 4 + 1] * p[1] + rows[r * 4 + 2] * p[2] + rows[r * 4 + 3];
            world.add(q);
        }
    };
    if (inst.motionKeys > 1)
        for (uint32_t k = 0; k < inst.motionKeys; ++k)
        {
            // SceneDesc::motion has each key column by column.
            const float* from = motion.data() + (inst.motionOffset + k) * 12;
            float rows[12];
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 4; ++col)
                    rows[r * 4 + col] = from[col * 3 + r];
            place(rows);
        }
    else
        place(inst.objectToWorld);
    return world;
}

// The longest way through one of the mesh's spheres or strands (curves, their segments joined),
// in object space, at any of its keys: a ray that starts inside one leaves it before this far.
float longestWayThrough(const MeshDesc& desc)
{
    const uint32_t keys = std::max(desc.keys, 1u);
    const size_t controls = desc.controls.size() / 4 / keys;
    const uint32_t last = desc.segmentControls - 1;
    double longest = 0.0;
    Box strand;
    float radius = 0.0f;
    const auto finish = [&] {
        if (strand.empty())
            return;
        double d = 0.0;
        for (int c = 0; c < 3; ++c)
            d += (strand.hi[c] - strand.lo[c] + 2.0 * radius) * (strand.hi[c] - strand.lo[c] + 2.0 * radius);
        longest = std::max(longest, std::sqrt(d));
        strand = Box();
        radius = 0.0f;
    };
    for (size_t i = 0; i < desc.segments.size(); ++i)
    {
        // A strand goes on where a segment starts at the control point the one before ends at.
        if (desc.spheres || i == 0 || desc.segments[i] != desc.segments[i - 1] + last)
            finish();
        for (uint32_t k = 0; k < keys; ++k)
            for (uint32_t j = 0; j <= last; ++j)
            {
                const float* p = desc.controls.data() + (k * controls + desc.segments[i] + j) * 4;
                const double q[3] = {p[0], p[1], p[2]};
                strand.add(q);
                radius = std::max(radius, p[3]);
            }
    }
    finish();
    return float(longest);
}

// How much an instance makes things longer at most: the Frobenius norm of its matrices' 3x3.
float stretch(const UcrInstanceGpu& inst, const std::vector<float>& motion)
{
    double most = 0.0;
    const auto of = [&](const float* m, int r0, int r1, int r2) {
        double s = 0.0;
        for (int i : {r0, r1, r2})
            for (int j = 0; j < 3; ++j)
                s += double(m[i + j]) * m[i + j];
        most = std::max(most, std::sqrt(s));
    };
    if (inst.motionKeys > 1)
        for (uint32_t k = 0; k < inst.motionKeys; ++k)
            of(motion.data() + (inst.motionOffset + k) * 12, 0, 3, 6);  // column by column: the 3x3 first
    else
        of(inst.objectToWorld, 0, 4, 8);
    return float(most);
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
    Box solidBox;
    std::unordered_map<const MeshDesc*, float> reach;
    solidReach = 0.0f;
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
        const bool hair = inst.material < scene.materials.size() &&
                          (scene.materials[inst.material].flags & UCR_MATERIAL_HAIR) != 0u;
        if (mesh.hitGroup != kHitTriangles && !hair)
        {
            solid.push_back(out);
            solidBox.add(worldBounds(*mesh.desc, inst, scene.motion));
            auto known = reach.find(mesh.desc.get());
            if (known == reach.end())
                known = reach.emplace(mesh.desc.get(), longestWayThrough(*mesh.desc)).first;
            solidReach = std::max(solidReach, known->second * stretch(inst, scene.motion));
        }
    }

    _handle = _solidHandle = 0;
    std::fill(std::begin(solidBounds), std::end(solidBounds), 0.0f);
    if (solid.empty())
    {
        _solidInstances.release();
        _solidIas.release();
    }
    else
    {
        double size = 0.0, far = 1.0;
        for (int c = 0; c < 3; ++c)
        {
            solidBounds[c] = float(0.5 * (solidBox.lo[c] + solidBox.hi[c]));
            size += (solidBox.hi[c] - solidBox.lo[c]) * (solidBox.hi[c] - solidBox.lo[c]);
            far = std::max(far, std::max(std::fabs(solidBox.lo[c]), std::fabs(solidBox.hi[c])));
        }
        // Rays start their search a little beyond it, where nothing inside is.
        solidBounds[3] = float(0.5 * std::sqrt(size) * 1.001 + 1e-4 * far);
        solidReach = solidReach * 1.001f + float(1e-4 * far);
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
        bytes += mesh->block.bytes() + mesh->primvars.bytes() + mesh->vertices.bytes() + mesh->gas.bytes();
    return bytes;
}

}  // namespace ucr::optix
