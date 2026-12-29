// The scene's geometry on the GPU: each mesh's memory as the kernels read it and its acceleration
// structure, kept while the scene has the mesh, and the instances over them. The shapes are those
// Embree traces on the CPU (device/cpu/embree_scene.cpp), as far as OptiX has them:
//  - triangles as they are;
//  - points as spheres between a segment's first and last control point;
//  - Bezier curves as round cubic Beziers with flat caps, which close their ends as Embree's discs do;
//  - straight curves as round cubic Beziers too, their control points a third of the way apart,
//    so they end in flat caps like Embree's cones (OptiX's own straight curves are capsules).
// Embree's points and curves are solid: a ray that starts inside one hits its wall on the way out.
// OptiX's report no hit from inside, so the solid ones (kernel/integrator/solids.h) are in a second
// acceleration structure as well, which rays search backwards for the wall they leave through
// (OptixTracer in kernels.cu).
#pragma once

#include "core/scene.h"
#include "device/optix/optix_common.h"
#include "kernel/scene/scene_types.h"

#include <memory>
#include <string>
#include <vector>

namespace ucr::optix {

// The hit groups of the pipeline, by what their primitives are (OptixInstance::sbtOffset).
enum HitGroup : uint32_t
{
    kHitTriangles = 0,
    kHitCurves = 1,
    kHitSpheres = 2,
    kHitGroupCount = 3,
};

// What every mesh's acceleration structure is built with; the built-in intersection programs of
// the pipeline have to say the same.
inline constexpr unsigned int kGeometryBuildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;

struct MeshGeometry
{
    std::shared_ptr<const MeshDesc> desc;
    Buffer block;     // MeshDesc::block, copied whole: its arrays keep their places in it
    std::shared_ptr<Buffer> frame;  // and the block of MeshDesc::frame, which the shapes of a mesh share
    Buffer primvars;  // the UcrPrimvarGpu of each, pointing into those
    Buffer vertices;  // what OptiX builds spheres and straight curves from
    Buffer gas;
    OptixTraversableHandle handle = 0;  // 0 when there is nothing to hit
    uint32_t hitGroup = kHitTriangles;

    // Where an array of the mesh's memory is on the GPU; null for one that is not in it.
    template <typename T>
    const T* device(const T* host) const
    {
        const char* at = reinterpret_cast<const char*>(host);
        const auto in = [&](const MeshDesc& mesh, const Buffer& on) -> const T* {
            const char* base = static_cast<const char*>(mesh.block);
            if (!host || !base || at < base || at >= base + mesh.blockSize)
                return nullptr;
            return devicePointer<const T>(on.ptr() + CUdeviceptr(at - base));
        };
        const T* found = in(*desc, block);
        return !found && frame ? in(*desc->frame, *frame) : found;
    }
    // meshRecord with the GPU's pointers.
    UcrMeshGpu record() const;
};

class Geometry
{
public:
    // Builds what is new of the scene's meshes, and the instances over all of them. instances is
    // the kernels' table (device/scene_tables.h): an instance's id in the acceleration structure
    // is its place there.
    bool build(OptixDeviceContext context, const SceneDesc& scene, const std::vector<UcrInstanceGpu>& instances,
               std::string* why);
    void clear();

    OptixTraversableHandle handle() const { return _handle; }
    // The solid points and curves (scene_tables.h, isSolid); 0 when there are none.
    OptixTraversableHandle solids() const { return _solidHandle; }
    // In the order of SceneDesc::meshes.
    const std::vector<std::shared_ptr<MeshGeometry>>& meshes() const { return _meshes; }
    size_t bytes() const;

    // How rays see link masks (UcrOptixLaunch).
    uint32_t linkAnyHit = 0;
    uint8_t linkVisibility[32] = {};

private:
    bool buildMeshes(OptixDeviceContext context, const SceneDesc& scene, std::string* why);
    bool buildInstances(OptixDeviceContext context, const SceneDesc& scene, const std::vector<UcrInstanceGpu>& instances,
                        std::string* why);

    std::vector<std::shared_ptr<MeshGeometry>> _meshes;
    Buffer _instances;   // OptixInstance of each
    Buffer _transforms;  // OptixMatrixMotionTransform of each moving one
    Buffer _ias;
    Buffer _solidInstances;
    Buffer _solidIas;
    Buffer _scratch;     // for builds, kept so the next one need not ask for memory
    OptixTraversableHandle _handle = 0;
    OptixTraversableHandle _solidHandle = 0;
};

}  // namespace ucr::optix
