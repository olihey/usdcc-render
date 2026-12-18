// The scene as the renderer sees it, built by the Hydra layer and handed to a device. No Hydra
// or GPU types here (docs/ARCHITECTURE.md §3).
//
// Meshes are shared, immutable objects: a changed mesh is a new object, so a device can keep
// what it built for a mesh for as long as the same object is in the scene.
#pragma once

#include "kernel/scene/scene_types.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace ucr {

struct MeshDesc
{
    std::vector<float> positions;       // xyz per vertex, object space
    std::vector<float> normals;         // xyz per vertex or per triangle corner, may be empty
    bool normalsPerCorner = false;
    std::vector<uint32_t> triangles;    // three vertex indices per triangle
    std::vector<int32_t> faceIds;       // authored face of each triangle

    size_t vertexCount() const { return positions.size() / 3; }
    size_t triangleCount() const { return triangles.size() / 3; }
};

struct InstanceDesc
{
    uint32_t mesh = 0;      // index into SceneDesc::meshes
    uint32_t material = 0;  // index into SceneDesc::materials
    // Object to world for row vectors (p' = p * M), row-major, as Hydra stores it.
    double objectToWorld[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    int32_t primId = -1;
    int32_t instanceId = -1;
};

struct SceneDesc
{
    std::vector<std::shared_ptr<const MeshDesc>> meshes;
    std::vector<UcrMaterialGpu> materials;
    std::vector<InstanceDesc> instances;
    std::vector<UcrDistantLightGpu> distantLights;
    float domeRadiance[3] = {0.0f, 0.0f, 0.0f};
    // Increases with every change, so a device can tell whether it has this scene already.
    uint64_t version = 0;
};

UcrMaterialGpu defaultMaterial();

}  // namespace ucr
