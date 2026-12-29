// Displacement (docs/ARCHITECTURE.md §4.4): the program a material's displacement compiles to, run
// once for every point of a refined mesh on the CPU, by the same interpreter the kernels use.
#pragma once

#include "core/scene.h"
#include "hydra/faceParts.h"
#include "material/compiler.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/vec3f.h>

#include <memory>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

struct HdUcrDisplacement
{
    ucr::CompiledMaterial program;  // MaterialCompiler::compileDisplacement
    std::vector<ucr::TextureDesc> textures;  // by the program's ids, with their images
};

// Moves a mesh's points and gives it the normals of its new shape, keeping the edges that were hard.
// Distances are in the mesh's own space, whose every instance looks the same. Where texture
// coordinates have a seam one of its sides decides, so that the surface stays closed; and so where two
// parts of it meet.
class HdUcrDisplacer
{
public:
    // The mesh, but for its points and normals. The arrays have to outlive the displacer.
    struct Surface
    {
        size_t vertices = 0;
        bool normalsPerCorner = false;
        ucr::ArrayView<uint32_t> triangles;
        ucr::ArrayView<int32_t> faceIds;
        std::vector<ucr::MeshDesc::Primvar> primvars;
    };

    // displacements has one for each part, null for those that keep their shape; without parts the first
    // is of all the mesh. One that is kept for many shapes of the mesh remembers how far each point goes,
    // where the programs read nothing that depends on the shape.
    HdUcrDisplacer(Surface surface, std::vector<std::shared_ptr<const HdUcrDisplacement>> displacements,
                   std::shared_ptr<const HdUcrFaceParts> parts, bool keep);
    ~HdUcrDisplacer();

    // positions and normals are those of the shape before, and then after.
    void Apply(float* positions, float* normals);

private:
    int32_t _PartAt(size_t corner) const;
    GfVec3f _Normal(const float* normals, size_t vertex, size_t corner) const;
    void _Run(const float* positions, const float* normals, std::vector<float>* offsets, std::vector<float>* tangents);

    const Surface _surface;
    std::vector<std::shared_ptr<const HdUcrDisplacement>> _displacements;
    const std::shared_ptr<const HdUcrFaceParts> _parts;
    bool _keep = false;                    // the offsets, once they are known
    std::vector<uint32_t> _first, _around;  // the corners at each vertex
    std::vector<uint8_t> _displaced;        // of each vertex, whether a program moves it
    bool _all = false;                      // all of them
    // Of each vertex, how far it goes along its normal, or along its tangent, bitangent and normal.
    std::vector<float> _offsets;
    bool _known = false, _alongNormals = false;
    struct Scratch;
    const std::shared_ptr<Scratch> _scratch;
};

PXR_NAMESPACE_CLOSE_SCOPE
