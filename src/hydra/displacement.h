// Displacement (docs/ARCHITECTURE.md §4.4): the program a material's displacement compiles to, run
// once for every point of a refined mesh on the CPU, by the same interpreter the kernels use.
#pragma once

#include "core/scene.h"
#include "hydra/faceParts.h"
#include "material/compiler.h"

#include <pxr/pxr.h>

#include <memory>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

struct HdUcrDisplacement
{
    ucr::CompiledMaterial program;  // MaterialCompiler::compileDisplacement
    std::vector<ucr::TextureDesc> textures;  // by the program's ids, with their images
};

// Moves mesh's points and gives it the normals of its new shape, keeping the edges that were hard.
// Distances are in the mesh's own space, whose every instance looks the same. Where texture
// coordinates have a seam one of its sides decides, so that the surface stays closed; and so where two
// parts of it meet. displacements has one for each part, null for those that keep their shape; without
// parts the first is of all the mesh.
void HdUcrDisplace(std::vector<std::shared_ptr<const HdUcrDisplacement>> const& displacements,
                   HdUcrFaceParts const* parts, ucr::MeshArrays* mesh);

PXR_NAMESPACE_CLOSE_SCOPE
