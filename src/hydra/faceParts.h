// Meshes with several materials (docs/ARCHITECTURE.md §4.2). An instance has one material, so a mesh whose
// faces are bound by GeomSubsets is traced as a mesh for each of them, its parts, made from it once it is
// refined, displaced and has its normals: nothing shows where one ends and the next begins.
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include <cstdint>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

// Which part each authored face is in. The first part has the mesh's own material and every face that no
// subset gives another.
struct HdUcrFaceParts
{
    static constexpr int32_t kHidden = -1;  // of a face that is not shown

    std::vector<SdfPath> materials;  // of each part; empty paths for none
    std::vector<int32_t> ofFace;

    int32_t Of(int32_t face) const { return face >= 0 && size_t(face) < ofFace.size() ? ofFace[size_t(face)] : 0; }
};

// The parts of a mesh, each with the points it uses. Those without a triangle are empty.
std::vector<ucr::MeshArrays> HdUcrSplitMesh(ucr::MeshArrays const& mesh, HdUcrFaceParts const& parts);

PXR_NAMESPACE_CLOSE_SCOPE
