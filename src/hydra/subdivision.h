// Subdivision surfaces: a control cage refined to the level of Hydra's display style, its points
// on the limit surface with the limit's normals (docs/ARCHITECTURE.md §4.4).
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/pxOsd/meshTopology.h>
#include <pxr/usd/sdf/path.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

// Triangles a mesh may be refined to. One that would have more is refined less.
constexpr uint64_t kMaxSubdividedTriangles = 16u << 20;

// A primvar of the cage, and after Subdivide() the refined mesh's.
struct HdUcrCagePrimvar
{
    enum class Kind
    {
        Vertex,       // follows the surface's rules, as the points do
        Varying,      // linear between the cage's points
        FaceVarying,  // values by indices, a corner each; afterwards a value a triangle corner
    };
    Kind kind = Kind::Vertex;
    uint32_t width = 1;  // 1 to 4
    std::vector<float> values;
    VtIntArray indices;  // FaceVarying: into values, for each of the cage's face corners
};

// Refines a cage level times (fewer if it would grow past kMaxSubdividedTriangles) and fills
// mesh's positions, normals, triangles and faceIds, the cage's faces. False when the cage cannot
// be refined; nothing is changed then.
bool HdUcrSubdivide(SdfPath const& path, PxOsdMeshTopology const& topology, int level,
                    std::vector<HdUcrCagePrimvar>* primvars, ucr::MeshArrays* mesh);

// How finely HdUcrDicer cuts a mesh.
struct HdUcrRefinement
{
    int level = 0;            // each edge into at least 2^level parts
    float edgeLength = 0.0f;  // and into parts no longer than this, in object space; 0: any length
    uint64_t triangles = 0;   // without an edge length: as finely as this many triangles allow
    // For a surface the camera is close to: the edge length is per unit of distance from the eye
    // in world space, so that what is nearer gets finer.
    bool local = false;
    GfMatrix4d objectToWorld = GfMatrix4d(1.0);
    GfVec3d eye = GfVec3d(0.0);
};

// Cuts every face into as many triangles as its edges are long: the same for both faces of an
// edge, so there are no cracks. Polygons that are no subdivision surface stay the shape they are.
// The lengths are those of measured, the cage's points, so that a mesh which moves is cut the same
// way at every time. The cut is made once, and then holds for any places of the cage's points.
class HdUcrDicer
{
public:
    // Fills mesh's triangles, faceIds and normalsPerCorner, and refines primvars. Null when the cage
    // cannot be refined; nothing is changed then. One that is kept remembers the surface of each face,
    // which makes Evaluate faster. before: one of the same cage that no longer fits; the new one is to
    // fit the places that was for too, as good as it goes.
    static std::shared_ptr<const HdUcrDicer> Make(SdfPath const& path, PxOsdMeshTopology const& topology,
                                                  HdUcrRefinement const& refinement, VtVec3fArray const& measured,
                                                  bool keep, std::vector<HdUcrCagePrimvar>* primvars,
                                                  ucr::MeshArrays* mesh, HdUcrDicer const* before = nullptr);
    virtual ~HdUcrDicer() = default;

    // How many points and normals the refined mesh has, and the cage points.
    virtual size_t PointCount() const = 0;
    virtual size_t NormalCount() const = 0;
    virtual size_t CagePointCount() const = 0;
    // The refined mesh's points and normals, three floats each, for the cage's points where they are now.
    virtual void Evaluate(const float* cage, float* positions, float* normals) const = 0;
    // Whether the cut still does for the cage's points where they are now: no edge has parts much longer
    // than they were to be.
    virtual bool Fits(VtVec3fArray const& cage) const = 0;
};

PXR_NAMESPACE_CLOSE_SCOPE
