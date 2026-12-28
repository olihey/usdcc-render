// Shapes that OpenUSD hands over as others: a tet mesh as the mesh of its surface, a NURBS patch as
// the subdivision surface of its control points, NURBS curves as lines through theirs. And a skinned
// mesh, whose authored normals turn with its joints where the application asks OpenUSD for that.
#include "viewport.h"

#include <pxr/base/arch/env.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/nurbsCurves.h>
#include <pxr/usd/usdGeom/nurbsPatch.h>
#include <pxr/usd/usdGeom/tetMesh.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>

namespace {

using Build = std::function<void(const UsdStageRefPtr&)>;

std::map<std::string, Image> render(const Build& build)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    build(stage);
    Viewport viewport(stage, GfVec3d(1.5, 2.0, 6.0), 16, {});
    return viewport.at(0);
}

// How much of the image a shape covers.
double covered(const Image& normal)
{
    size_t pixels = 0;
    for (size_t p = 0; p < normal.size() / 4; ++p)
        pixels += normal[p * 4] != 0.0f || normal[p * 4 + 1] != 0.0f || normal[p * 4 + 2] != 0.0f;
    return double(pixels) / double(normal.size() / 4);
}

double difference(const Image& a, const Image& b)
{
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += std::abs(double(a[i]) - double(b[i]));
    return sum / double(a.size());
}

// One shape is drawn as the other: it is there, and its colors and normals are the other's.
void same(const std::string& what, const Build& shape, const Build& as)
{
    const auto a = render(shape), b = render(as);
    const double colors = difference(a.at("color"), b.at("color")), normals = difference(a.at("normal"), b.at("normal"));
    char text[128];
    std::snprintf(text, sizeof(text), ": covers %.3f, colors off by %.5f, normals by %.5f", covered(a.at("normal")),
                  colors, normals);
    check(covered(a.at("normal")) > 0.02 && colors < 0.002 && normals < 0.002, what + text);
}

const VtVec3fArray kTetPoints{{-1, -1, -1}, {1, -1, -1}, {0, 1, -1}, {0, 0, 1}, {1.5f, 1, 1}};

UsdGeomTetMesh tets(const UsdStageRefPtr& stage)
{
    // Two that share a face, which is inside and not part of the surface.
    UsdGeomTetMesh mesh = UsdGeomTetMesh::Define(stage, SdfPath("/Shape"));
    mesh.CreatePointsAttr(VtValue(kTetPoints));
    mesh.CreateTetVertexIndicesAttr(VtValue(VtVec4iArray{{0, 1, 2, 3}, {1, 2, 3, 4}}));
    // Hydra draws the surface that is authored and works none out.
    VtVec3iArray faces;
    UsdGeomTetMesh::ComputeSurfaceFaces(mesh, &faces);
    mesh.CreateSurfaceFaceVertexIndicesAttr(VtValue(faces));
    return mesh;
}

constexpr int kAcross = 4;

VtVec3fArray grid()
{
    VtVec3fArray points;
    for (int row = 0; row < kAcross; ++row)
        for (int col = 0; col < kAcross; ++col)
            points.push_back(GfVec3f(float(col) - 1.5f, float(row) - 1.5f, (row == 1 || row == 2) && col == 1 ? 1.5f : 0.0f));
    return points;
}

const VtVec3fArray kCurvePoints{{-2, -1, 0}, {-0.5f, 1.5f, 0}, {0.5f, -1.5f, 0}, {2, 1, 0}};

// A quad whose normals are not those of its plane, so that a mesh without them shows.
const VtVec3fArray kQuadPoints{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}};
const VtVec3fArray kQuadNormals{GfVec3f(-0.6f, 0, 0.8f), GfVec3f(0.6f, 0, 0.8f), GfVec3f(0.6f, 0, 0.8f), GfVec3f(-0.6f, 0, 0.8f)};

UsdGeomMesh quad(const UsdStageRefPtr& stage, const char* path, const GfMatrix4d& turned, bool normals)
{
    VtVec3fArray points, directions;
    for (size_t i = 0; i < kQuadPoints.size(); ++i)
    {
        points.push_back(GfVec3f(turned.Transform(GfVec3d(kQuadPoints[i]))));
        directions.push_back(GfVec3f(turned.TransformDir(GfVec3d(kQuadNormals[i]))));
    }
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath(path));
    mesh.CreatePointsAttr(VtValue(points));
    mesh.CreateFaceVertexCountsAttr(VtValue(VtIntArray{4}));
    mesh.CreateFaceVertexIndicesAttr(VtValue(VtIntArray{0, 1, 2, 3}));
    mesh.CreateSubdivisionSchemeAttr(VtValue(UsdGeomTokens->none));
    if (normals)
    {
        mesh.CreateNormalsAttr(VtValue(directions));
        mesh.SetNormalsInterpolation(UsdGeomTokens->vertex);
    }
    return mesh;
}

}  // namespace

int main()
{
    // UsdSkelImaging takes the authored normals of a skinned mesh away and skins them only where this
    // is set, which it is not by default. It reads it once, as its library loads, which is when the
    // first engine is made: so an application says it as it starts, as ucr does.
    ArchSetEnv("USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS", "1", true);
    same(
        "a tet mesh is the mesh of its surface, in flat triangles", [](const UsdStageRefPtr& stage) { tets(stage); },
        [](const UsdStageRefPtr& stage) {
            VtVec3iArray faces;
            tets(UsdStage::CreateInMemory()).GetSurfaceFaceVertexIndicesAttr().Get(&faces);
            check(faces.size() == 6, "two tets that share a face have six outside");
            VtIntArray indices;
            for (const GfVec3i& face : faces)
                indices.insert(indices.end(), {face[0], face[1], face[2]});
            UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Shape"));
            mesh.CreatePointsAttr(VtValue(kTetPoints));
            mesh.CreateFaceVertexCountsAttr(VtValue(VtIntArray(faces.size(), 3)));
            mesh.CreateFaceVertexIndicesAttr(VtValue(indices));
            mesh.CreateSubdivisionSchemeAttr(VtValue(UsdGeomTokens->none));
        });
    same(
        "a NURBS patch is the subdivision surface of its control points",
        [](const UsdStageRefPtr& stage) {
            const VtDoubleArray knots{0, 0, 0, 0, 1, 1, 1, 1};
            UsdGeomNurbsPatch patch = UsdGeomNurbsPatch::Define(stage, SdfPath("/Shape"));
            patch.CreatePointsAttr(VtValue(grid()));
            patch.CreateUVertexCountAttr(VtValue(kAcross));
            patch.CreateVVertexCountAttr(VtValue(kAcross));
            patch.CreateUOrderAttr(VtValue(4));
            patch.CreateVOrderAttr(VtValue(4));
            patch.CreateUKnotsAttr(VtValue(knots));
            patch.CreateVKnotsAttr(VtValue(knots));
        },
        [](const UsdStageRefPtr& stage) {
            VtIntArray indices;
            for (int row = 0; row + 1 < kAcross; ++row)
                for (int col = 0; col + 1 < kAcross; ++col)
                {
                    const int at = row * kAcross + col;
                    indices.insert(indices.end(), {at, at + 1, at + kAcross + 1, at + kAcross});
                }
            UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Shape"));
            mesh.CreatePointsAttr(VtValue(grid()));
            mesh.CreateFaceVertexCountsAttr(VtValue(VtIntArray(indices.size() / 4, 4)));
            mesh.CreateFaceVertexIndicesAttr(VtValue(indices));
        });
    same(
        "NURBS curves are lines through their control points",
        [](const UsdStageRefPtr& stage) {
            UsdGeomNurbsCurves curves = UsdGeomNurbsCurves::Define(stage, SdfPath("/Shape"));
            curves.CreatePointsAttr(VtValue(kCurvePoints));
            curves.CreateCurveVertexCountsAttr(VtValue(VtIntArray{4}));
            curves.CreateOrderAttr(VtValue(VtIntArray{4}));
            curves.CreateKnotsAttr(VtValue(VtDoubleArray{0, 0, 0, 0, 1, 1, 1, 1}));
            curves.CreateWidthsAttr(VtValue(VtFloatArray{0.4f}));
            curves.SetWidthsInterpolation(UsdGeomTokens->constant);
        },
        [](const UsdStageRefPtr& stage) {
            UsdGeomBasisCurves curves = UsdGeomBasisCurves::Define(stage, SdfPath("/Shape"));
            curves.CreatePointsAttr(VtValue(kCurvePoints));
            curves.CreateCurveVertexCountsAttr(VtValue(VtIntArray{4}));
            curves.CreateTypeAttr(VtValue(UsdGeomTokens->linear));
            curves.CreateWidthsAttr(VtValue(VtFloatArray{0.4f}));
            curves.SetWidthsInterpolation(UsdGeomTokens->constant);
        });

    {
        const GfMatrix4d turned = GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 1, 0), 35.0));
        const Build skinned = [&](const UsdStageRefPtr& stage) {
            UsdSkelRoot::Define(stage, SdfPath("/Root"));
            const VtTokenArray joints{TfToken("held"), TfToken("turned")};
            const VtMatrix4dArray identities{GfMatrix4d(1.0), GfMatrix4d(1.0)};
            UsdSkelSkeleton skeleton = UsdSkelSkeleton::Define(stage, SdfPath("/Root/Skeleton"));
            skeleton.CreateJointsAttr(VtValue(joints));
            skeleton.CreateBindTransformsAttr(VtValue(identities));
            skeleton.CreateRestTransformsAttr(VtValue(identities));
            UsdSkelAnimation animation = UsdSkelAnimation::Define(stage, SdfPath("/Root/Animation"));
            animation.CreateJointsAttr(VtValue(joints));
            animation.CreateRotationsAttr(VtValue(VtQuatfArray{GfQuatf(1.0f), GfQuatf(turned.ExtractRotationQuat())}));
            animation.CreateScalesAttr(VtValue(VtVec3hArray{GfVec3h(1.0f), GfVec3h(1.0f)}));
            animation.CreateTranslationsAttr(VtValue(VtVec3fArray{{0, 0, 0}, {0, 0, 0}}));
            UsdSkelBindingAPI::Apply(skeleton.GetPrim()).CreateAnimationSourceRel().AddTarget(SdfPath("/Root/Animation"));
            UsdSkelBindingAPI binding = UsdSkelBindingAPI::Apply(quad(stage, "/Root/Quad", GfMatrix4d(1.0), true).GetPrim());
            binding.CreateSkeletonRel().AddTarget(SdfPath("/Root/Skeleton"));
            binding.CreateJointIndicesPrimvar(false, 1).Set(VtIntArray{1, 1, 1, 1});
            binding.CreateJointWeightsPrimvar(false, 1).Set(VtFloatArray{1, 1, 1, 1});
        };
        const auto image = render(skinned);
        const auto posed = render([&](const UsdStageRefPtr& stage) { quad(stage, "/Root/Quad", turned, true); });
        const auto flat = render([&](const UsdStageRefPtr& stage) { quad(stage, "/Root/Quad", turned, false); });
        const double off = difference(image.at("normal"), posed.at("normal")),
                     without = difference(image.at("normal"), flat.at("normal")),
                     colors = difference(image.at("color"), posed.at("color"));
        char text[160];
        std::snprintf(text, sizeof(text), ": covers %.3f, normals off by %.5f, %.5f from a mesh without, colors by %.5f",
                      covered(image.at("normal")), off, without, colors);
        check(covered(image.at("normal")) > 0.02 && off < 0.002 && colors < 0.002 && without > 0.02,
              std::string("the normals of a skinned mesh turn with its joint") + text);
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
