// Subdivision surfaces follow the application's complexity (docs/ARCHITECTURE.md §4.4), through
// UsdImagingGL, the level changed in a running viewport:
//  - a cage becomes its limit surface, the same one at every level, and a cage again at level 0;
//  - implicit spheres get round, and a polygonal mesh stays what it is;
//  - hard creases stay hard, and left-handed meshes keep their front;
//  - texture coordinates keep their seams, and values and ids of faces their faces.
#include "surfaces.h"

namespace {

void crease(UsdGeomMesh mesh)
{
    VtIntArray edges;
    for (int a = 0; a < 8; ++a)
        for (const int bit : {1, 2, 4})
            if (!(a & bit))
            {
                edges.push_back(a);
                edges.push_back(a | bit);
            }
    mesh.CreateCreaseIndicesAttr().Set(edges);
    mesh.CreateCreaseLengthsAttr().Set(VtIntArray(12, 2));
    mesh.CreateCreaseSharpnessesAttr().Set(VtFloatArray(12, UsdGeomMesh::SHARPNESS_INFINITE));
}

}  // namespace

int main()
{
    const TfToken smooth = UsdGeomTokens->catmullClark;
    {
        Viewport view(cube(smooth));
        const Frame cage = view.at(0), one = view.at(1), two = view.at(2), four = view.at(4), back = view.at(0);
        check(covered(cage) > covered(four) * 5 / 4, "the surface is smaller than its cage: " +
              std::to_string(covered(four)) + " of " + std::to_string(covered(cage)) + " pixels");
        check(covered(one) < covered(cage), "one level already differs");
        // A finer level is nearer to the surface by the square of its facets' size, a fourth each
        // time, when all are of the one surface. On average, as where it turns away a small step in
        // depth is a large one in place.
        const Frame six = view.at(6);
        const double at2 = meanDifference(two, six, "Peye"), at4 = meanDifference(four, six, "Peye");
        const double turned = meanDifference(four, six, "normal");
        check(at2 < 0.02 && at4 < at2 / 8.0 && turned < 0.002, "levels converge to one surface: " + std::to_string(at2) +
              " away at 2, " + std::to_string(at4) + " at 4, normals " + std::to_string(turned));
        view.at(1);
        const Frame last = view.at(0);
        checkSame(back, cage, "back at level 0 it is the cage");
        checkSame(last, cage, "and from another level again");
        bool faces = true;
        for (const size_t p : inside(four))
            faces = faces && std::abs(four.at("elementId")[p * 4] - four.at("primvars:face")[p * 4]) < 1e-4f;
        check(faces && !inside(four).empty(), "faces keep their ids and values");
    }
    {
        Viewport left(cube(smooth, [](UsdGeomMesh mesh) {
            VtIntArray indices, reversed;
            mesh.GetFaceVertexIndicesAttr().Get(&indices);
            for (size_t f = 0; f < 6; ++f)
                for (const size_t k : {0, 3, 2, 1})
                    reversed.push_back(indices[f * 4 + k]);
            mesh.GetFaceVertexIndicesAttr().Set(reversed);
            UsdGeomPrimvarsAPI(mesh).GetPrimvar(TfToken("st")).SetIndices(
                [] { VtIntArray c; for (int i = 0; i < 24; ++i) c.push_back((4 - i % 4) % 4); return c; }());
            mesh.CreateOrientationAttr().Set(UsdGeomTokens->leftHanded);
        }));
        Viewport right(cube(smooth));
        const Frame l = left.at(3), r = right.at(3);
        check(difference(l, r, "normal") < 1e-4 && difference(l, r, "primvars:st") < 1e-4 && covered(l) == covered(r),
              "a left-handed cube is the right-handed one");
    }
    {
        Viewport creased(cube(smooth, crease)), flat(cube(UsdGeomTokens->none));
        const Frame c = creased.at(3), f = flat.at(3);
        check(difference(c, f, "normal") < 1e-3, "a cube with hard edges has flat sides: " + std::to_string(difference(c, f, "normal")));
        check(difference(c, f, "Peye") < 1e-3 && covered(c) == covered(f), "and is as large as the cage");
        check(difference(c, f, "primvars:st") < 1e-3, "with its texture coordinates: " +
              std::to_string(difference(c, f, "primvars:st")));
        checkSame(flat.at(0), f, "a polygonal mesh has no levels");
    }
    {
        // Flattened texture coordinates, as a stage without indices has them, give the same.
        Viewport indexed(cube(smooth)), flattened(cube(smooth, [](UsdGeomMesh mesh) {
            UsdGeomPrimvar st = UsdGeomPrimvarsAPI(mesh).GetPrimvar(TfToken("st"));
            VtVec2fArray values;
            st.ComputeFlattened(&values);
            st.BlockIndices();
            st.Set(values);
        }));
        const Frame a = indexed.at(3), b = flattened.at(3);
        checkSame(a.at("Peye"), b.at("Peye"), "the surface does not depend on its texture coordinates");
        double low = 1.0, high = 0.0;
        for (const size_t p : inside(b))
            for (size_t c = 0; c < 2; ++c)
            {
                low = std::min(low, double(b.at("primvars:st")[p * 4 + c]));
                high = std::max(high, double(b.at("primvars:st")[p * 4 + c]));
            }
        check(low >= 0.0 && low < 0.1 && high > 0.9 && high <= 1.0,
              "every face has all of its texture: " + std::to_string(low) + " to " + std::to_string(high));
    }
    {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdGeomSphere::Define(stage, SdfPath("/Sphere"));
        Viewport view(stage);
        const auto off = [&](const Frame& frame) {
            double most = 0.0;
            for (const size_t p : inside(frame))
            {
                const float* e = &frame.at("Peye")[p * 4];
                const double distance = std::sqrt(3.0 * 3.0 + 2.5 * 2.5 + 5.0 * 5.0);
                most = std::max(most, std::abs(std::sqrt(double(e[0]) * e[0] + double(e[1]) * e[1] +
                                                         (e[2] + distance) * (e[2] + distance)) - 1.0));
            }
            return most;
        };
        const Frame low = view.at(0), high = view.at(3);
        std::printf("     a sphere is off by %.4f at level 0, %.4f at level 3; %zu and %zu pixels\n", off(low), off(high),
                    covered(low), covered(high));
        const double turned = difference(low, high, "normal");
        check(!inside(high).empty() && turned > 1e-3, "an implicit sphere is refined too: normals turn by " + std::to_string(turned));
    }
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
