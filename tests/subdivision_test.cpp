// Subdivision surfaces follow the application's complexity (docs/ARCHITECTURE.md §4.4), through
// UsdImagingGL, the level changed in a running viewport:
//  - a cage becomes its limit surface, the same one at every level, and a cage again at level 0;
//  - implicit spheres get round, and a polygonal mesh stays what it is;
//  - hard creases stay hard, and left-handed meshes keep their front;
//  - texture coordinates keep their seams, and values and ids of faces their faces.
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

constexpr int kSize = 160;
int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

using Image = std::vector<float>;  // four floats a pixel

class Viewport
{
public:
    explicit Viewport(UsdStageRefPtr stage) : _stage(std::move(stage))
    {
        UsdGeomCamera camera = UsdGeomCamera::Define(_stage, SdfPath("/Camera"));
        camera.MakeMatrixXform().Set(GfMatrix4d(1.0).SetLookAt(GfVec3d(3, 2.5, 5), GfVec3d(0), GfVec3d(0, 1, 0)).GetInverse());
        check(_engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), "renderer loads");
        _engine.SetEnablePresentation(false);
        _engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(4));
        _engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
        _engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
        _engine.SetCameraPath(SdfPath("/Camera"));
        _engine.SetRenderViewport(GfVec4d(0, 0, kSize, kSize));
        _engine.SetRendererAovs(_names);
    }
    std::map<std::string, Image> at(int level)
    {
        UsdImagingGLRenderParams params;
        params.complexity = 1.0f + 0.1f * float(level);
        for (int i = 0; i < 100000 && (i == 0 || !_engine.IsConverged()); ++i)
            _engine.Render(_stage->GetPseudoRoot(), params);
        std::map<std::string, Image> images;
        for (const TfToken& name : _names)
        {
            Image image(kSize * kSize * 4, 0.0f);
            if (HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(name))
            {
                buffer->Resolve();
                const void* data = buffer->Map();
                const size_t components = HdGetComponentCount(buffer->GetFormat());
                const HdFormat type = HdGetComponentFormat(buffer->GetFormat());
                for (size_t p = 0; p < kSize * kSize; ++p)
                    for (size_t c = 0; c < components; ++c)
                    {
                        const size_t i = p * components + c;
                        image[p * 4 + c] = type == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[i])
                                           : type == HdFormatInt32 ? float(static_cast<const int32_t*>(data)[i])
                                                                   : static_cast<const float*>(data)[i];
                    }
                buffer->Unmap();
            }
            else
                check(false, "has a buffer: " + name.GetString());
            images[name.GetString()] = std::move(image);
        }
        return images;
    }

private:
    UsdStageRefPtr _stage;
    UsdImagingGLEngine _engine;
    const TfTokenVector _names = {HdAovTokens->color, HdAovTokens->elementId, HdAovTokens->normal, TfToken("Peye"),
                                  TfToken("primvars:st"), TfToken("primvars:face")};
};

using Frame = std::map<std::string, Image>;

// Pixels all of whose samples hit the same face in both frames.
std::vector<size_t> inside(const Frame& a)
{
    std::vector<size_t> pixels;
    const Image& ids = a.at("elementId");
    const Image& color = a.at("color");
    for (int y = 1; y + 1 < kSize; ++y)
        for (int x = 1; x + 1 < kSize; ++x)
        {
            const size_t p = size_t(y * kSize + x);
            bool same = ids[p * 4] >= 0.0f;
            for (const int dy : {-1, 0, 1})
                for (const int dx : {-1, 0, 1})
                {
                    const size_t q = size_t((y + dy) * kSize + x + dx);
                    same = same && ids[q * 4] == ids[p * 4] && color[q * 4 + 3] > 0.99f;
                }
            if (same)
                pixels.push_back(p);
        }
    return pixels;
}

size_t covered(const Frame& frame)
{
    size_t count = 0;
    for (size_t p = 0; p < kSize * kSize; ++p)
        count += frame.at("color")[p * 4 + 3] > 0.5f;
    return count;
}

// The largest difference of an AOV's first three channels over the pixels inside both frames.
double difference(const Frame& a, const Frame& b, const std::string& aov)
{
    double most = 0.0;
    const std::vector<size_t> in = inside(b);
    for (const size_t p : inside(a))
        if (std::binary_search(in.begin(), in.end(), p))
            for (size_t c = 0; c < 3; ++c)
                most = std::max(most, double(std::abs(a.at(aov)[p * 4 + c] - b.at(aov)[p * 4 + c])));
    return most;
}

// And the mean one.
double meanDifference(const Frame& a, const Frame& b, const std::string& aov)
{
    double sum = 0.0;
    size_t count = 0;
    const std::vector<size_t> in = inside(b);
    for (const size_t p : inside(a))
        if (std::binary_search(in.begin(), in.end(), p))
            for (size_t c = 0; c < 3; ++c, ++count)
                sum += std::abs(a.at(aov)[p * 4 + c] - b.at(aov)[p * 4 + c]);
    return count ? sum / double(count) : 1e9;
}

// A cube of side 2, its faces numbered in "face" and each with the whole of "st".
UsdStageRefPtr cube(const TfToken& scheme, const std::function<void(UsdGeomMesh)>& change = {})
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Cube"));
    VtVec3fArray points;
    for (int i = 0; i < 8; ++i)
        points.push_back(GfVec3f(i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1));
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(6, 4));
    mesh.CreateFaceVertexIndicesAttr().Set(
        VtIntArray({4, 5, 7, 6, 1, 0, 2, 3, 5, 1, 3, 7, 0, 4, 6, 2, 6, 7, 3, 2, 0, 1, 5, 4}));
    mesh.CreateSubdivisionSchemeAttr().Set(scheme);
    UsdGeomPrimvarsAPI primvars(mesh);
    primvars.CreatePrimvar(TfToken("face"), SdfValueTypeNames->FloatArray, UsdGeomTokens->uniform)
        .Set(VtFloatArray({0, 1, 2, 3, 4, 5}));
    UsdGeomPrimvar st = primvars.CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->faceVarying);
    st.Set(VtVec2fArray({GfVec2f(0, 0), GfVec2f(1, 0), GfVec2f(1, 1), GfVec2f(0, 1)}));
    VtIntArray corners;
    for (int c = 0; c < 24; ++c)
        corners.push_back(c % 4);
    st.SetIndices(corners);
    if (change)
        change(mesh);
    return stage;
}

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
        check(back == cage && last == cage, "back at level 0 it is the cage, to the bit");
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
        check(flat.at(0) == f, "a polygonal mesh has no levels");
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
        check(difference(a, b, "Peye") == 0.0, "the surface does not depend on its texture coordinates");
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
