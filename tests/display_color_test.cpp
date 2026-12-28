// Prims without a material: their displayColor and displayOpacity, also where they are not one value
// but one for each face, point, curve or instance.
#include "viewport.h"

#include <pxr/usd/usd/inherits.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/xform.h>

namespace {

using Build = std::function<void(const UsdStageRefPtr&)>;
const GfVec3f kRed(0.8f, 0.1f, 0.1f), kGreen(0.1f, 0.7f, 0.1f), kBlue(0.1f, 0.2f, 0.9f);

std::map<std::string, Image> render(const Build& build, int samples = 16)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    build(stage);
    Viewport viewport(stage, GfVec3d(0.0, 0.0, 8.0), samples, {});
    return viewport.at(0);
}

double difference(const Image& a, const Image& b)
{
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += std::abs(double(a[i]) - double(b[i]));
    return sum / double(a.size());
}

// The mean of a channel over a square of the image, whose corners are given as parts of it.
double mean(const Image& image, int channel, double x0, double y0, double x1, double y1)
{
    double sum = 0.0;
    size_t count = 0;
    for (int y = int(y0 * kSize); y < int(y1 * kSize); ++y)
        for (int x = int(x0 * kSize); x < int(x1 * kSize); ++x, ++count)
            sum += image[(size_t(y) * kSize + size_t(x)) * 4 + size_t(channel)];
    return count ? sum / double(count) : 0.0;
}

// Two scenes that are to look the same, the second without what the first is a test of.
void same(const std::string& what, const Build& scene, const Build& as)
{
    const Image a = render(scene).at("color"), b = render(as).at("color");
    char text[96];
    std::snprintf(text, sizeof(text), ": off by %.5f, brightness %.3f", difference(a, b), mean(a, 0, 0, 0, 1, 1));
    check(difference(a, b) < 0.002 && mean(b, 3, 0, 0, 1, 1) > 0.01, what + text);
}

// A quad of two faces side by side, across x from -width to width.
UsdGeomMesh strip(const UsdStageRefPtr& stage, const char* path, float x0 = -1.0f, float x1 = 1.0f, int faces = 2)
{
    VtVec3fArray points;
    VtIntArray counts, indices;
    for (int i = 0; i <= faces; ++i)
    {
        const float x = x0 + (x1 - x0) * float(i) / float(faces);
        points.push_back(GfVec3f(x, -0.5f, 0.0f));
        points.push_back(GfVec3f(x, 0.5f, 0.0f));
    }
    for (int i = 0; i < faces; ++i)
    {
        counts.push_back(4);
        indices.insert(indices.end(), {2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1});
    }
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath(path));
    mesh.CreatePointsAttr(VtValue(points));
    mesh.CreateFaceVertexCountsAttr(VtValue(counts));
    mesh.CreateFaceVertexIndicesAttr(VtValue(indices));
    mesh.CreateSubdivisionSchemeAttr(VtValue(UsdGeomTokens->none));
    return mesh;
}

void colors(const UsdGeomGprim& prim, const VtVec3fArray& values, const TfToken& interpolation)
{
    UsdGeomPrimvar primvar = prim.CreateDisplayColorPrimvar(interpolation);
    primvar.Set(values);
}

void opacities(const UsdGeomGprim& prim, const VtFloatArray& values, const TfToken& interpolation)
{
    UsdGeomPrimvar primvar = prim.CreateDisplayOpacityPrimvar(interpolation);
    primvar.Set(values);
}

void place(const UsdGeomXformable& prim, const GfVec3d& at)
{
    prim.AddTranslateOp().Set(at);
}

const GfVec3d kPlaces[] = {{-1.6, 0.0, 0.0}, {0.0, 0.0, 0.0}, {1.6, 0.0, 0.0}};
const GfVec3f kThree[] = {kRed, kGreen, kBlue};

// Three small quads, each a prim with its own colour: what three instances with a colour each are.
void threeQuads(const UsdStageRefPtr& stage, const GfVec3f* three, const float* opaque = nullptr)
{
    for (int i = 0; i < 3; ++i)
    {
        UsdGeomMesh mesh = strip(stage, TfStringPrintf("/Quad%d", i).c_str(), -0.5f, 0.5f, 1);
        colors(mesh, {three[i]}, UsdGeomTokens->constant);
        if (opaque)
            opacities(mesh, {opaque[i]}, UsdGeomTokens->constant);
        place(mesh, kPlaces[i]);
    }
}

UsdGeomPointInstancer instancer(const UsdStageRefPtr& stage)
{
    UsdGeomPointInstancer instances = UsdGeomPointInstancer::Define(stage, SdfPath("/Instancer"));
    strip(stage, "/Instancer/Quad", -0.5f, 0.5f, 1);
    instances.CreatePrototypesRel().AddTarget(SdfPath("/Instancer/Quad"));
    instances.CreateProtoIndicesAttr(VtValue(VtIntArray{0, 0, 0}));
    instances.CreatePositionsAttr(VtValue(VtVec3fArray{GfVec3f(kPlaces[0]), GfVec3f(kPlaces[1]), GfVec3f(kPlaces[2])}));
    return instances;
}

void instanceColors(const UsdGeomPointInstancer& instances, const VtVec3fArray& values)
{
    UsdGeomPrimvarsAPI(instances.GetPrim())
        .CreatePrimvar(TfToken("displayColor"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->vertex)
        .Set(values);
}

// Native instances of a quad, each with its own colour, or the same prims without instancing.
void nativeInstances(const UsdStageRefPtr& stage, bool instanced)
{
    strip(stage, "/Asset/Quad", -0.5f, 0.5f, 1);
    stage->GetPrimAtPath(SdfPath("/Asset")).SetSpecifier(SdfSpecifierClass);
    for (int i = 0; i < 3; ++i)
    {
        UsdGeomXform copy = UsdGeomXform::Define(stage, SdfPath(TfStringPrintf("/Copy%d", i)));
        copy.GetPrim().GetInherits().AddInherit(SdfPath("/Asset"));
        copy.GetPrim().SetInstanceable(instanced);
        UsdGeomPrimvarsAPI(copy.GetPrim())
            .CreatePrimvar(TfToken("displayColor"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->constant)
            .Set(VtVec3fArray{kThree[i]});
        place(copy, kPlaces[i]);
    }
}

}  // namespace

int main()
{
    // The surface is the same whether a colour is one value or many: here all four are the same.
    same(
        "colours by vertex that are all one colour",
        [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), VtVec3fArray(6, kBlue), UsdGeomTokens->vertex); },
        [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), {kBlue}, UsdGeomTokens->constant); });
    same(
        "a colour for each face",
        [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), {kRed, kGreen}, UsdGeomTokens->uniform); },
        [](const UsdStageRefPtr& stage) {
            colors(strip(stage, "/Left", -1.0f, 0.0f, 1), {kRed}, UsdGeomTokens->constant);
            colors(strip(stage, "/Right", 0.0f, 1.0f, 1), {kGreen}, UsdGeomTokens->constant);
        });
    {
        // Red on the left, blue on the right, and between them both.
        const Image image = render([](const UsdStageRefPtr& stage) {
                                colors(strip(stage, "/Quad", -1.0f, 1.0f, 1), {kRed, kRed, kBlue, kBlue}, UsdGeomTokens->vertex);
                            }).at("color");
        const double redLeft = mean(image, 0, 0.3, 0.45, 0.4, 0.55), redRight = mean(image, 0, 0.6, 0.45, 0.7, 0.55);
        const double blueLeft = mean(image, 2, 0.3, 0.45, 0.4, 0.55), blueRight = mean(image, 2, 0.6, 0.45, 0.7, 0.55);
        char text[96];
        std::snprintf(text, sizeof(text), ": red %.3f to %.3f, blue %.3f to %.3f", redLeft, redRight, blueLeft, blueRight);
        check(redLeft > 2.0 * redRight && blueRight > 2.0 * blueLeft && redRight > 0.0 && blueLeft > 0.0,
              std::string("colours by vertex blend across a face") + text);
    }
    same(
        "a colour for each point",
        [](const UsdStageRefPtr& stage) {
            UsdGeomPoints points = UsdGeomPoints::Define(stage, SdfPath("/Points"));
            points.CreatePointsAttr(VtValue(VtVec3fArray{{-0.8f, 0, 0}, {0.8f, 0, 0}}));
            points.CreateWidthsAttr(VtValue(VtFloatArray{1.0f}));
            points.SetWidthsInterpolation(UsdGeomTokens->constant);
            colors(points, {kRed, kGreen}, UsdGeomTokens->vertex);
        },
        [](const UsdStageRefPtr& stage) {
            const GfVec3f two[] = {kRed, kGreen};
            for (int i = 0; i < 2; ++i)
            {
                UsdGeomPoints points = UsdGeomPoints::Define(stage, SdfPath(TfStringPrintf("/Points%d", i)));
                points.CreatePointsAttr(VtValue(VtVec3fArray{{i == 0 ? -0.8f : 0.8f, 0, 0}}));
                points.CreateWidthsAttr(VtValue(VtFloatArray{1.0f}));
                points.SetWidthsInterpolation(UsdGeomTokens->constant);
                colors(points, {two[i]}, UsdGeomTokens->constant);
            }
        });
    same(
        "a colour for each curve",
        [](const UsdStageRefPtr& stage) {
            UsdGeomBasisCurves curves = UsdGeomBasisCurves::Define(stage, SdfPath("/Curves"));
            curves.CreatePointsAttr(VtValue(VtVec3fArray{{-0.8f, -1, 0}, {-0.8f, 1, 0}, {0.8f, -1, 0}, {0.8f, 1, 0}}));
            curves.CreateCurveVertexCountsAttr(VtValue(VtIntArray{2, 2}));
            curves.CreateTypeAttr(VtValue(UsdGeomTokens->linear));
            curves.CreateWidthsAttr(VtValue(VtFloatArray{0.5f}));
            curves.SetWidthsInterpolation(UsdGeomTokens->constant);
            colors(curves, {kRed, kGreen}, UsdGeomTokens->uniform);
        },
        [](const UsdStageRefPtr& stage) {
            const GfVec3f two[] = {kRed, kGreen};
            for (int i = 0; i < 2; ++i)
            {
                const float x = i == 0 ? -0.8f : 0.8f;
                UsdGeomBasisCurves curves = UsdGeomBasisCurves::Define(stage, SdfPath(TfStringPrintf("/Curves%d", i)));
                curves.CreatePointsAttr(VtValue(VtVec3fArray{{x, -1, 0}, {x, 1, 0}}));
                curves.CreateCurveVertexCountsAttr(VtValue(VtIntArray{2}));
                curves.CreateTypeAttr(VtValue(UsdGeomTokens->linear));
                curves.CreateWidthsAttr(VtValue(VtFloatArray{0.5f}));
                curves.SetWidthsInterpolation(UsdGeomTokens->constant);
                colors(curves, {two[i]}, UsdGeomTokens->constant);
            }
        });

    {
        // Opacity is how much of a surface is there: so much of the camera's rays stop at it, and the
        // alpha of the image is that.
        const Image one = render([](const UsdStageRefPtr& stage) {
                              opacities(strip(stage, "/Quad"), {0.25f}, UsdGeomTokens->constant);
                          }, 256).at("color");
        const double alpha = mean(one, 3, 0.4, 0.45, 0.6, 0.55);
        char text[64];
        std::snprintf(text, sizeof(text), ": alpha %.3f", alpha);
        check(std::abs(alpha - 0.25) < 0.03, std::string("an opacity of a quarter") + text);

        const Image faces = render([](const UsdStageRefPtr& stage) {
                                opacities(strip(stage, "/Quad"), {1.0f, 0.5f}, UsdGeomTokens->uniform);
                            }, 256).at("color");
        const double left = mean(faces, 3, 0.3, 0.45, 0.4, 0.55), right = mean(faces, 3, 0.6, 0.45, 0.7, 0.55);
        std::snprintf(text, sizeof(text), ": alpha %.3f and %.3f", left, right);
        check(std::abs(left - 1.0) < 0.01 && std::abs(right - 0.5) < 0.04, std::string("an opacity for each face") + text);
    }

    same(
        "a colour for each instance of a point instancer",
        [](const UsdStageRefPtr& stage) { instanceColors(instancer(stage), {kRed, kGreen, kBlue}); },
        [](const UsdStageRefPtr& stage) { threeQuads(stage, kThree); });
    same(
        "the prototype's own colour before its instances'",
        [](const UsdStageRefPtr& stage) {
            instanceColors(instancer(stage), {kRed, kGreen, kBlue});
            colors(UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Instancer/Quad"))), {kBlue}, UsdGeomTokens->constant);
        },
        [](const UsdStageRefPtr& stage) {
            const GfVec3f blues[] = {kBlue, kBlue, kBlue};
            threeQuads(stage, blues);
        });
    same(
        "a colour and an opacity for each instance",
        [](const UsdStageRefPtr& stage) {
            UsdGeomPointInstancer instances = instancer(stage);
            instanceColors(instances, {kRed, kGreen, kBlue});
            UsdGeomPrimvarsAPI(instances.GetPrim())
                .CreatePrimvar(TfToken("displayOpacity"), SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex)
                .Set(VtFloatArray{1.0f, 0.5f, 0.25f});
        },
        [](const UsdStageRefPtr& stage) {
            const float opaque[] = {1.0f, 0.5f, 0.25f};
            threeQuads(stage, kThree, opaque);
        });
    same(
        "a colour for each native instance", [](const UsdStageRefPtr& stage) { nativeInstances(stage, true); },
        [](const UsdStageRefPtr& stage) { nativeInstances(stage, false); });

    {
        // Another colour for an instance shows, as in a scene that had it from the start.
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        instanceColors(instancer(stage), {kRed, kGreen, kBlue});
        Viewport viewport(stage, GfVec3d(0.0, 0.0, 8.0), 16, {});
        const Image before = viewport.at(0).at("color");
        instanceColors(UsdGeomPointInstancer(stage->GetPrimAtPath(SdfPath("/Instancer"))), {kBlue, kGreen, kRed});
        const Image edited = viewport.at(0).at("color");
        const Image fresh = render([](const UsdStageRefPtr& other) {
                                instanceColors(instancer(other), {kBlue, kGreen, kRed});
                            }).at("color");
        char text[64];
        std::snprintf(text, sizeof(text), ": off by %.5f, %.5f before", difference(edited, fresh), difference(before, fresh));
        check(difference(edited, fresh) < 0.002 && difference(before, fresh) > 0.01,
              std::string("an instance's colour, edited") + text);
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
