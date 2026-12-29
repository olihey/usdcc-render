// Prims without a material: their displayColor and displayOpacity, also where they are not one value
// but one for each face, point, curve or instance, and the colour spaces they are in.
#include "viewport.h"

#include <pxr/usd/usd/inherits.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/xform.h>

namespace {

using Build = std::function<void(const UsdStageRefPtr&)>;
const GfVec3f kRed(0.8f, 0.1f, 0.1f), kGreen(0.1f, 0.7f, 0.1f), kBlue(0.1f, 0.2f, 0.9f);

// space: the rendering colour space; empty for linear Rec.709.
std::map<std::string, Image> render(const Build& build, int samples = 16, const std::string& space = {})
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    build(stage);
    Viewport viewport(stage, GfVec3d(0.0, 0.0, 8.0), samples, {});
    if (!space.empty())
        viewport.set("ucr:renderingColorSpace", VtValue(space));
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
void same(const std::string& what, const Build& scene, const Build& as, const std::string& space = {})
{
    const Image a = render(scene, 16, space).at("color"), b = render(as, 16, space).at("color");
    char text[96];
    std::snprintf(text, sizeof(text), ": off by %.5f, brightness %.3f", difference(a, b), mean(a, 0, 0, 0, 1, 1));
    check(difference(a, b) < 0.002 && mean(b, 3, 0, 0, 1, 1) > 0.01, what + text);
}

// A scene whose colours say no colour space: rendered in ACEScg its image is another, as its colours
// are of linear Rec.709.
void converted(const std::string& what, const Build& scene)
{
    const Image a = render(scene).at("color"), b = render(scene, 16, "lin_ap1_scene").at("color");
    char text[64];
    std::snprintf(text, sizeof(text), ": off by %.5f", difference(a, b));
    check(difference(a, b) > 0.005, what + ": converted where it is rendered in ACEScg" + text);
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

// A colour of linear Rec.709 as one of ACEScg (AP1), by the published matrix, with the white of each kept.
GfVec3f inAp1(const GfVec3f& c)
{
    return GfVec3f(0.6130974f * c[0] + 0.3395231f * c[1] + 0.0473795f * c[2],
                   0.0701937f * c[0] + 0.9163539f * c[1] + 0.0134524f * c[2],
                   0.0206156f * c[0] + 0.1095698f * c[1] + 0.8698147f * c[2]);
}

const char* const kAp1 = "lin_ap1_scene";

// The colour space a prim says its colours and those of the prims below it are in.
void colorSpace(const UsdPrim& prim, const char* name)
{
    prim.AddAppliedSchema(TfToken("ColorSpaceAPI"));
    prim.CreateAttribute(TfToken("colorSpace:name"), SdfValueTypeNames->Token, false, SdfVariabilityUniform)
        .Set(TfToken(name));
}

// A quad whose material has the primvar `tint` as its colour.
void tinted(const UsdStageRefPtr& stage, const VtVec3fArray& values, const char* space)
{
    UsdGeomMesh mesh = strip(stage, "/Quad");
    UsdAttribute tint = UsdGeomPrimvarsAPI(mesh.GetPrim())
                            .CreatePrimvar(TfToken("tint"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->uniform)
                            .GetAttr();
    tint.Set(values);
    if (space)
        tint.SetColorSpace(TfToken(space));
    stage->DefinePrim(SdfPath("/Look"), TfToken("Material"));
    UsdPrim surface = stage->DefinePrim(SdfPath("/Look/Surface"), TfToken("Shader"));
    surface.CreateAttribute(TfToken("info:id"), SdfValueTypeNames->Token, false, SdfVariabilityUniform)
        .Set(TfToken("UsdPreviewSurface"));
    surface.CreateAttribute(TfToken("inputs:roughness"), SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateAttribute(TfToken("inputs:diffuseColor"), SdfValueTypeNames->Color3f)
        .AddConnection(SdfPath("/Look/Reader.outputs:result"));
    surface.CreateAttribute(TfToken("outputs:surface"), SdfValueTypeNames->Token);
    UsdPrim reader = stage->DefinePrim(SdfPath("/Look/Reader"), TfToken("Shader"));
    reader.CreateAttribute(TfToken("info:id"), SdfValueTypeNames->Token, false, SdfVariabilityUniform)
        .Set(TfToken("UsdPrimvarReader_float3"));
    reader.CreateAttribute(TfToken("inputs:varname"), SdfValueTypeNames->String).Set(std::string("tint"));
    reader.CreateAttribute(TfToken("outputs:result"), SdfValueTypeNames->Float3);
    stage->GetPrimAtPath(SdfPath("/Look"))
        .CreateAttribute(TfToken("outputs:surface"), SdfValueTypeNames->Token)
        .AddConnection(SdfPath("/Look/Surface.outputs:surface"));
    mesh.GetPrim().AddAppliedSchema(TfToken("MaterialBindingAPI"));
    mesh.GetPrim().CreateRelationship(TfToken("material:binding")).AddTarget(SdfPath("/Look"));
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

    // Colour spaces. A colour is in the colour space its primvar says, or its prim, or the nearest prim
    // above that says one (UsdColorSpaceAPI), and in linear Rec.709 where none does; the image is in
    // the rendering colour space. So a colour of ACEScg looks as the same colour of linear Rec.709.
    const Build plainQuad = [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), {kRed}, UsdGeomTokens->constant); };
    same(
        "a colour of ACEScg",
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad");
            colors(mesh, {inAp1(kRed)}, UsdGeomTokens->constant);
            mesh.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        },
        plainQuad);
    same(
        "a colour in its prim's colour space",
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad");
            colors(mesh, {inAp1(kRed)}, UsdGeomTokens->constant);
            colorSpace(mesh.GetPrim(), kAp1);
        },
        plainQuad);
    same(
        "a colour in the colour space of a prim above",
        [](const UsdStageRefPtr& stage) {
            colors(strip(stage, "/Group/Quad"), {inAp1(kRed)}, UsdGeomTokens->constant);
            colorSpace(UsdGeomXform::Define(stage, SdfPath("/Group")).GetPrim(), kAp1);
        },
        [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Group/Quad"), {kRed}, UsdGeomTokens->constant); });
    same(
        "an sRGB colour",
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad");
            colors(mesh, {GfVec3f(0.5f)}, UsdGeomTokens->constant);
            mesh.GetDisplayColorAttr().SetColorSpace(TfToken("srgb_rec709_scene"));
        },
        [](const UsdStageRefPtr& stage) {
            colors(strip(stage, "/Quad"), {GfVec3f(std::pow((0.5f + 0.055f) / 1.055f, 2.4f))}, UsdGeomTokens->constant);
        });
    same(
        "colours of ACEScg for each face",
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad");
            colors(mesh, {inAp1(kRed), inAp1(kGreen)}, UsdGeomTokens->uniform);
            mesh.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        },
        [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), {kRed, kGreen}, UsdGeomTokens->uniform); });
    same(
        "colours of ACEScg by vertex",
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad", -1.0f, 1.0f, 1);
            colors(mesh, {inAp1(kRed), inAp1(kRed), inAp1(kBlue), inAp1(kBlue)}, UsdGeomTokens->vertex);
            mesh.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        },
        [](const UsdStageRefPtr& stage) {
            colors(strip(stage, "/Quad", -1.0f, 1.0f, 1), {kRed, kRed, kBlue, kBlue}, UsdGeomTokens->vertex);
        });
    {
        const auto points = [](const UsdStageRefPtr& stage, bool ap1) {
            UsdGeomPoints prim = UsdGeomPoints::Define(stage, SdfPath("/Points"));
            prim.CreatePointsAttr(VtValue(VtVec3fArray{{-0.8f, 0, 0}, {0.8f, 0, 0}}));
            prim.CreateWidthsAttr(VtValue(VtFloatArray{1.0f, 1.0f}));
            colors(prim, ap1 ? VtVec3fArray{inAp1(kRed), inAp1(kGreen)} : VtVec3fArray{kRed, kGreen}, UsdGeomTokens->vertex);
            if (ap1)
                prim.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        };
        same(
            "colours of ACEScg for each point", [&](const UsdStageRefPtr& stage) { points(stage, true); },
            [&](const UsdStageRefPtr& stage) { points(stage, false); });
        same(
            "colours of linear Rec.709 for each point, rendered in ACEScg",
            [&](const UsdStageRefPtr& stage) { points(stage, false); },
            [&](const UsdStageRefPtr& stage) { points(stage, true); }, kAp1);
        converted("colours for each point", [&](const UsdStageRefPtr& stage) { points(stage, false); });
    }
    same(
        "colours of ACEScg for each instance",
        [](const UsdStageRefPtr& stage) {
            UsdGeomPointInstancer instances = instancer(stage);
            instanceColors(instances, {inAp1(kRed), inAp1(kGreen), inAp1(kBlue)});
            instances.GetPrim().GetAttribute(TfToken("primvars:displayColor")).SetColorSpace(TfToken(kAp1));
        },
        [](const UsdStageRefPtr& stage) { instanceColors(instancer(stage), {kRed, kGreen, kBlue}); });
    // A primvar of colours that a material reads.
    same(
        "a material's primvar of ACEScg colours",
        [](const UsdStageRefPtr& stage) { tinted(stage, {inAp1(kRed), inAp1(kGreen)}, kAp1); },
        [](const UsdStageRefPtr& stage) { tinted(stage, {kRed, kGreen}, nullptr); });
    // Rendered in ACEScg, a colour that says nothing is one of linear Rec.709 still.
    same(
        "a colour of linear Rec.709, rendered in ACEScg", plainQuad,
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad");
            colors(mesh, {inAp1(kRed)}, UsdGeomTokens->constant);
            mesh.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        },
        kAp1);
    same(
        "colours of linear Rec.709 for each face, rendered in ACEScg",
        [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), {kRed, kGreen}, UsdGeomTokens->uniform); },
        [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = strip(stage, "/Quad");
            colors(mesh, {inAp1(kRed), inAp1(kGreen)}, UsdGeomTokens->uniform);
            mesh.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        },
        kAp1);
    converted("a colour", plainQuad);
    converted("colours for each face",
              [](const UsdStageRefPtr& stage) { colors(strip(stage, "/Quad"), {kRed, kGreen}, UsdGeomTokens->uniform); });
    converted("colours for each instance",
              [](const UsdStageRefPtr& stage) { instanceColors(instancer(stage), {kRed, kGreen, kBlue}); });
    converted("a material's primvar of colours", [](const UsdStageRefPtr& stage) { tinted(stage, {kRed, kGreen}, nullptr); });
    {
        // A colour space said once there is an image shows, as in a scene that had it from the start.
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdGeomMesh mesh = strip(stage, "/Quad");
        colors(mesh, {inAp1(kRed), inAp1(kGreen)}, UsdGeomTokens->uniform);
        Viewport viewport(stage, GfVec3d(0.0, 0.0, 8.0), 16, {});
        const Image before = viewport.at(0).at("color");
        mesh.GetDisplayColorAttr().SetColorSpace(TfToken(kAp1));
        const Image edited = viewport.at(0).at("color");
        const Image fresh = render([](const UsdStageRefPtr& other) {
                                colors(strip(other, "/Quad"), {kRed, kGreen}, UsdGeomTokens->uniform);
                            }).at("color");
        char text[64];
        std::snprintf(text, sizeof(text), ": off by %.5f, %.5f before", difference(edited, fresh), difference(before, fresh));
        check(difference(edited, fresh) < 0.002 && difference(before, fresh) > 0.01,
              std::string("a colour space said later") + text);
    }
    {
        // Another rendering colour space once there is an image: the colours of each face are made again.
        const Build faces = [](const UsdStageRefPtr& stage) {
            colors(strip(stage, "/Quad"), {kRed, kGreen}, UsdGeomTokens->uniform);
        };
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        faces(stage);
        Viewport viewport(stage, GfVec3d(0.0, 0.0, 8.0), 16, {});
        const Image before = viewport.at(0).at("color");
        viewport.set("ucr:renderingColorSpace", VtValue(std::string(kAp1)));
        const Image edited = viewport.at(0).at("color");
        const Image fresh = render(faces, 16, kAp1).at("color");
        char text[64];
        std::snprintf(text, sizeof(text), ": off by %.5f, %.5f before", difference(edited, fresh), difference(before, fresh));
        check(difference(edited, fresh) < 0.002 && difference(before, fresh) > 0.01,
              std::string("the rendering colour space, changed later") + text);
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
