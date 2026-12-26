// Render passes (docs/RENDER_PASS_PLAN.md) through UsdImagingGL, each image against another that has to
// be the same: a prim left out of renderVisibility against the prim pruned and against a stage without
// it; one hidden from the camera against the image with it, where it is not seen, and against the one
// without it, for what is behind it; matte images against the parts of the whole one they add up to.
#include "viewport.h"

#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdRender/pass.h>
#include <pxr/usd/usdRender/settings.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

namespace {

const SdfPath kPass("/Render/Pass");
const char* const kKinds[] = {"/World/Ball",  "/World/Near", "/World/Scatter",
                              "/World/Hair", "/World/Dots", "/World/Set"};

UsdGeomMesh box(const UsdStageRefPtr& stage, const SdfPath& path, float size, const GfVec3f& color)
{
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, path);
    VtVec3fArray points;
    for (int i = 0; i < 8; ++i)
        points.push_back(GfVec3f(i & 1 ? size : -size, i & 2 ? size : -size, i & 4 ? size : -size));
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(6, 4));
    mesh.CreateFaceVertexIndicesAttr().Set(
        VtIntArray{0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5});
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    mesh.CreateDisplayColorAttr().Set(VtVec3fArray{color});
    return mesh;
}

// One of everything on a floor, under a sun: a mesh, two native instances of one prototype, a point
// instancer, curves, points and a group. There is nothing behind them, and no dome.
UsdStageRefPtr scene()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    const auto put = [&](const char* path, const GfVec3d& at) {
        UsdGeomXformCommonAPI(stage->GetPrimAtPath(SdfPath(path))).SetTranslate(at);
    };
    UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Lights/Sun"));
    sun.CreateIntensityAttr().Set(3.0f);
    sun.CreateAngleAttr().Set(2.0f);
    sun.CreateNormalizeAttr().Set(true);  // 3 on what faces it, however small it is
    UsdGeomXformCommonAPI(sun.GetPrim()).SetRotate(GfVec3f(-50, 30, 0));
    box(stage, SdfPath("/World/Floor"), 2.0f, GfVec3f(0.7f));
    UsdGeomXformCommonAPI(stage->GetPrimAtPath(SdfPath("/World/Floor"))).SetScale(GfVec3f(1, 0.01f, 1));
    put("/World/Floor", GfVec3d(0, -0.42, 0));
    box(stage, SdfPath("/World/Ball"), 0.35f, GfVec3f(0.8f, 0.2f, 0.1f));

    stage->CreateClassPrim(SdfPath("/Proto"));
    box(stage, SdfPath("/Proto/Box"), 0.25f, GfVec3f(0.1f, 0.2f, 0.8f));
    for (const char* path : {"/World/Near", "/World/Far"})
    {
        UsdGeomXform instance = UsdGeomXform::Define(stage, SdfPath(path));
        instance.GetPrim().GetReferences().AddInternalReference(SdfPath("/Proto"));
        instance.GetPrim().SetInstanceable(true);
    }
    put("/World/Near", GfVec3d(1, 0, 0.6));
    put("/World/Far", GfVec3d(0.7, 0, -1));

    UsdGeomPointInstancer scatter = UsdGeomPointInstancer::Define(stage, SdfPath("/World/Scatter"));
    box(stage, SdfPath("/World/Scatter/Protos/Box"), 0.12f, GfVec3f(0.2f, 0.7f, 0.2f));
    scatter.CreatePrototypesRel().SetTargets({SdfPath("/World/Scatter/Protos/Box")});
    scatter.CreateProtoIndicesAttr().Set(VtIntArray{0, 0, 0});
    scatter.CreatePositionsAttr().Set(VtVec3fArray{{-1.2f, 0, 0.8f}, {-0.8f, 0, 1.1f}, {-0.4f, 0, 1.4f}});

    UsdGeomBasisCurves hair = UsdGeomBasisCurves::Define(stage, SdfPath("/World/Hair"));
    hair.CreateTypeAttr().Set(UsdGeomTokens->linear);
    hair.CreateCurveVertexCountsAttr().Set(VtIntArray{2, 2});
    hair.CreatePointsAttr().Set(VtVec3fArray{{-1, -0.4f, -0.5f}, {-1, 0.8f, -0.5f}, {-1.3f, -0.4f, 0}, {-1.2f, 0.6f, 0}});
    hair.CreateWidthsAttr().Set(VtFloatArray{0.15f});
    hair.SetWidthsInterpolation(UsdGeomTokens->constant);
    hair.CreateDisplayColorAttr().Set(VtVec3fArray{GfVec3f(0.8f, 0.7f, 0.1f)});

    UsdGeomPoints dots = UsdGeomPoints::Define(stage, SdfPath("/World/Dots"));
    dots.CreatePointsAttr().Set(VtVec3fArray{{0.3f, 0.1f, 1.3f}, {0.7f, 0.1f, 1.5f}});
    dots.CreateWidthsAttr().Set(VtFloatArray{0.3f, 0.3f});
    dots.CreateDisplayColorAttr().Set(VtVec3fArray{GfVec3f(0.7f, 0.2f, 0.7f)});

    box(stage, SdfPath("/World/Set/Part/Box"), 0.2f, GfVec3f(0.2f, 0.7f, 0.7f));
    put("/World/Set/Part/Box", GfVec3d(-0.2, 0, -1));
    UsdRenderPass::Define(stage, kPass);
    return stage;
}

UsdCollectionAPI members(const UsdStageRefPtr& stage, const char* name)
{
    return UsdCollectionAPI(stage->GetPrimAtPath(kPass), TfToken(name));
}

void include(const UsdStageRefPtr& stage, const char* name, const SdfPathVector& paths)
{
    members(stage, name).CreateIncludesRel().SetTargets(paths);
}

void exclude(const UsdStageRefPtr& stage, const char* name, const SdfPathVector& paths)
{
    members(stage, name).CreateExcludesRel().SetTargets(paths);
}

using Frame = std::map<std::string, Image>;
const TfTokenVector kAovs = {HdAovTokens->depth};

// One sample, through the pixel's centre: what it shows is what the depth is of.
Frame render(const UsdStageRefPtr& stage, bool pass = true)
{
    Viewport view(stage, GfVec3d(1.5, 2.5, 4), 1, kAovs);
    if (pass)
        view.pass(kPass);
    return view.at(0);
}

Frame rendered(const std::function<void(const UsdStageRefPtr&)>& edit)
{
    UsdStageRefPtr stage = scene();
    edit(stage);
    return render(stage);
}

// Metal's generic pipeline and the one for just this scene (viewport.h) are 1.2e-5 apart in a pixel here.
constexpr double kNear = 1e-4;

void checkNear(const Image& a, const Image& b, const std::string& what)
{
    const double off = most(a, b);
    char text[48];
    std::snprintf(text, sizeof(text), " (%.2e apart)", off);
    check(off < kNear, what + text);
}

// Pixels where two depths differ, and the largest differences of colour and alpha where they do not.
struct Apart
{
    size_t pixels = 0;
    double color = 0.0;
};

Apart apart(const Frame& a, const Frame& b)
{
    Apart result;
    const Image &depthA = a.at("depth"), &depthB = b.at("depth"), &colorA = a.at("color"), &colorB = b.at("color");
    for (size_t i = 0; i < depthA.size(); i += 4)
        if (std::abs(depthA[i] - depthB[i]) > 1e-6f)
            ++result.pixels;
        else
            for (size_t c = 0; c < 4; ++c)
                result.color = std::max(result.color, std::abs(double(colorA[i + c]) - colorB[i + c]));
    return result;
}

double brightest(const Frame& frame)
{
    double most = 0.0;
    const Image& color = frame.at("color");
    for (size_t i = 0; i < color.size(); ++i)
        if (i % 4 != 3)
            most = std::max(most, double(color[i]));
    return most;
}

void sameImage(const Frame& a, const Frame& b, const std::string& what)
{
    checkNear(a.at("color"), b.at("color"), what + ", colour");
    checkNear(a.at("depth"), b.at("depth"), what + ", depth");
}

// Of every kind of prim.
void testKinds(const Frame& whole)
{
    for (const char* name : kKinds)
    {
        const SdfPath path(name);
        const std::string kind = path.GetName();
        const Frame without = rendered([&](const UsdStageRefPtr& stage) { stage->GetPrimAtPath(path).SetActive(false); });
        const Frame hidden = rendered([&](const UsdStageRefPtr& stage) { exclude(stage, "renderVisibility", {path}); });
        const Frame pruned = rendered([&](const UsdStageRefPtr& stage) { include(stage, "prune", {path}); });
        check(apart(whole, without).pixels > 30, kind + " is in the image");
        sameImage(hidden, without, kind + " outside renderVisibility is not there");
        sameImage(pruned, without, kind + " in prune is not there");

        const Frame unseen = rendered([&](const UsdStageRefPtr& stage) { exclude(stage, "cameraVisibility", {path}); });
        checkNear(unseen.at("depth"), without.at("depth"), kind + " outside cameraVisibility shows what is behind it");
        check(apart(unseen, whole).color < kNear, kind + " outside cameraVisibility lights and shades as before");
        check(apart(unseen, without).color > 0.01, kind + " outside cameraVisibility still throws its shadow");

        const Frame matte = rendered([&](const UsdStageRefPtr& stage) { include(stage, "matte", {path}); });
        for (const char* aov : {"depth", "normal", "Peye"})
            checkNear(matte.at(aov), whole.at(aov), kind + " in matte keeps its " + aov);
        size_t holes = 0, wrong = 0;
        for (size_t i = 0; i < whole.at("depth").size(); i += 4)
        {
            const bool covered = std::abs(whole.at("depth")[i] - without.at("depth")[i]) > 1e-6f;
            holes += covered;
            for (size_t c = 0; c < 4; ++c)
                wrong += std::abs(matte.at("color")[i + c] - (covered ? 0.0f : whole.at("color")[i + c])) > kNear;
        }
        check(holes > 30 && wrong == 0, kind + " in matte is a hole, and all else is the same (" +
                                            std::to_string(wrong) + " wrong)");
    }
}

// Beside more shadow linking collections than an instance mask of the GPU has bits, what is hidden from
// the camera still shadows the sun, which has none, and of the other lights those it did. It is left
// out of the collection of every nth; of all, only its own bit is there for the sun's rays to find.
void testShadowLinks(int nth)
{
    const SdfPath ball("/World/Ball");
    const auto linked = [&](const std::function<void(const UsdStageRefPtr&)>& edit) {
        return rendered([&](const UsdStageRefPtr& stage) {
            for (int i = 0; i < 12; ++i)
            {
                const std::string name = std::to_string(i);
                UsdLuxDistantLight light = UsdLuxDistantLight::Define(stage, SdfPath("/Lights/Linked" + name));
                light.CreateIntensityAttr().Set(1.0f);
                light.CreateNormalizeAttr().Set(true);
                UsdGeomXformCommonAPI(light.GetPrim()).SetRotate(GfVec3f(-55, 30.0f * i, 0));
                // Each leaves out another prim that is not there, as Hydra makes one of equal collections.
                SdfPathVector without = {SdfPath("/World/None" + name)};
                if (i % nth == 0)
                    without.push_back(ball);
                UsdLuxLightAPI(light.GetPrim()).GetShadowLinkCollectionAPI().CreateExcludesRel().SetTargets(without);
            }
            edit(stage);
        });
    };
    const Frame whole = linked([](const UsdStageRefPtr&) {});
    const Frame without = linked([&](const UsdStageRefPtr& stage) { stage->GetPrimAtPath(ball).SetActive(false); });
    const Frame unseen = linked([&](const UsdStageRefPtr& stage) { exclude(stage, "cameraVisibility", {ball}); });
    const std::string what = "Ball in " + std::string(nth == 1 ? "none" : "some") + " of 12 shadow links";
    checkNear(unseen.at("depth"), without.at("depth"), what + ", outside cameraVisibility, shows what is behind it");
    check(apart(unseen, whole).color < kNear, what + ", outside cameraVisibility, shades as before");
    check(apart(unseen, without).color > 0.01, what + ", outside cameraVisibility, still throws its shadow");
}

// Many samples: a pixel at an edge is part of both images.
void testMatteAddsUp()
{
    const auto frame = [](const std::function<void(const UsdStageRefPtr&)>& edit) {
        UsdStageRefPtr stage = scene();
        edit(stage);
        Viewport view(stage, GfVec3d(1.5, 2.5, 4), 16, kAovs);
        view.pass(kPass);
        return view.at(0).at("color");
    };
    const SdfPathVector front = {SdfPath("/World/Ball"), SdfPath("/World/Near"), SdfPath("/World/Scatter")};
    const Image whole = frame([](const UsdStageRefPtr&) {});
    const Image one = frame([&](const UsdStageRefPtr& stage) { include(stage, "matte", front); });
    const Image other = frame([&](const UsdStageRefPtr& stage) {
        include(stage, "matte", {SdfPath("/World")});
        exclude(stage, "matte", front);
    });
    Image sum = one;
    for (size_t i = 0; i < sum.size(); ++i)
        sum[i] += other[i];
    checkNear(sum, whole, "two passes, each with the other's prims as matte, add up to the image and its alpha");
}

// The ways to write the same members.
void testCollections()
{
    const SdfPath ball("/World/Ball"), set("/World/Set");
    const Frame without = rendered([&](const UsdStageRefPtr& stage) { exclude(stage, "renderVisibility", {ball}); });
    const auto expression = [](const char* name, const char* text) {
        return [=](const UsdStageRefPtr& stage) {
            members(stage, name).CreateIncludeRootAttr().Set(false);
            members(stage, name).CreateMembershipExpressionAttr().Set(SdfPathExpression(text));
        };
    };
    sameImage(rendered(expression("renderVisibility", "//* - /World/Ball")), without, "a path expression");
    sameImage(rendered([&](const UsdStageRefPtr& stage) {
                  members(stage, "renderVisibility").CreateIncludeRootAttr().Set(false);
                  include(stage, "renderVisibility", {SdfPath("/World"), SdfPath("/Lights"), SdfPath("/Camera")});
                  exclude(stage, "renderVisibility", {ball});
              }),
              without, "includes without the root");
    sameImage(rendered(expression("renderVisibility", "//* - //*{isa:BasisCurves}")),
              rendered([](const UsdStageRefPtr& stage) { stage->GetPrimAtPath(SdfPath("/World/Hair")).SetActive(false); }),
              "an expression with a predicate");
    sameImage(rendered([&](const UsdStageRefPtr& stage) {
                  include(stage, "matte", {SdfPath("/World")});
                  exclude(stage, "matte", {set});
              }),
              rendered(expression("matte", "/World// - /World/Set//")), "matte by paths and by an expression");
    sameImage(rendered([](const UsdStageRefPtr& stage) { include(stage, "matte", {}); }), render(scene(), false),
              "a pass that says nothing changes nothing");

    // As farms and usdcc's jobs render it.
    UsdStageRefPtr stage = scene();
    exclude(stage, "renderVisibility", {ball, SdfPath("/World/Near")});
    include(stage, "matte", {set});
    sameImage(render(UsdStage::Open(stage->Flatten())), render(stage), "a flattened copy of the stage");
}

void testLights()
{
    const SdfPath sun("/Lights/Sun");
    const Frame none = rendered([&](const UsdStageRefPtr& stage) { stage->GetPrimAtPath(sun).SetActive(false); });
    check(brightest(none) > 0.05, "without lights there is default lighting");
    sameImage(rendered([&](const UsdStageRefPtr& stage) { exclude(stage, "renderVisibility", {sun}); }), none,
              "a pass that hides all lights has it too");
    sameImage(rendered([&](const UsdStageRefPtr& stage) { include(stage, "prune", {sun}); }), none,
              "and one that prunes them");
    check(brightest(rendered([&](const UsdStageRefPtr& stage) {
              UsdGeomImageable(stage->GetPrimAtPath(sun)).MakeInvisible();
          })) == 0.0,
          "lights the stage hides leave it dark");

    // A dome is seen behind everything.
    const auto domed = [](const UsdStageRefPtr& stage) {
        UsdLuxDomeLight::Define(stage, SdfPath("/Lights/Dome")).CreateColorAttr().Set(GfVec3f(0.2f, 0.4f, 0.6f));
    };
    const Frame seen = rendered(domed);
    const Frame unseen = rendered([&](const UsdStageRefPtr& stage) {
        domed(stage);
        exclude(stage, "cameraVisibility", {SdfPath("/Lights/Dome")});
    });
    const Frame matte = rendered([&](const UsdStageRefPtr& stage) {
        domed(stage);
        include(stage, "matte", {SdfPath("/World")});
    });
    const auto withSetting = [&](bool visible) {
        UsdStageRefPtr stage = scene();
        domed(stage);
        Viewport view(stage, GfVec3d(1.5, 2.5, 4), 1, kAovs);
        view.set("domeLightCameraVisibility", VtValue(visible));
        return view.at(0);
    };
    sameImage(withSetting(true), seen, "domeLightCameraVisibility on is the default");
    sameImage(withSetting(false), unseen, "and off is a dome hidden from the camera");
    size_t behind = 0, wrong = 0, wrongAlpha = 0;
    for (size_t i = 0; i < seen.at("color").size(); i += 4)
    {
        const bool sky = seen.at("depth")[i] == 1.0f;
        behind += sky;
        // A dome the camera sees covers what an application has behind the image; one it does not see, and
        // the default lighting, leave that as it is.
        wrongAlpha += seen.at("color")[i + 3] != 1.0f || unseen.at("color")[i + 3] != (sky ? 0.0f : 1.0f) ||
                      none.at("color")[i + 3] != (sky ? 0.0f : 1.0f) || matte.at("color")[i + 3] != (sky ? 1.0f : 0.0f);
        for (size_t c = 0; c < 3; ++c)
            wrong += std::abs(unseen.at("color")[i + c] - (sky ? 0.0f : seen.at("color")[i + c])) > kNear;
    }
    check(behind > 1000 && wrong == 0, "a dome hidden from the camera is black there and lights as before");
    check(wrongAlpha == 0, "alpha is 1 where the camera sees a dome, 0 where it is hidden, the default one or behind "
                           "a matte prim (" + std::to_string(wrongAlpha) + " pixels are not)");

    // As an application adds one: with no prim of the stage behind it, so no collection is about it.
    const auto withAppDome = [&](const std::function<void(const UsdStageRefPtr&)>& edit) {
        UsdStageRefPtr stage = scene();
        edit(stage);
        Viewport view(stage, GfVec3d(1.5, 2.5, 4), 1, kAovs);
        view.pass(kPass);
        view.appDome(true);
        return view.at(0);
    };
    const Frame app = withAppDome([&](const UsdStageRefPtr& stage) { stage->GetPrimAtPath(sun).SetActive(false); });
    check(brightest(app) > 0.05, "an application's dome lights a stage without lights");
    sameImage(withAppDome([&](const UsdStageRefPtr& stage) { exclude(stage, "renderVisibility", {sun}); }), app,
              "and stays, the only one, when the pass hides the stage's lights");
}

// Passes picked and edited while the viewport goes on, against a fresh one of the same.
void testLive()
{
    UsdStageRefPtr stage = scene();
    Viewport view(stage, GfVec3d(1.5, 2.5, 4), 1, kAovs);
    const Frame before = view.at(0);
    const auto same = [&](const std::string& what) { sameImage(view.at(0), render(stage), what); };
    exclude(stage, "cameraVisibility", {SdfPath("/World/Ball"), SdfPath("/World/Near")});
    sameImage(view.at(0), before, "a pass that is not active does nothing");
    view.pass(kPass);
    same("a pass made active");
    exclude(stage, "cameraVisibility", {SdfPath("/World/Near")});
    include(stage, "matte", {SdfPath("/World/Ball"), SdfPath("/World/Scatter")});
    same("its collections edited");
    exclude(stage, "renderVisibility", {SdfPath("/World/Far"), SdfPath("/World/Hair")});
    same("prims and instances hidden");
    UsdGeomXformCommonAPI(stage->GetPrimAtPath(SdfPath("/World/Near"))).SetTranslate(GfVec3d(0.9, 0.2, 0.7));
    UsdGeomXformCommonAPI(stage->GetPrimAtPath(SdfPath("/World/Ball"))).SetTranslate(GfVec3d(0, 0.2, 0));
    same("prims with a rule moved");
    exclude(stage, "renderVisibility", {SdfPath("/Lights/Sun")});
    same("the lights hidden");
    exclude(stage, "renderVisibility", {});
    same("and shown again");
    include(stage, "prune", {SdfPath("/World/Set")});
    same("a group pruned");
    UsdGeomXformCommonAPI(stage->GetPrimAtPath(SdfPath("/World/Near"))).SetTranslate(GfVec3d(1, 0, 0.6));
    UsdGeomXformCommonAPI(stage->GetPrimAtPath(SdfPath("/World/Ball"))).SetTranslate(GfVec3d(0, 0, 0));
    view.pass(SdfPath());
    sameImage(view.at(0), before, "and no pass again");
}

// UsdRenderSettings' materialBindingPurposes says which of a prim's materials count.
void testMaterialPurposes()
{
    UsdStageRefPtr stage = scene();
    const auto glowing = [&](const char* name, const GfVec3f& color) {
        const SdfPath path = SdfPath("/Looks").AppendChild(TfToken(name));
        UsdShadeMaterial material = UsdShadeMaterial::Define(stage, path);
        UsdShadeShader shader = UsdShadeShader::Define(stage, path.AppendChild(TfToken("Surface")));
        shader.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
        shader.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
        shader.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f).Set(color);
        material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
        return material;
    };
    const auto binding = UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath("/World/Ball")));
    binding.Bind(glowing("Red", GfVec3f(5, 0, 0)));
    binding.Bind(glowing("Green", GfVec3f(0, 5, 0)), UsdShadeTokens->fallbackStrength, TfToken("full"));
    binding.Bind(glowing("Blue", GfVec3f(0, 0, 5)), UsdShadeTokens->fallbackStrength, TfToken("preview"));
    const UsdRenderSettings settings = UsdRenderSettings::Define(stage, SdfPath("/Render/Settings"));

    Viewport view(stage, GfVec3d(1.5, 2.5, 4), 1, kAovs);
    // The channel the ball glows in.
    const auto glow = [&] {
        const Image color = view.at(0).at("color");
        int channel = -1;
        for (size_t i = 0; i < color.size(); ++i)
            if (i % 4 != 3 && color[i] > 4.0f)
                channel = int(i % 4);
        return channel;
    };
    check(glow() == 1, "without settings the material for full renders");
    view.settings(settings.GetPath());
    check(glow() == 1, "as UsdRenderSettings' own default has it");
    settings.CreateMaterialBindingPurposesAttr().Set(VtTokenArray{TfToken("preview")});
    check(glow() == 2, "the one for previews when the settings ask for it");
    settings.CreateMaterialBindingPurposesAttr().Set(VtTokenArray{TfToken()});
    check(glow() == 0, "the one for all purposes");
    settings.CreateMaterialBindingPurposesAttr().Set(VtTokenArray{TfToken("other"), TfToken("full")});
    check(glow() == 1, "the first there is");
}

}  // namespace

int main()
{
    const Frame whole = render(scene(), false);
    sameImage(rendered([](const UsdStageRefPtr&) {}), whole, "an empty pass is the stage");
    testKinds(whole);
    testShadowLinks(3);
    testShadowLinks(1);
    testMatteAddsUp();
    testCollections();
    testLights();
    testLive();
    testMaterialPurposes();
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
