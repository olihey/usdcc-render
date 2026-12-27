// Motion blur: an image with the shutter open is the average of still ones at times within it, for
// everything that can move. And what must not blur does not.
#include "viewport.h"

#include <pxr/base/gf/quath.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdSkel/animation.h>
#include <pxr/usd/usdSkel/bindingAPI.h>
#include <pxr/usd/usdSkel/root.h>
#include <pxr/usd/usdSkel/skeleton.h>

namespace {

constexpr double kOpen = -0.25, kClose = 0.5;
constexpr int kTimes = 48, kSamples = 512;

UsdGeomMesh quad(const UsdStageRefPtr& stage, const char* path, float size)
{
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath(path));
    mesh.CreatePointsAttr(VtValue(VtVec3fArray{{-size, -size, 0}, {size, -size, 0}, {size, size, 0}, {-size, size, 0}}));
    mesh.CreateFaceVertexCountsAttr(VtValue(VtIntArray{4}));
    mesh.CreateFaceVertexIndicesAttr(VtValue(VtIntArray{0, 1, 2, 3}));
    mesh.CreateSubdivisionSchemeAttr(VtValue(UsdGeomTokens->none));
    return mesh;
}

double difference(const Image& a, const Image& b)
{
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        sum += std::abs(double(a[i]) - double(b[i]));
    return sum / double(a.size());
}

using Build = std::function<void(const UsdStageRefPtr&)>;

UsdStageRefPtr make(const Build& build, bool open)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->SetTimeCodesPerSecond(24);
    build(stage);
    if (open)
    {
        UsdGeomCamera camera = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
        camera.CreateShutterOpenAttr(VtValue(kOpen));
        camera.CreateShutterCloseAttr(VtValue(kClose));
    }
    return stage;
}

// The camera is Viewport's unless the stage moves it.
void compare(const std::string& what, const Build& build, const Build& camera = {}, double tolerance = 0.004)
{
    const GfVec3d eye(0.0, 0.0, 8.0);
    UsdStageRefPtr moving = make(build, true), still = make(build, false);
    Viewport blurred(moving, eye, kSamples, {}), frames(still, eye, 16, {});
    if (camera)
    {
        camera(moving);
        camera(still);
    }
    const Image image = blurred.at(0, 1.0).at("color");
    Image average(image.size(), 0.0f);
    for (int k = 0; k < kTimes; ++k)
    {
        const Image frame = frames.at(0, 1.0 + kOpen + (kClose - kOpen) * (k + 0.5) / kTimes).at("color");
        for (size_t i = 0; i < frame.size(); ++i)
            average[i] += frame[i] / float(kTimes);
    }
    const Image unmoved = frames.at(0, 1.0).at("color");
    const double off = difference(image, average), without = difference(unmoved, average);
    char text[128];
    std::snprintf(text, sizeof(text), ": off by %.5f, %.5f without blur", off, without);
    check(off < tolerance && without > 4.0 * off, what + text);
}

void fan(const UsdStageRefPtr& stage, const char* path)
{
    UsdGeomMesh mesh = quad(stage, path, 0.5f);
    mesh.CreatePointsAttr(VtValue(VtVec3fArray{{-0.15f, 0.0f, 0}, {0.15f, 0.0f, 0}, {0.15f, 2.0f, 0}, {-0.15f, 2.0f, 0}}));
}

}  // namespace

int main()
{
    compare("a mesh that slides", [](const UsdStageRefPtr& stage) {
        UsdGeomXformOp op = quad(stage, "/Quad", 0.5f).AddTranslateOp();
        op.Set(GfVec3d(-1.5, 0, 0), 0.0);
        op.Set(GfVec3d(1.5, 0.5, 0), 2.0);
    });
    compare("a mesh that turns back between samples", [](const UsdStageRefPtr& stage) {
        UsdGeomXformOp op = quad(stage, "/Quad", 0.5f).AddTranslateOp();
        op.Set(GfVec3d(-1.5, 0, 0), 0.0);
        op.Set(GfVec3d(1.0, 0, 0), 1.0);
        op.Set(GfVec3d(0.0, 1.5, 0), 2.0);
    });
    compare("a blade that spins half round", [](const UsdStageRefPtr& stage) {
        UsdGeomXform parent = UsdGeomXform::Define(stage, SdfPath("/Hub"));
        UsdGeomXformOp op = parent.AddRotateZOp();
        op.Set(0.0f, 0.0);
        op.Set(480.0f, 2.0);
        fan(stage, "/Hub/Blade");
    });
    compare("a mesh that changes shape, lit by its normals", [](const UsdStageRefPtr& stage) {
        UsdGeomMesh mesh = quad(stage, "/Quad", 0.8f);
        mesh.GetPointsAttr().Set(VtVec3fArray{{-2, -1, 0}, {0, -1, 0}, {0, 1, 0}, {-2, 1, 0}}, 0.0);
        mesh.GetPointsAttr().Set(VtVec3fArray{{0, -1, 0}, {2, -1, 1}, {2, 1.5f, 0}, {0, 1, 1}}, 2.0);
    });
    compare("a mesh of two materials that moves and changes shape", [](const UsdStageRefPtr& stage) {
        UsdGeomMesh mesh = quad(stage, "/Quad", 0.8f);
        mesh.GetFaceVertexCountsAttr().Set(VtIntArray{4, 4});
        mesh.GetFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 4, 3, 1, 2, 5, 4});
        mesh.GetPointsAttr().Set(VtVec3fArray{{-2, -1, 0}, {-1, -1, 0}, {0, -1, 0}, {-2, 1, 0}, {-1, 1, 0}, {0, 1, 0}}, 0.0);
        mesh.GetPointsAttr().Set(VtVec3fArray{{0, -1, 0}, {1, -1, 0}, {2, -1, 1}, {0, 1, 1}, {1, 1.5f, 0}, {2, 1, 0}}, 2.0);
        UsdGeomXformOp op = mesh.AddTranslateOp();
        op.Set(GfVec3d(0, -0.5, 0), 0.0);
        op.Set(GfVec3d(0, 0.5, 0), 2.0);
        UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Dark"));
        UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath("/Dark/Surface"));
        surface.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
        surface.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.05f, 0.2f, 0.1f));
        material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(
            UsdGeomSubset::CreateGeomSubset(mesh, TfToken("right"), UsdGeomTokens->face, {1}).GetPrim())
            .Bind(material);
    });
    {
        const Build cage = [](const UsdStageRefPtr& stage) {
            UsdGeomMesh mesh = quad(stage, "/Quad", 1.0f);
            mesh.GetSubdivisionSchemeAttr().Set(UsdGeomTokens->catmullClark);
            mesh.GetPointsAttr().Set(VtVec3fArray{{-2, -1, 0}, {0, -1, 0}, {0, 1, 0}, {-2, 1, 0}}, 0.0);
            mesh.GetPointsAttr().Set(VtVec3fArray{{0, -1, 0}, {2, -1, 0}, {2, 1, 0}, {0, 1, 0}}, 2.0);
        };
        compare("a subdivision surface", cage);
    }
    // Its points come from a computation, not from the mesh: without one that is run there is no
    // mesh at all, and the stills are as empty as the blurred image.
    compare("a skinned mesh, one joint pulling its right side", [](const UsdStageRefPtr& stage) {
        UsdSkelRoot::Define(stage, SdfPath("/Root"));
        const VtTokenArray joints{TfToken("held"), TfToken("pulled")};
        const VtMatrix4dArray identities{GfMatrix4d(1.0), GfMatrix4d(1.0)};
        UsdSkelSkeleton skeleton = UsdSkelSkeleton::Define(stage, SdfPath("/Root/Skeleton"));
        skeleton.CreateJointsAttr(VtValue(joints));
        skeleton.CreateBindTransformsAttr(VtValue(identities));
        skeleton.CreateRestTransformsAttr(VtValue(identities));
        UsdSkelAnimation animation = UsdSkelAnimation::Define(stage, SdfPath("/Root/Animation"));
        animation.CreateJointsAttr(VtValue(joints));
        animation.CreateRotationsAttr(VtValue(VtQuatfArray{GfQuatf(1.0f), GfQuatf(1.0f)}));
        animation.CreateScalesAttr(VtValue(VtVec3hArray{GfVec3h(1.0f), GfVec3h(1.0f)}));
        animation.CreateTranslationsAttr().Set(VtVec3fArray{{0, 0, 0}, {-1, -1, 0}}, 0.0);
        animation.GetTranslationsAttr().Set(VtVec3fArray{{0, 0, 0}, {2, 1.5f, 0}}, 2.0);
        UsdSkelBindingAPI::Apply(skeleton.GetPrim()).CreateAnimationSourceRel().AddTarget(SdfPath("/Root/Animation"));
        UsdSkelBindingAPI binding = UsdSkelBindingAPI::Apply(quad(stage, "/Root/Quad", 0.8f).GetPrim());
        binding.CreateSkeletonRel().AddTarget(SdfPath("/Root/Skeleton"));
        binding.CreateJointIndicesPrimvar(false, 1).Set(VtIntArray{0, 1, 1, 0});
        binding.CreateJointWeightsPrimvar(false, 1).Set(VtFloatArray{1, 1, 1, 1});
    });
    compare("a curve", [](const UsdStageRefPtr& stage) {
        UsdGeomBasisCurves curves = UsdGeomBasisCurves::Define(stage, SdfPath("/Curve"));
        curves.CreateCurveVertexCountsAttr(VtValue(VtIntArray{4}));
        curves.CreateWidthsAttr(VtValue(VtFloatArray{0.4f}));
        curves.SetWidthsInterpolation(UsdGeomTokens->constant);
        curves.CreatePointsAttr().Set(VtVec3fArray{{-1, -2, 0}, {-1, -1, 0}, {-1, 1, 0}, {-1, 2, 0}}, 0.0);
        curves.GetPointsAttr().Set(VtVec3fArray{{1, -2, 0}, {2, -1, 0}, {0, 1, 0}, {1, 2, 0}}, 2.0);
    });
    compare("points by their velocities", [](const UsdStageRefPtr& stage) {
        UsdGeomPoints points = UsdGeomPoints::Define(stage, SdfPath("/Points"));
        // A sample a frame, as a simulation has them; the order of the points is another in the next
        // one, which only velocities can tell the way between.
        for (int f = 0; f < 3; ++f)
        {
            const float t = float(f - 1);
            const GfVec3f a(-1 + 2 * t, 0.8f, 0), b(1, -0.8f + 1.5f * t, 0), u(48, 0, 0), v(0, 36, 0);
            const VtVec3fArray at = f == 2 ? VtVec3fArray{b, a, a} : VtVec3fArray{a, b};
            const VtVec3fArray velocities = f == 2 ? VtVec3fArray{v, u, u} : VtVec3fArray{u, v};
            points.CreatePointsAttr().Set(at, double(f));
            points.CreateVelocitiesAttr().Set(velocities, double(f));
        }
        points.CreateWidthsAttr(VtValue(VtFloatArray{0.8f}));
        points.SetWidthsInterpolation(UsdGeomTokens->constant);
    });
    compare("instances by their velocities, spinning", [](const UsdStageRefPtr& stage) {
        UsdGeomPointInstancer instancer = UsdGeomPointInstancer::Define(stage, SdfPath("/Instancer"));
        fan(stage, "/Instancer/Blade");
        instancer.CreatePrototypesRel().AddTarget(SdfPath("/Instancer/Blade"));
        instancer.CreateProtoIndicesAttr(VtValue(VtIntArray{0, 0}));
        for (int f = 0; f < 3; ++f)
        {
            const double half = 75.0 * (f - 1) * M_PI / 180.0;
            const GfQuath turned(GfHalf(float(std::cos(half))), GfVec3h(0, 0, GfHalf(float(std::sin(half)))));
            instancer.CreatePositionsAttr().Set(VtVec3fArray{{-1, 0, 0}, {1, float(f - 1), 0}}, double(f));
            instancer.CreateVelocitiesAttr().Set(VtVec3fArray{{0, 0, 0}, {0, 24, 0}}, double(f));
            instancer.CreateOrientationsAttr().Set(VtQuathArray{turned, GfQuath(1)}, double(f));
            instancer.CreateAngularVelocitiesAttr().Set(VtVec3fArray{{0, 0, 24 * 150.0f}, {0, 0, 0}}, double(f));
        }
    });
    compare(
        "the camera",
        [](const UsdStageRefPtr& stage) {
            quad(stage, "/Near", 0.5f).AddTranslateOp().Set(GfVec3d(0.5, 0, 2));
            quad(stage, "/Far", 1.5f).AddTranslateOp().Set(GfVec3d(-1, 0, -3));
        },
        [](const UsdStageRefPtr& stage) {
            UsdGeomXformable camera(stage->GetPrimAtPath(SdfPath("/Camera")));
            camera.ClearXformOpOrder();
            UsdGeomXformOp move = camera.AddTranslateOp(), turn = camera.AddRotateYOp();
            move.Set(GfVec3d(-1, 0, 8), 0.0);
            move.Set(GfVec3d(1, 0.3, 8), 2.0);
            turn.Set(-10.0f, 0.0);
            turn.Set(12.0f, 2.0);
        });

    {
        const Build slide = [](const UsdStageRefPtr& stage) {
            UsdGeomXformOp op = quad(stage, "/Quad", 0.5f).AddTranslateOp();
            op.Set(GfVec3d(-1.5, 0, 0), 0.0);
            op.Set(GfVec3d(1.5, 0.5, 0), 2.0);
        };
        const GfVec3d eye(0.0, 0.0, 8.0);
        UsdStageRefPtr moving = make(slide, true), still = make(slide, false);
        Viewport blurred(moving, eye, 16, {}), frames(still, eye, 16, {});
        const auto open = blurred.at(0, 1.0), shut = frames.at(0, 1.0);
        check(open.at("elementId") == shut.at("elementId"), "ids show the frame's own moment");
        blurred.set("ucr:motionBlur", VtValue(false));
        checkSame(blurred.at(0, 1.0).at("color"), shut.at("color"), "ucr:motionBlur turns it off");
        blurred.set("ucr:motionBlur", VtValue(true));
        // Edits: the instance alone, without reading the scene again.
        blurred.at(0, 1.0);
        UsdGeomXformable quadXform(moving->GetPrimAtPath(SdfPath("/Quad")));
        bool resets = false;
        quadXform.GetOrderedXformOps(&resets)[0].Set(GfVec3d(1.5, -1.5, 0), 2.0);
        const Image edited = blurred.at(0, 1.0).at("color");
        UsdStageRefPtr again = UsdStage::Open(moving->Flatten());
        Viewport fresh(again, eye, 16, {});
        checkSame(edited, fresh.at(0, 1.0).at("color"), "an edited motion is that of a fresh scene");
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
