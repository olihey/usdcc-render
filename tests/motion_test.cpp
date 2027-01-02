// Motion blur: an image with the shutter open is the average of still ones at times within it, for
// everything that can move. And what must not blur does not. MotionAPI's blur scale makes a prim move as if
// the shutter were open that many times as long, and its count of samples says how many keys what moves by
// a velocity and an acceleration gets.
#include "viewport.h"

#include <pxr/base/gf/quath.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/motionAPI.h>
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

// How far the image with the shutter open is from the average of stills, and how far the frame's own still is.
struct Off
{
    double blurred, still;
};

// The stills are of reference, at times that are scale times as far from the frame as the shutter's are.
// The camera is Viewport's unless the stage moves it.
Off measure(const Build& build, const Build& camera, const Build& reference, double scale)
{
    const GfVec3d eye(0.0, 0.0, 8.0);
    UsdStageRefPtr moving = make(build, true), still = make(reference, false);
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
        const Image frame = frames.at(0, 1.0 + scale * (kOpen + (kClose - kOpen) * (k + 0.5) / kTimes)).at("color");
        for (size_t i = 0; i < frame.size(); ++i)
            average[i] += frame[i] / float(kTimes);
    }
    const Image unmoved = frames.at(0, 1.0).at("color");
    return {difference(image, average), difference(unmoved, average)};
}

// reference: the scene the stills are of, build's own if there is none.
void compare(const std::string& what, const Build& build, const Build& camera = {}, double tolerance = 0.004,
             const Build& reference = {}, double scale = 1.0)
{
    const Off off = measure(build, camera, reference ? reference : build, scale);
    char text[128];
    std::snprintf(text, sizeof(text), ": off by %.5f, %.5f without blur", off.blurred, off.still);
    check(off.blurred < tolerance && off.still > 4.0 * off.blurred, what + text);
}

// The image of a scene with the shutter open.
Image opened(const Build& build)
{
    UsdStageRefPtr stage = make(build, true);
    Viewport viewport(stage, GfVec3d(0.0, 0.0, 8.0), 64, {});
    return viewport.at(0, 1.0).at("color");
}

// An image is that of the scene with as many keys as it should have, and not that of one with other keys.
void sameKeys(const std::string& what, const Image& image, const Image& same, const Image& other)
{
    const double off = difference(image, same), from = difference(image, other);
    char text[128];
    std::snprintf(text, sizeof(text), ": off by %.5f, %.5f from other keys", off, from);
    check(off < 0.001 && from > 0.004 && from > 8.0 * off, what + text);
}

void scaleBlur(const UsdPrim& prim, float scale)
{
    UsdGeomMotionAPI::Apply(prim).CreateMotionBlurScaleAttr(VtValue(scale));
}

// Where something thrown is, a part of a frame from the frame: it goes 4 to the right in a frame and
// up by a parabola.
GfVec3f thrownTo(double frames)
{
    return GfVec3f(float(4.0 * frames), float(12.0 * frames * frames), 0.0f);
}
constexpr float kFps = 24.0f;
const GfVec3f kThrownVelocity(4.0f * kFps, 0.0f, 0.0f), kThrownAcceleration(0.0f, 24.0f * kFps * kFps, 0.0f);
const GfVec3f kThrownFrom(-0.5f, -1.0f, 0.0f);

VtVec3fArray quadAt(const GfVec3f& middle)
{
    const float size = 0.5f;
    return {middle + GfVec3f(-size, -size, 0), middle + GfVec3f(size, -size, 0), middle + GfVec3f(size, size, 0),
            middle + GfVec3f(-size, size, 0)};
}

// A quad thrown by a velocity and an acceleration, with a count of samples where there is one, said on
// the quad or on its parent.
Build thrown(int count, bool onParent = false)
{
    return [=](const UsdStageRefPtr& stage) {
        UsdGeomXform::Define(stage, SdfPath("/Group"));
        UsdGeomMesh mesh = quad(stage, "/Group/Quad", 0.5f);
        mesh.GetPointsAttr().Set(quadAt(kThrownFrom));
        mesh.CreateVelocitiesAttr(VtValue(VtVec3fArray(4, kThrownVelocity)));
        mesh.CreateAccelerationsAttr(VtValue(VtVec3fArray(4, kThrownAcceleration)));
        if (count > 0)
            UsdGeomMotionAPI::Apply(onParent ? mesh.GetPrim().GetParent() : mesh.GetPrim())
                .CreateNonlinearSampleCountAttr(VtValue(count));
    };
}

// The same quad with its points said at even keys within the shutter.
Build thrownKeyed(int keys)
{
    return [=](const UsdStageRefPtr& stage) {
        UsdGeomXform::Define(stage, SdfPath("/Group"));
        UsdGeomMesh mesh = quad(stage, "/Group/Quad", 0.5f);
        for (int k = 0; k < keys; ++k)
        {
            const double frames = kOpen + (kClose - kOpen) * k / (keys - 1);
            mesh.GetPointsAttr().Set(quadAt(kThrownFrom + thrownTo(frames)), 1.0 + frames);
        }
    };
}

// Two instances of a quad: one thrown, by a velocity and an acceleration (keys 0) or by its positions at
// even keys, and one that stays.
Build thrownInstances(int count, int keys)
{
    return [=](const UsdStageRefPtr& stage) {
        UsdGeomPointInstancer instancer = UsdGeomPointInstancer::Define(stage, SdfPath("/Instancer"));
        quad(stage, "/Instancer/Quad", 0.5f);
        instancer.CreatePrototypesRel().AddTarget(SdfPath("/Instancer/Quad"));
        instancer.CreateProtoIndicesAttr(VtValue(VtIntArray{0, 0}));
        const GfVec3f stays(1.5f, -1.5f, 0.0f);
        for (int k = 0; k < keys; ++k)
        {
            const double frames = kOpen + (kClose - kOpen) * k / (keys - 1);
            instancer.CreatePositionsAttr().Set(VtVec3fArray{kThrownFrom + thrownTo(frames), stays}, 1.0 + frames);
        }
        if (keys == 0)
        {
            instancer.CreatePositionsAttr(VtValue(VtVec3fArray{kThrownFrom, stays}));
            instancer.CreateVelocitiesAttr(VtValue(VtVec3fArray{kThrownVelocity, GfVec3f(0.0f)}));
            instancer.CreateAccelerationsAttr(VtValue(VtVec3fArray{kThrownAcceleration, GfVec3f(0.0f)}));
        }
        if (count > 0)
            UsdGeomMotionAPI::Apply(instancer.GetPrim()).CreateNonlinearSampleCountAttr(VtValue(count));
    };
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
    // The joint turns at an even pace from sample to sample, so the points go round it, not straight.
    for (const bool subdivided : {false, true})
        compare(subdivided ? "a skinned subdivision surface a joint turns" : "a skinned mesh a joint turns",
                [subdivided](const UsdStageRefPtr& stage) {
                    UsdSkelRoot::Define(stage, SdfPath("/Root"));
                    const VtTokenArray joints{TfToken("turned")};
                    const VtMatrix4dArray identity{GfMatrix4d(1.0)};
                    UsdSkelSkeleton skeleton = UsdSkelSkeleton::Define(stage, SdfPath("/Root/Skeleton"));
                    skeleton.CreateJointsAttr(VtValue(joints));
                    skeleton.CreateBindTransformsAttr(VtValue(identity));
                    skeleton.CreateRestTransformsAttr(VtValue(identity));
                    UsdSkelAnimation animation = UsdSkelAnimation::Define(stage, SdfPath("/Root/Animation"));
                    animation.CreateJointsAttr(VtValue(joints));
                    animation.CreateScalesAttr(VtValue(VtVec3hArray{GfVec3h(1.0f)}));
                    animation.CreateTranslationsAttr(VtValue(VtVec3fArray{GfVec3f(0.0f)}));
                    for (int f = 0; f < 3; ++f)
                    {
                        const float half = float((f - 1) * 75.0 * M_PI / 180.0);
                        animation.CreateRotationsAttr().Set(
                            VtQuatfArray{GfQuatf(std::cos(half), GfVec3f(0, 0, std::sin(half)))}, double(f));
                    }
                    UsdSkelBindingAPI::Apply(skeleton.GetPrim())
                        .CreateAnimationSourceRel()
                        .AddTarget(SdfPath("/Root/Animation"));
                    UsdGeomMesh mesh = quad(stage, "/Root/Quad", 0.5f);
                    mesh.GetPointsAttr().Set(VtVec3fArray{{1, -0.6f, 0}, {2.2f, -0.6f, 0}, {2.2f, 0.6f, 0}, {1, 0.6f, 0}});
                    if (subdivided)
                        mesh.GetSubdivisionSchemeAttr().Set(UsdGeomTokens->catmullClark);
                    UsdSkelBindingAPI binding = UsdSkelBindingAPI::Apply(mesh.GetPrim());
                    binding.CreateSkeletonRel().AddTarget(SdfPath("/Root/Skeleton"));
                    binding.CreateJointIndicesPrimvar(false, 1).Set(VtIntArray{0, 0, 0, 0});
                    binding.CreateJointWeightsPrimvar(false, 1).Set(VtFloatArray{1, 1, 1, 1});
                }, {}, 0.002);
    compare("a curve", [](const UsdStageRefPtr& stage) {
        UsdGeomBasisCurves curves = UsdGeomBasisCurves::Define(stage, SdfPath("/Curve"));
        curves.CreateCurveVertexCountsAttr(VtValue(VtIntArray{4}));
        curves.CreateWidthsAttr(VtValue(VtFloatArray{0.4f}));
        curves.SetWidthsInterpolation(UsdGeomTokens->constant);
        curves.CreatePointsAttr().Set(VtVec3fArray{{-1, -2, 0}, {-1, -1, 0}, {-1, 1, 0}, {-1, 2, 0}}, 0.0);
        curves.GetPointsAttr().Set(VtVec3fArray{{1, -2, 0}, {2, -1, 0}, {0, 1, 0}, {1, 2, 0}}, 2.0);
    });
    const auto simulated = [](float blurScale) {
        return Build([blurScale](const UsdStageRefPtr& stage) {
            UsdGeomPoints points = UsdGeomPoints::Define(stage, SdfPath("/Points"));
            if (blurScale != 1.0f)
                scaleBlur(points.GetPrim(), blurScale);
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
    };
    compare("points by their velocities", simulated(1.0f));
    const auto spinning = [](float blurScale) {
        return Build([blurScale](const UsdStageRefPtr& stage) {
            UsdGeomPointInstancer instancer = UsdGeomPointInstancer::Define(stage, SdfPath("/Instancer"));
            if (blurScale != 1.0f)
                scaleBlur(instancer.GetPrim(), blurScale);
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
    };
    compare("instances by their velocities, spinning", spinning(1.0f));
    const Build nearAndFar = [](const UsdStageRefPtr& stage) {
        quad(stage, "/Near", 0.5f).AddTranslateOp().Set(GfVec3d(0.5, 0, 2));
        quad(stage, "/Far", 1.5f).AddTranslateOp().Set(GfVec3d(-1, 0, -3));
    };
    const auto cameraMoves = [](float blurScale) {
        return Build([blurScale](const UsdStageRefPtr& stage) {
            UsdGeomXformable camera(stage->GetPrimAtPath(SdfPath("/Camera")));
            camera.ClearXformOpOrder();
            UsdGeomXformOp move = camera.AddTranslateOp(), turn = camera.AddRotateYOp();
            move.Set(GfVec3d(-1, 0, 8), 0.0);
            move.Set(GfVec3d(1, 0.3, 8), 2.0);
            turn.Set(-10.0f, 0.0);
            turn.Set(12.0f, 2.0);
            if (blurScale != 1.0f)
                scaleBlur(camera.GetPrim(), blurScale);
        });
    };

    // MotionAPI's blur scale: what has one moves as if the shutter were open that many times as long, round
    // the frame. The stills are of the scene without it, at times that many times as far from the frame.
    {
        const auto slide = [](float blurScale) {
            return Build([blurScale](const UsdStageRefPtr& stage) {
                UsdGeomMesh mesh = quad(stage, "/Quad", 0.5f);
                UsdGeomXformOp op = mesh.AddTranslateOp();
                op.Set(GfVec3d(-1.5, 0, 0), 0.0);
                op.Set(GfVec3d(1.5, 0.5, 0), 2.0);
                if (blurScale != 1.0f)
                    scaleBlur(mesh.GetPrim(), blurScale);
            });
        };
        compare("a blur scale of a half, on a mesh that slides", slide(0.5f), {}, 0.004, slide(1.0f), 0.5);
        compare("a blur scale of two, on a mesh that slides", slide(2.0f), {}, 0.004, slide(1.0f), 2.0);
        {
            const Off frozen = measure(slide(0.0f), {}, slide(1.0f), 0.0), moving = measure(slide(0.0f), {}, slide(1.0f), 1.0);
            char text[128];
            std::snprintf(text, sizeof(text), ": off by %.5f from the still, %.5f from the blur", frozen.blurred, moving.blurred);
            check(frozen.blurred < 0.004 && moving.blurred > 4.0 * frozen.blurred,
                  std::string("a blur scale of nothing, on a mesh that slides") + text);
        }
        const auto changes = [](float blurScale) {
            return Build([blurScale](const UsdStageRefPtr& stage) {
                UsdGeomXform group = UsdGeomXform::Define(stage, SdfPath("/Group"));
                UsdGeomMesh mesh = quad(stage, "/Group/Quad", 0.8f);
                mesh.GetPointsAttr().Set(VtVec3fArray{{-2, -1, 0}, {0, -1, 0}, {0, 1, 0}, {-2, 1, 0}}, 0.0);
                mesh.GetPointsAttr().Set(VtVec3fArray{{0, -1, 0}, {2, -1, 1}, {2, 1.5f, 0}, {0, 1, 1}}, 2.0);
                if (blurScale != 1.0f)
                    scaleBlur(group.GetPrim(), blurScale);
            });
        };
        compare("a parent's blur scale of a half, on a mesh that changes shape", changes(0.5f), {}, 0.004, changes(1.0f), 0.5);
        const auto two = [](bool frozen) {
            return Build([frozen](const UsdStageRefPtr& stage) {
                UsdGeomMesh upper = quad(stage, "/Upper", 0.5f), lower = quad(stage, "/Lower", 0.5f);
                UsdGeomXformOp up = upper.AddTranslateOp(), low = lower.AddTranslateOp();
                up.Set(GfVec3d(-1.5, 1, 0), 0.0);
                up.Set(GfVec3d(1.5, 1, 0), 2.0);
                low.Set(GfVec3d(1.5, -1, 0), 0.0);
                low.Set(GfVec3d(-1.5, -1, 0), 2.0);
                if (frozen)
                    scaleBlur(upper.GetPrim(), 0.0f);
            });
        };
        const Build upperStill = [](const UsdStageRefPtr& stage) {
            quad(stage, "/Upper", 0.5f).AddTranslateOp().Set(GfVec3d(0, 1, 0));
            UsdGeomXformOp low = quad(stage, "/Lower", 0.5f).AddTranslateOp();
            low.Set(GfVec3d(1.5, -1, 0), 0.0);
            low.Set(GfVec3d(-1.5, -1, 0), 2.0);
        };
        compare("a blur scale of nothing on one of two", two(true), {}, 0.004, upperStill);
        compare("a blur scale of two, on points by their velocities", simulated(2.0f), {}, 0.004, simulated(1.0f), 2.0);
        compare("a blur scale of a half, on instances by their velocities", spinning(0.5f), {}, 0.004, spinning(1.0f), 0.5);
        const auto instanced = [](float blurScale) {
            return Build([blurScale](const UsdStageRefPtr& stage) {
                stage->CreateClassPrim(SdfPath("/Proto"));
                quad(stage, "/Proto/Quad", 0.5f);
                UsdGeomXform instance = UsdGeomXform::Define(stage, SdfPath("/Instance"));
                instance.GetPrim().GetReferences().AddInternalReference(SdfPath("/Proto"));
                instance.GetPrim().SetInstanceable(true);
                UsdGeomXformOp op = instance.AddTranslateOp();
                op.Set(GfVec3d(-1.5, 0, 0), 0.0);
                op.Set(GfVec3d(1.5, 0.5, 0), 2.0);
                // Another of the same, which slides and has a blur scale of nothing: in the stills it stays.
                UsdGeomXform other = UsdGeomXform::Define(stage, SdfPath("/Other"));
                other.GetPrim().GetReferences().AddInternalReference(SdfPath("/Proto"));
                other.GetPrim().SetInstanceable(true);
                UsdGeomXformOp otherOp = other.AddTranslateOp();
                if (blurScale != 1.0f)
                {
                    scaleBlur(instance.GetPrim(), blurScale);
                    scaleBlur(other.GetPrim(), 0.0f);
                    otherOp.Set(GfVec3d(1.5, -1.5, 0), 0.0);
                    otherOp.Set(GfVec3d(-1.5, -1.5, 0), 2.0);
                }
                else
                    otherOp.Set(GfVec3d(0, -1.5, 0));
            });
        };
        compare("blur scales of a half and of nothing, on two native instances", instanced(0.5f), {}, 0.004, instanced(1.0f),
                0.5);
        compare("a blur scale of a half, on the camera", nearAndFar, cameraMoves(0.5f), 0.004, nearAndFar, 0.5);
    }

    // MotionAPI's count of samples: what moves by a velocity and an acceleration gets that many even keys,
    // three where nothing is said. The image is that of the same points said at those keys.
    {
        const Image three = opened(thrownKeyed(3)), five = opened(thrownKeyed(5)), nine = opened(thrownKeyed(9));
        sameKeys("a thrown mesh, no count of samples", opened(thrown(0)), three, five);
        sameKeys("a thrown mesh, 5 samples", opened(thrown(5)), five, three);
        sameKeys("a thrown mesh, 9 samples", opened(thrown(9)), nine, three);
        sameKeys("a thrown mesh, 2 samples, which are 3", opened(thrown(2)), three, five);
        sameKeys("a thrown mesh, its parent's 5 samples", opened(thrown(5, true)), five, three);
        const Image instances3 = opened(thrownInstances(0, 3)), instances5 = opened(thrownInstances(0, 5));
        sameKeys("a thrown instance, no count of samples", opened(thrownInstances(0, 0)), instances3, instances5);
        sameKeys("a thrown instance, 5 samples", opened(thrownInstances(5, 0)), instances5, instances3);
    }

    compare("the camera", nearAndFar, cameraMoves(1.0f));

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
        scaleBlur(quadXform.GetPrim(), 0.5f);
        const Image scaled = blurred.at(0, 1.0).at("color");
        UsdStageRefPtr scaledAgain = UsdStage::Open(moving->Flatten());
        Viewport scaledFresh(scaledAgain, eye, 16, {});
        checkSame(scaled, scaledFresh.at(0, 1.0).at("color"), "a blur scale said later is that of a fresh scene");
        check(difference(scaled, edited) > 0.004, "and it changes the image");
    }
    {
        const GfVec3d eye(0.0, 0.0, 8.0);
        UsdStageRefPtr stage = make(thrown(0), true);
        Viewport viewport(stage, eye, 16, {});
        const Image before = viewport.at(0, 1.0).at("color");
        UsdGeomMotionAPI::Apply(stage->GetPrimAtPath(SdfPath("/Group/Quad"))).CreateNonlinearSampleCountAttr(VtValue(5));
        const Image after = viewport.at(0, 1.0).at("color");
        UsdStageRefPtr again = UsdStage::Open(stage->Flatten());
        Viewport fresh(again, eye, 16, {});
        checkSame(after, fresh.at(0, 1.0).at("color"), "a count of samples said later is that of a fresh scene");
        check(difference(after, before) > 0.004, "and it changes the image");
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
