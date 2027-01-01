// The command ucr:readScene, with which an application renders on a thread of its own (usdcc NPR): the next
// render pass only reads the scene, and those after it render what it read until the next command.
#include "viewport.h"

namespace {

UsdStageRefPtr makeStage(const GfVec3f& color, double x)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdGeomSphere sphere = UsdGeomSphere::Define(stage, SdfPath("/Ball"));
    sphere.CreateDisplayColorAttr().Set(VtVec3fArray{color});
    sphere.AddTranslateOp().Set(GfVec3d(x, 0, 0));
    return stage;
}

void change(const UsdStageRefPtr& stage, const GfVec3f& color, double x)
{
    const UsdGeomSphere sphere(stage->GetPrimAtPath(SdfPath("/Ball")));
    sphere.GetDisplayColorAttr().Set(VtVec3fArray{color});
    sphere.GetPrim().GetAttribute(TfToken("xformOp:translate")).Set(GfVec3d(x, 0, 0));
}

}  // namespace

int main()
{
    const GfVec3f red(0.8f, 0.1f, 0.1f), blue(0.1f, 0.1f, 0.8f);
    const auto before = Viewport(makeStage(red, 0.0)).at(0);
    const auto after = Viewport(makeStage(blue, 1.0)).at(0);
    check(most(before, after) > 0.1, "the two scenes look different");

    const UsdStageRefPtr stage = makeStage(red, 0.0);
    Viewport viewport(stage);
    checkSame(viewport.at(0), before, "the scene as it is, without the command");
    check(!viewport.command("ucr:noSuchCommand"), "other commands fail");

    check(viewport.command("ucr:readScene"), "the command is known");
    checkSame(viewport.at(0), before, "the pass that reads leaves the picture");
    change(stage, blue, 1.0);
    checkSame(viewport.at(0), before, "a change is not seen");
    stage->RemovePrim(SdfPath("/Ball"));
    checkSame(viewport.at(0), before, "nor that the prim is gone");

    // Every change since the last time is in what is read next.
    UsdGeomSphere::Define(stage, SdfPath("/Ball")).AddTranslateOp();
    UsdGeomSphere(stage->GetPrimAtPath(SdfPath("/Ball"))).CreateDisplayColorAttr();
    change(stage, blue, 1.0);
    check(viewport.command("ucr:readScene"), "the command again");
    checkSame(viewport.at(0), before, "the pass that reads leaves the picture again");
    checkSame(viewport.at(0), after, "then the scene is the one that was read");
    return failures > 0;
}
