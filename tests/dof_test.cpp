// Depth of field: how far a card out of focus spreads against what a thin lens gives, what is in focus
// stays sharp, and the AOVs of one sample stay those of a pinhole.
#include "viewport.h"

#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>

#include <string>

namespace {

constexpr double kEye = 8.0, kHalf = 0.12;
constexpr float kFocalLength = 50.0f;  // tenths of a world unit, so the lens is 5 / (2 f-stop)
constexpr int kSamples = 256;

struct Lens
{
    float fStop = 0.0f;
    float focus = 0.0f;
};

// A small card at a distance from the camera, off the centre of the image.
UsdStageRefPtr card(double distance, Lens lens)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    stage->SetTimeCodesPerSecond(24);
    const float s = float(kHalf), z = float(kEye - distance);
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Card"));
    mesh.CreatePointsAttr(VtValue(VtVec3fArray{{-s, -s, z}, {s, -s, z}, {s, s, z}, {-s, s, z}}));
    mesh.CreateFaceVertexCountsAttr(VtValue(VtIntArray{4}));
    mesh.CreateFaceVertexIndicesAttr(VtValue(VtIntArray{0, 1, 2, 3}));
    mesh.CreateSubdivisionSchemeAttr(VtValue(UsdGeomTokens->none));
    UsdGeomXformCommonAPI(mesh).SetTranslate(GfVec3d(0.1, -0.05, 0.0));
    UsdGeomCamera camera = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
    camera.CreateFocalLengthAttr(VtValue(kFocalLength));
    camera.CreateClippingRangeAttr(VtValue(GfVec2f(0.5f, 1000.0f)));
    if (lens.fStop > 0.0f)
    {
        camera.CreateFStopAttr(VtValue(lens.fStop));
        camera.CreateFocusDistanceAttr(VtValue(lens.focus));
    }
    return stage;
}

std::map<std::string, Image> render(const UsdStageRefPtr& stage, int samples = kSamples,
                                    const std::function<void(Viewport&)>& settings = {},
                                    const TfTokenVector& aovs = {HdAovTokens->depth, HdAovTokens->primId})
{
    Viewport viewport(stage, GfVec3d(0, 0, kEye), samples, aovs);
    if (settings)
        settings(viewport);
    return viewport.at(0);
}

// Coverage, its middle and its variance, in pixels.
struct Spread
{
    double area = 0.0, x = 0.0, y = 0.0, xx = 0.0, yy = 0.0;
};

Spread spread(const Image& image)
{
    Spread s;
    for (int p = 0; p < kSize * kSize; ++p)
    {
        const double a = image[size_t(p) * 4 + 3], x = p % kSize + 0.5, y = p / kSize + 0.5;
        s.area += a;
        s.x += a * x;
        s.y += a * y;
        s.xx += a * x * x;
        s.yy += a * y * y;
    }
    s.x /= s.area;
    s.y /= s.area;
    s.xx = s.xx / s.area - s.x * s.x;
    s.yy = s.yy / s.area - s.y * s.y;
    return s;
}

double most(const Image& a, const Image& b)
{
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        d = std::max(d, double(std::abs(a[i] - b[i])));
    return d;
}

std::string number(double v)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", v);
    return text;
}

// A disc of radius R has a variance of R^2 / 4 along each axis, and blurs add their variances.
void thinLens(const std::string& what, double distance, Lens lens)
{
    const Spread sharp = spread(render(card(distance, {})).at("color"));
    const Spread blurred = spread(render(card(distance, lens)).at("color"));
    const double pixels = std::sqrt(sharp.area) / (2.0 * kHalf);  // a world unit at the card
    const double radius = 0.1 * kFocalLength / (2.0 * lens.fStop) * std::abs(distance - lens.focus) / lens.focus * pixels;
    const double wanted = radius * radius / 4.0;
    const double x = blurred.xx - sharp.xx, y = blurred.yy - sharp.yy;
    const double tolerance = 0.03 * wanted + 0.05;
    check(std::abs(x - wanted) < tolerance && std::abs(y - wanted) < tolerance,
          what + " spreads by " + number(x) + " and " + number(y) + ", a thin lens by " + number(wanted));
    check(std::abs(blurred.area / sharp.area - 1.0) < 0.01, what + " covers as much");
    check(std::abs(blurred.x - sharp.x) < 0.1 && std::abs(blurred.y - sharp.y) < 0.1, what + " stays where it is");
}

}  // namespace

int main()
{
    thinLens("a card behind the focus", 8.0, {10.0f, 5.0f});
    thinLens("a card before the focus", 8.0, {10.0f, 14.0f});
    thinLens("a card with the focus before the near plane", 8.0, {120.0f, 0.4f});
    thinLens("a card with the focus on the near plane", 8.0, {100.0f, 0.5f});

    const Lens open{6.0f, 5.0f};
    const auto pinhole = render(card(8.0, {})), blurred = render(card(8.0, open));
    const Spread sharp = spread(pinhole.at("color"));
    const Spread focused = spread(render(card(8.0, {6.0f, 8.0f})).at("color"));
    check(std::abs(focused.xx - sharp.xx) < 0.05 && std::abs(focused.yy - sharp.yy) < 0.05, "a card in focus is sharp");
    check(most(pinhole.at("depth"), blurred.at("depth")) == 0.0 && most(pinhole.at("primId"), blurred.at("primId")) == 0.0,
          "depth and ids are the pinhole's");

    // With few samples a sharp one among them would stand out: the card's middle is as dark as it gets.
    {
        const Lens wide{2.0f, 4.0f};
        const double few = spread(render(card(8.0, wide), 4).at("color")).xx,
                     many = spread(render(card(8.0, wide), 1024).at("color")).xx;
        check(std::abs(few / many - 1.0) < 0.06, "four samples spread as 1024 do: " + number(few) + " and " + number(many));
    }

    // Off in every way there is. Not to the bit: Metal swaps its generic pipeline for the scene's
    // specialised one once that is compiled, at any sample, and the two round differently. A lens
    // that is on moves edge samples, each worth 1 / kSamples of a pixel.
    const auto same = [&](const std::string& what, const UsdStageRefPtr& stage, const std::function<void(Viewport&)>& settings) {
        const double apart = most(render(stage, kSamples, settings).at("color"), pinhole.at("color"));
        check(apart < 1e-5, what + " is a pinhole" + TfStringPrintf(", %.2e from it", apart));
    };
    same("a focus without an f-stop", card(8.0, {0.0f, 5.0f}), {});
    same("an f-stop without a focus", card(8.0, {6.0f, 0.0f}), {});
    same("ucr:depthOfField off", card(8.0, open), [](Viewport& v) { v.set("ucr:depthOfField", VtValue(false)); });
    same("disableDepthOfField", card(8.0, open),
         [](Viewport& v) { v.set(HdRenderSettingsPrimTokens->disableDepthOfField.GetText(), VtValue(true)); });

    // Edits are seen.
    {
        UsdStageRefPtr stage = card(8.0, open);
        Viewport viewport(stage, GfVec3d(0, 0, kEye), kSamples, {});
        const double before = spread(viewport.at(0).at("color")).xx;
        UsdGeomCamera(stage->GetPrimAtPath(SdfPath("/Camera"))).GetFocusDistanceAttr().Set(8.0f);
        const double after = spread(viewport.at(0).at("color")).xx;
        check(before > sharp.xx + 1.0 && std::abs(after - sharp.xx) < 0.05, "a new focus distance is seen");
    }

    // Frames shown meanwhile are sharp; what they settle to is not.
    {
        UsdStageRefPtr stage = card(8.0, {6.0f, 20.0f});
        Viewport viewport(stage, GfVec3d(0, 0, kEye), kSamples, {});
        viewport.set("ucr:interactiveDenoise", VtValue(true));
        viewport.at(0);
        viewport.at(0);
        UsdGeomCamera(stage->GetPrimAtPath(SdfPath("/Camera"))).GetFocusDistanceAttr().Set(5.0f);
        // The generic and the specialised pipeline round differently.
        check(most(viewport.at(0).at("color"), blurred.at("color")) < 1e-5, "the image after an interactive edit is blurred");
    }

    // Light path expressions blur as the image does, and the averages are of the image's samples.
    {
        const TfToken all("lpe:C.*[LO]");
        const auto images = render(card(8.0, open), 16, {}, {all});
        check(most(images.at(all.GetString()), images.at("color")) < 1e-4, "all paths are the image");
        double worst = 0.0;
        const Image &normal = images.at("normal"), &color = images.at("color");
        for (size_t i = 0; i < normal.size(); i += 4)
            worst = std::max(worst, std::abs(std::sqrt(double(normal[i] * normal[i] + normal[i + 1] * normal[i + 1] +
                                                              normal[i + 2] * normal[i + 2])) - color[i + 3]));
        check(worst < 1e-4, "normals are averaged over the lens");
    }

    // A lens on a camera that moves: both blurs, one over the other.
    {
        const auto moving = [&](Lens lens) {
            UsdStageRefPtr stage = card(8.0, lens);
            UsdGeomCamera camera = UsdGeomCamera::Get(stage, SdfPath("/Camera"));
            camera.CreateShutterOpenAttr(VtValue(0.0));
            camera.CreateShutterCloseAttr(VtValue(1.0));
            return stage;
        };
        const auto shot = [&](Lens lens) {
            UsdStageRefPtr stage = moving(lens);
            Viewport viewport(stage, GfVec3d(0, 0, kEye), kSamples, {});
            UsdAttribute matrix = stage->GetPrimAtPath(SdfPath("/Camera")).GetAttribute(TfToken("xformOp:transform"));
            matrix.Set(GfMatrix4d(1.0).SetTranslate(GfVec3d(0, 0, kEye)), 1.0);
            matrix.Set(GfMatrix4d(1.0).SetTranslate(GfVec3d(0.4, 0, kEye)), 2.0);
            return spread(viewport.at(0, 1.0).at("color"));
        };
        const Spread motion = shot({}), both = shot(open);
        const Spread lensAlone = spread(blurred.at("color"));
        const double wanted = lensAlone.xx - sharp.xx, x = both.xx - motion.xx, y = both.yy - motion.yy;
        check(motion.xx > sharp.xx + 1.0, "the moving camera blurs");
        check(std::abs(x - wanted) < 0.03 * wanted + 0.1 && std::abs(y - wanted) < 0.03 * wanted + 0.1,
              "a moving camera's lens adds " + number(x) + " and " + number(y) + ", a still one's " + number(wanted));
    }

    std::printf("%d failures\n", failures);
    return failures ? 1 : 0;
}
