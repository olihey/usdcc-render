// Curves and points (docs/ARCHITECTURE.md §4.5) against the shapes they stand for, through
// UsdImagingGL, seen along -Z so that eye space is world space moved:
//  - a straight curve is a cylinder in every basis, a bent one a tube round its spline;
//  - a curve that widens is a cone, also in its normals; points are spheres;
//  - with normals a curve is a flat ribbon;
//  - primvars run along a curve, ids are its curves';
//  - pinned and periodic curves go where they should, broken ones are left out;
//  - an edit in a running viewport shows.
#include "viewport.h"

#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>

namespace {

constexpr double kEye = 8.0;
using Frame = std::map<std::string, Image>;

UsdStageRefPtr newStage()
{
    return UsdStage::CreateInMemory();
}

UsdGeomBasisCurves curves(const UsdStageRefPtr& stage, const VtVec3fArray& points, const VtIntArray& counts,
                          const TfToken& type, const TfToken& basis, const TfToken& wrap, const VtFloatArray& widths,
                          const TfToken& interpolation)
{
    UsdGeomBasisCurves c = UsdGeomBasisCurves::Define(stage, SdfPath("/Curves"));
    c.CreatePointsAttr().Set(points);
    c.CreateCurveVertexCountsAttr().Set(counts);
    c.CreateTypeAttr().Set(type);
    c.CreateBasisAttr().Set(basis);
    c.CreateWrapAttr().Set(wrap);
    c.CreateWidthsAttr().Set(widths);
    c.SetWidthsInterpolation(interpolation);
    return c;
}

GfVec3d pixel(const Frame& frame, const std::string& aov, size_t p)
{
    const float* v = &frame.at(aov)[p * 4];
    return GfVec3d(v[0], v[1], v[2]);
}

// World position at a pixel.
GfVec3d position(const Frame& frame, size_t p)
{
    return pixel(frame, "Peye", p) + GfVec3d(0, 0, kEye);
}

std::vector<size_t> hits(const Frame& frame)
{
    std::vector<size_t> all;
    for (size_t p = 0; p < kSize * kSize; ++p)
        if (frame.at("color")[p * 4 + 3] > 0.99f)
            all.push_back(p);
    return all;
}

// The largest value of error over the pixels the geometry covers, 1e9 without any.
double worst(const Frame& frame, const std::function<double(size_t)>& error)
{
    double most = 0.0;
    const std::vector<size_t> all = hits(frame);
    for (const size_t p : all)
        most = std::max(most, error(p));
    return all.empty() ? 1e9 : most;
}

std::string number(double x)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.5f", x);
    return text;
}

}  // namespace

int main()
{
    const GfVec3d eye(0, 0, kEye);
    const TfToken linear = UsdGeomTokens->linear, cubic = UsdGeomTokens->cubic;
    const TfToken open = UsdGeomTokens->nonperiodic, periodic = UsdGeomTokens->periodic, pinned = UsdGeomTokens->pinned;
    const TfToken constant = UsdGeomTokens->constant, varying = UsdGeomTokens->varying, vertex = UsdGeomTokens->vertex;
    const TfTokenVector along = {TfToken("primvars:along")};

    // One sample a pixel: its AOVs are of one point of the surface.
    for (const TfToken& basis : {TfToken(), UsdGeomTokens->bezier, UsdGeomTokens->bspline, UsdGeomTokens->catmullRom})
    {
        UsdStageRefPtr stage = newStage();
        VtVec3fArray points;
        VtFloatArray x;
        for (int i = 0; i < 7; ++i)
        {
            points.push_back(GfVec3f(float(i) - 3.0f, 0.0f, 0.0f));
            x.push_back(float(i) - 3.0f);
        }
        UsdGeomBasisCurves c = curves(stage, points, {7}, basis.IsEmpty() ? linear : cubic,
                                      basis.IsEmpty() ? UsdGeomTokens->bezier : basis, open, {1.0f}, constant);
        UsdGeomPrimvarsAPI(c).CreatePrimvar(TfToken("along"), SdfValueTypeNames->FloatArray, vertex).Set(x);
        Viewport view(stage, eye, 1, along);
        const Frame frame = view.at(0);
        const std::string name = basis.IsEmpty() ? "linear" : basis.GetString();
        const double off = worst(frame, [&](size_t p) {
            const GfVec3d q = position(frame, p);
            return std::abs(std::hypot(q[1], q[2]) - 0.5);
        });
        const double turned = worst(frame, [&](size_t p) {
            const GfVec3d q = position(frame, p);
            return (pixel(frame, "normal", p) - GfVec3d(0, q[1], q[2]) / 0.5).GetLength();
        });
        const double primvar = worst(frame, [&](size_t p) {
            return std::abs(pixel(frame, "primvars:along", p)[0] - position(frame, p)[0]);
        });
        check(off < 2e-3 && turned < 1e-2, name + ": a straight curve is a cylinder, off by " + number(off) +
              ", normals by " + number(turned));
        check(primvar < 1e-2, name + ": a vertex primvar runs along it, off by " + number(primvar));
    }
    {
        // A cone: radius 0.2 to 0.8 over a length of 4.
        UsdStageRefPtr stage = newStage();
        UsdGeomBasisCurves c =
            curves(stage, {GfVec3f(-2, 0, 0), GfVec3f(2, 0, 0)}, {2}, linear, UsdGeomTokens->bezier, open, {0.4f, 1.6f}, varying);
        UsdGeomPrimvarsAPI(c).CreatePrimvar(TfToken("along"), SdfValueTypeNames->FloatArray, varying).Set(VtFloatArray({0, 1}));
        Viewport view(stage, eye, 1, along);
        const Frame frame = view.at(0);
        const double slope = 0.15;
        double off = 0.0, turned = 0.0;
        size_t count = 0;
        for (const size_t p : hits(frame))
        {
            const GfVec3d q = position(frame, p);
            if (std::abs(q[0]) > 1.9)
                continue;  // the end
            const double r = std::hypot(q[1], q[2]);
            off = std::max(off, std::abs(r - (0.5 + slope * q[0])));
            turned = std::max(turned, (pixel(frame, "normal", p) - GfVec3d(-slope, q[1] / r, q[2] / r).GetNormalized()).GetLength());
            ++count;
        }
        check(count > 500 && off < 2e-2 && turned < 2e-2, "a curve that widens is a cone, off by " + number(off) +
              ", normals by " + number(turned));
    }
    {
        // A ring of Catmull-Rom segments, and the same points pinned: from the first to the last.
        VtVec3fArray points;
        // Turned a little: Embree lets rays through that run exactly in the plane between two
        // segments, as those of the pixels on the image's diagonals would.
        for (int i = 0; i < 8; ++i)
        {
            const double at = i * M_PI / 4 + 0.1;
            points.push_back(GfVec3f(float(2.0 * std::cos(at)), float(2.0 * std::sin(at)), 0.0f));
        }
        UsdStageRefPtr stage = newStage();
        UsdGeomBasisCurves c = curves(stage, points, {8}, cubic, UsdGeomTokens->catmullRom, periodic, {0.4f}, constant);
        Viewport view(stage, eye, 1, along);
        const Frame ring = view.at(0);
        const double off = worst(ring, [&](size_t p) {
            const GfVec3d q = position(ring, p);
            return std::abs(std::hypot(std::hypot(q[0], q[1]) - 2.0, q[2]) - 0.2);
        });
        const double turned = worst(ring, [&](size_t p) {
            const GfVec3d q = position(ring, p);
            const GfVec3d center = GfVec3d(q[0], q[1], 0).GetNormalized() * 2.0;
            return (pixel(ring, "normal", p) - (q - center).GetNormalized()).GetLength();
        });
        check(off < 0.04 && turned < 0.25, "a periodic curve is a ring, off by " + number(off) + ", normals by " + number(turned));

        c.GetWrapAttr().Set(pinned);
        const Frame arc = view.at(0);
        size_t gap = 0, both = 0;
        for (const size_t p : hits(ring))
        {
            const GfVec3d q = position(ring, p);
            const double angle = std::atan2(q[1], q[0]);
            const bool there = arc.at("color")[p * 4 + 3] > 0.99f;
            if (angle < -0.15 && angle > -M_PI / 4 + 0.15)
                gap += there;
            else if (angle > 0.3 || angle < -M_PI / 4 - 0.3)
                both += !there;
        }
        check(gap == 0 && both < 20, "pinned it reaches its end points and stays open");

        c.GetWidthsAttr().Set(VtFloatArray({0.8f}));
        check(hits(view.at(0)).size() > hits(arc).size() * 3 / 2, "an edited width shows");
        c.GetCurveVertexCountsAttr().Set(VtIntArray({4, 4}));
        c.CreatePointsAttr().Set(points);
        std::map<float, size_t> ids;
        const Frame two = view.at(0);
        for (const size_t p : hits(two))
            ++ids[two.at("elementId")[p * 4]];
        check(ids.size() == 2 && ids.count(0.0f) && ids.count(1.0f), "ids are the curves'");
        c.GetCurveVertexCountsAttr().Set(VtIntArray({4, 40}));
        ids.clear();
        const Frame broken = view.at(0);
        for (const size_t p : hits(broken))
            ++ids[broken.at("elementId")[p * 4]];
        check(ids.size() == 1 && ids.count(0.0f), "a curve without its points is left out");
    }
    {
        // A polyline's corner, seen from its side: nothing missing along either arm.
        UsdStageRefPtr stage = newStage();
        curves(stage, {GfVec3f(-2, -1, 0), GfVec3f(0, 1, 0), GfVec3f(2, -1, 0)}, {3}, linear, UsdGeomTokens->bezier, open, {0.8f},
               constant);
        Viewport view(stage, eye, 1, along);
        const Frame frame = view.at(0);
        size_t lit = 0, columns = 0;
        for (int x = 0; x < kSize; ++x)
        {
            int runs = 0;
            bool before = false;
            for (int y = 0; y < kSize; ++y)
            {
                const bool in = frame.at("color")[size_t(y * kSize + x) * 4 + 3] > 0.99f;
                runs += in && !before;
                lit += in;
                before = in;
            }
            columns += runs > 1;
        }
        check(lit > 500 && columns == 0, "a polyline has no gap at its corner");
    }
    {
        // A ribbon facing (0, 1, 1).
        UsdStageRefPtr stage = newStage();
        UsdGeomBasisCurves c = curves(stage, {GfVec3f(-2, 0, 0), GfVec3f(-1, 0, 0), GfVec3f(1, 0, 0), GfVec3f(2, 0, 0)}, {4},
                                      cubic, UsdGeomTokens->bezier, open, {1.0f}, constant);
        c.CreateNormalsAttr().Set(VtVec3fArray(4, GfVec3f(0, 1, 1)));
        c.SetNormalsInterpolation(vertex);
        Viewport view(stage, eye, 1, along);
        const Frame frame = view.at(0);
        const double off = worst(frame, [&](size_t p) {
            const GfVec3d q = position(frame, p);
            return std::max(std::abs(q[1] + q[2]), std::hypot(q[1], q[2]) - 0.5);
        });
        const double turned = worst(frame, [&](size_t p) {
            return (pixel(frame, "normal", p) - GfVec3d(0, 1, 1).GetNormalized()).GetLength();
        });
        check(off < 2e-3 && turned < 1e-3, "with normals it is a flat ribbon, off by " + number(off) + ", normals by " + number(turned));
    }
    {
        UsdStageRefPtr stage = newStage();
        UsdGeomPoints c = UsdGeomPoints::Define(stage, SdfPath("/Points"));
        const VtVec3fArray centers = {GfVec3f(-1.5f, 0, 0), GfVec3f(0, 1, -1), GfVec3f(1.5f, 0, 0.5f)};
        const VtFloatArray widths = {1.0f, 2.0f, 0.5f};
        c.CreatePointsAttr().Set(centers);
        c.CreateWidthsAttr().Set(widths);
        UsdGeomPrimvarsAPI(c).CreatePrimvar(TfToken("along"), SdfValueTypeNames->FloatArray, vertex).Set(VtFloatArray({10, 20, 30}));
        Viewport view(stage, eye, 1, along);
        const Frame frame = view.at(0);
        double off = 0.0, turned = 0.0;
        bool ids = true;
        size_t counts[3] = {0, 0, 0};
        for (const size_t p : hits(frame))
        {
            const int i = int(frame.at("elementId")[p * 4]);
            if (i < 0 || i > 2)
            {
                ids = false;
                continue;
            }
            ++counts[i];
            const GfVec3d out = position(frame, p) - GfVec3d(centers[size_t(i)]);
            const double r = 0.5 * widths[size_t(i)];
            off = std::max(off, std::abs(out.GetLength() - r));
            turned = std::max(turned, (pixel(frame, "normal", p) - out / r).GetLength());
            ids = ids && frame.at("primvars:along")[p * 4] == 10.0f * float(i + 1);
        }
        check(counts[0] && counts[1] && counts[2] && off < 2e-3 && turned < 1e-2,
              "points are spheres, off by " + number(off) + ", normals by " + number(turned));
        check(ids, "with their own ids and values");
    }
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
