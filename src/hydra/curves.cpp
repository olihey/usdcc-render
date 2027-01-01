#include "hydra/curves.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/tokens.h>

#include <algorithm>
#include <array>
#include <cmath>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// Straight pieces a cubic ribbon segment is made of.
constexpr int kRibbonSteps = 8;

enum class Basis
{
    Linear,
    Bezier,
    BSpline,
    CatmullRom,
};

struct Segment
{
    // Values of vertex primvars it is made from. -1 is a pinned curve's phantom end, its
    // neighbours continued in a line.
    std::array<int, 4> vertices;
    int varying[2];  // values of varying primvars at its ends
    int knots[2];    // its ends in the curve's order, counted over all curves
    int curve;
};

struct Segments
{
    std::vector<Segment> all;
    int knotCount = 0;
};

Segments MakeSegments(HdUcrCurveTopology const& topology, Basis basis, size_t pointCount)
{
    Segments result;
    const bool periodic = topology.wrap == HdTokens->periodic;
    const bool pinned = topology.wrap == HdTokens->pinned;
    const int step = basis == Basis::Bezier ? 3 : 1;
    int firstVertex = 0, firstVarying = 0;
    for (size_t curve = 0; curve < topology.counts.size(); ++curve)
    {
        const int n = topology.counts[curve];
        if (n < 0)
            break;
        int segments = 0;
        if (basis == Basis::Linear)
            segments = periodic ? (n > 2 ? n : 0) : n - 1;
        else if (periodic)
            segments = n >= 3 ? n / step : 0;
        else if (basis == Basis::Bezier)
            segments = n >= 4 ? (n - 4) / 3 + 1 : 0;
        else
            segments = pinned ? n - 1 : n - 3;
        segments = std::max(segments, 0);
        const int varying = periodic ? segments : segments + 1;

        const size_t before = result.all.size();
        bool valid = true;
        for (int s = 0; s < segments; ++s)
        {
            // The first of its four control points; linear segments are the middle two.
            const int first = basis == Basis::Linear || (pinned && basis != Basis::Bezier) ? s - 1 : s * step;
            Segment segment;
            for (int k = 0; k < 4; ++k)
            {
                int local = first + k;
                if (basis == Basis::Linear && (k == 0 || k == 3))
                    local = -1;
                else if (periodic)
                    local %= n;
                else if (local < 0 || local >= n)
                    local = -1;
                if (local >= 0)
                {
                    local += firstVertex;
                    const size_t point = topology.indices.empty() ? size_t(local)
                                         : size_t(local) < topology.indices.size()
                                             ? size_t(topology.indices[size_t(local)])
                                             : pointCount;
                    valid = valid && point < pointCount;
                    local = int(point);
                }
                segment.vertices[size_t(k)] = local;
            }
            segment.varying[0] = firstVarying + s;
            segment.varying[1] = firstVarying + (periodic ? (s + 1) % segments : s + 1);
            segment.knots[0] = result.knotCount + s;
            segment.knots[1] = result.knotCount + s + 1;
            segment.curve = int(curve);
            result.all.push_back(segment);
        }
        if (!valid)
            result.all.resize(before);
        else if (segments > 0)
            result.knotCount += segments + 1;
        firstVertex += n;
        firstVarying += varying;
    }
    return result;
}

// A value of up to four floats.
struct Value
{
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

Value Mix(Value const& a, float wa, Value const& b, float wb, Value const& c = Value(), float wc = 0.0f)
{
    Value r;
    for (int k = 0; k < 4; ++k)
        r.v[k] = a.v[k] * wa + b.v[k] * wb + c.v[k] * wc;
    return r;
}

// A segment's values of a vertex primvar, as Bezier control values. read(i) is value i.
template <class Read>
std::array<Value, 4> ToBezier(Segment const& segment, Basis basis, Read const& read)
{
    std::array<Value, 4> c;
    for (size_t k = 0; k < 4; ++k)
        if (segment.vertices[k] >= 0)
            c[k] = read(size_t(segment.vertices[k]));
    if (basis != Basis::Linear)
    {
        if (segment.vertices[0] < 0)
            c[0] = Mix(c[1], 2.0f, c[2], -1.0f);
        if (segment.vertices[3] < 0)
            c[3] = Mix(c[2], 2.0f, c[1], -1.0f);
    }
    const float third = 1.0f / 3.0f, sixth = 1.0f / 6.0f;
    switch (basis)
    {
    case Basis::Linear: return {c[1], Mix(c[1], 2.0f * third, c[2], third), Mix(c[1], third, c[2], 2.0f * third), c[2]};
    case Basis::Bezier: return c;
    case Basis::CatmullRom:
        return {c[1], Mix(c[1], 1.0f, c[2], sixth, c[0], -sixth), Mix(c[2], 1.0f, c[3], -sixth, c[1], sixth), c[2]};
    case Basis::BSpline:
        return {Mix(c[0], sixth, c[1], 4.0f * sixth, c[2], sixth), Mix(c[1], 2.0f * third, c[2], third),
                Mix(c[1], third, c[2], 2.0f * third), Mix(c[1], sixth, c[2], 4.0f * sixth, c[3], sixth)};
    }
    return c;
}

Value Read(HdUcrCurvePrimvar const& primvar, size_t index)
{
    Value r;
    if (index < primvar.count())
        std::copy_n(primvar.values.data() + index * primvar.width, std::min(primvar.width, 4u), r.v);
    return r;
}

// Any primvar of curves over a segment, as Bezier control values; those between points are linear.
std::array<Value, 4> OverSegment(HdUcrCurvePrimvar const& primvar, Segment const& segment, Basis basis)
{
    Value a, b;
    if (primvar.count() <= 1 || primvar.interpolation == HdPrimvarSchemaTokens->constant)
        a = b = Read(primvar, 0);
    else if (primvar.interpolation == HdPrimvarSchemaTokens->uniform)
        a = b = Read(primvar, size_t(segment.curve));
    else if (primvar.interpolation == HdPrimvarSchemaTokens->vertex)
        return ToBezier(segment, basis, [&](size_t i) { return Read(primvar, i); });
    else
    {
        a = Read(primvar, size_t(segment.varying[0]));
        b = Read(primvar, size_t(segment.varying[1]));
    }
    return {a, Mix(a, 2.0f / 3.0f, b, 1.0f / 3.0f), Mix(a, 1.0f / 3.0f, b, 2.0f / 3.0f), b};
}

// A Bezier segment's value, and its derivative, at t.
Value At(std::array<Value, 4> const& c, float t, Value* derivative = nullptr)
{
    const float s = 1.0f - t;
    Value r;
    for (int k = 0; k < 4; ++k)
    {
        r.v[k] = s * s * s * c[0].v[k] + 3.0f * s * s * t * c[1].v[k] + 3.0f * s * t * t * c[2].v[k] + t * t * t * c[3].v[k];
        if (derivative)
            derivative->v[k] = 3.0f * (s * s * (c[1].v[k] - c[0].v[k]) + 2.0f * s * t * (c[2].v[k] - c[1].v[k]) +
                                       t * t * (c[3].v[k] - c[2].v[k]));
    }
    return r;
}

bool Constant(HdUcrCurvePrimvar const& primvar)
{
    return primvar.interpolation == HdPrimvarSchemaTokens->constant || primvar.count() == 1;
}

// The primvar as mesh has it, its values still to come; false when nothing can be made of it.
bool Begin(HdUcrCurvePrimvar const& from, ucr::MeshArrays::Primvar* to)
{
    if (from.values.empty() || from.width < 1 || from.width > 4)
        return false;
    to->name = from.name;
    to->width = from.width;
    to->interpolation = UCR_PRIMVAR_VERTEX;
    if (Constant(from))
    {
        to->interpolation = UCR_PRIMVAR_CONSTANT;
        to->data.assign(from.values.begin(), from.values.begin() + from.width);
    }
    return true;
}

void Append(std::vector<float>* to, Value const& value, uint32_t width)
{
    to->insert(to->end(), value.v, value.v + width);
}

GfVec3f ToVec(Value const& value)
{
    return GfVec3f(value.v[0], value.v[1], value.v[2]);
}

void BuildRibbons(Segments const& segments, Basis basis, VtVec3fArray const& points, HdUcrCurvePrimvar const& widths,
                  HdUcrCurvePrimvar const& normals, std::vector<HdUcrCurvePrimvar> const& primvars, ucr::MeshArrays* mesh)
{
    const int steps = basis == Basis::Linear ? 1 : kRibbonSteps;
    mesh->doubleSided = true;
    mesh->normalsPerCorner = false;
    mesh->ribbons = true;
    for (const Segment& segment : segments.all)
    {
        const auto center = ToBezier(segment, basis, [&](size_t i) {
            Value r;
            std::copy_n(points[i].data(), 3, r.v);
            return r;
        });
        const auto width = OverSegment(widths, segment, basis);
        const auto normal = OverSegment(normals, segment, basis);
        const uint32_t first = uint32_t(mesh->positions.size() / 3);
        for (int i = 0; i <= steps; ++i)
        {
            const float t = float(i) / float(steps);
            Value derivative;
            const GfVec3f p = ToVec(At(center, t, &derivative));
            GfVec3f n = ToVec(At(normal, t));
            GfVec3f side = GfCross(ToVec(derivative), n);
            if (side.Normalize() < 1e-12f)
                side = GfVec3f(0.0f);
            // Upright on the ribbon, which need not be at a right angle to what is authored.
            GfVec3f up = GfCross(side, ToVec(derivative));
            if (up.Normalize() < 1e-12f)
                up = n.GetNormalized();
            const float half = 0.5f * At(width, t).v[0];
            for (const float sign : {-1.0f, 1.0f})
            {
                const GfVec3f q = p + side * (half * sign);
                mesh->positions.insert(mesh->positions.end(), q.data(), q.data() + 3);
                mesh->normals.insert(mesh->normals.end(), up.data(), up.data() + 3);
            }
        }
        for (int i = 0; i < steps; ++i)
        {
            const uint32_t a = first + uint32_t(i) * 2;
            for (const uint32_t v : {a, a + 1, a + 3, a, a + 3, a + 2})
                mesh->triangles.push_back(v);
            mesh->faceIds.insert(mesh->faceIds.end(), 2, segment.curve);
        }
    }
    for (const HdUcrCurvePrimvar& from : primvars)
    {
        ucr::MeshArrays::Primvar to;
        if (!Begin(from, &to))
            continue;
        if (to.interpolation == UCR_PRIMVAR_VERTEX)
            for (const Segment& segment : segments.all)
            {
                const auto values = OverSegment(from, segment, basis);
                for (int i = 0; i <= steps; ++i)
                    for (int side = 0; side < 2; ++side)
                        Append(&to.data, At(values, float(i) / float(steps)), from.width);
            }
        mesh->primvars.push_back(std::move(to));
    }
}

}  // namespace

bool HdUcrBuildCurves(HdUcrCurveTopology const& topology, VtVec3fArray const& points,
                      HdUcrCurvePrimvar const& widths, HdUcrCurvePrimvar const& normals,
                      std::vector<HdUcrCurvePrimvar> const& primvars, ucr::MeshArrays* mesh)
{
    Basis basis = Basis::Linear;
    if (topology.type != HdTokens->linear)
        basis = topology.basis == HdTokens->bezier    ? Basis::Bezier
                : topology.basis == HdTokens->bspline ? Basis::BSpline
                                                      : Basis::CatmullRom;
    const Segments segments = MakeSegments(topology, basis, points.size());
    if (segments.all.empty())
        return false;
    if (!normals.values.empty() && normals.width == 3)
    {
        BuildRibbons(segments, basis, points, widths, normals, primvars, mesh);
        return true;
    }

    // Control points of a curve's segments follow each other, an end being the next one's start:
    // that is how the acceleration structure knows them to be connected.
    mesh->segmentControls = basis == Basis::Linear ? 2 : 4;
    mesh->controls.reserve((segments.all.size() * (mesh->segmentControls - 1) + topology.counts.size()) * 4);
    mesh->segments.reserve(segments.all.size());
    mesh->triangles.reserve(segments.all.size() * 3);
    mesh->faceIds.reserve(segments.all.size());
    int previousKnot = -1;
    for (const Segment& segment : segments.all)
    {
        auto control = ToBezier(segment, basis, [&](size_t i) {
            Value r;
            std::copy_n(points[i].data(), 3, r.v);
            return r;
        });
        const auto width = OverSegment(widths, segment, basis);
        for (size_t k = 0; k < 4; ++k)
            control[k].v[3] = std::max(0.5f * width[k].v[0], 0.0f);
        const bool connected = segment.knots[0] == previousKnot;
        for (size_t k = connected ? 1 : 0; k < 4; ++k)
            if (mesh->segmentControls == 4 || k == 0 || k == 3)
                Append(&mesh->controls, control[k], 4);
        previousKnot = segment.knots[1];
        mesh->segments.push_back(uint32_t(mesh->controls.size() / 4 - mesh->segmentControls));
        const uint32_t a = uint32_t(segment.knots[0]), b = uint32_t(segment.knots[1]);
        mesh->triangles.insert(mesh->triangles.end(), {a, b, b});
        mesh->faceIds.push_back(segment.curve);
    }
    for (const HdUcrCurvePrimvar& from : primvars)
    {
        ucr::MeshArrays::Primvar to;
        if (!Begin(from, &to))
            continue;
        if (to.interpolation == UCR_PRIMVAR_VERTEX)
        {
            to.data.resize(size_t(segments.knotCount) * from.width);
            for (const Segment& segment : segments.all)
            {
                const auto values = OverSegment(from, segment, basis);
                std::copy_n(values[0].v, from.width, to.data.data() + size_t(segment.knots[0]) * from.width);
                std::copy_n(values[3].v, from.width, to.data.data() + size_t(segment.knots[1]) * from.width);
            }
        }
        mesh->primvars.push_back(std::move(to));
    }
    return true;
}

bool HdUcrBuildPoints(VtVec3fArray const& points, HdUcrCurvePrimvar const& widths,
                      std::vector<HdUcrCurvePrimvar> const& primvars, ucr::MeshArrays* mesh)
{
    // A sphere is a curve with round ends and next to no length. Straight ones are traced about six
    // times as fast as cubic ones.
    mesh->spheres = true;
    mesh->segmentControls = 2;
    mesh->controls.reserve(points.size() * 8);
    for (size_t i = 0; i < points.size(); ++i)
    {
        const float radius = std::max(0.5f * Read(widths, Constant(widths) ? 0 : i).v[0], 0.0f);
        for (const float end : {-0.5f, 0.5f})
        {
            mesh->controls.insert(mesh->controls.end(), points[i].data(), points[i].data() + 3);
            mesh->controls[mesh->controls.size() - 3] += radius * 1e-3f * end;
            mesh->controls.push_back(radius);
        }
        mesh->segments.push_back(uint32_t(i * 2));
        mesh->triangles.insert(mesh->triangles.end(), 3, uint32_t(i));
        mesh->faceIds.push_back(int32_t(i));
    }
    for (const HdUcrCurvePrimvar& from : primvars)
    {
        ucr::MeshArrays::Primvar to;
        if (!Begin(from, &to))
            continue;
        if (to.interpolation == UCR_PRIMVAR_VERTEX)
        {
            if (from.count() != points.size())
                continue;
            to.data = from.values;
        }
        mesh->primvars.push_back(std::move(to));
    }
    return !points.empty();
}

PXR_NAMESPACE_CLOSE_SCOPE
