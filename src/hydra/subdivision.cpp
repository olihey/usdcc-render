#include "hydra/subdivision.h"

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/work/loops.h>
#include <pxr/imaging/pxOsd/refinerFactory.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <opensubdiv/bfr/refinerSurfaceFactory.h>
#include <opensubdiv/bfr/surface.h>
#include <opensubdiv/bfr/surfaceFactoryCache.h>
#include <opensubdiv/bfr/tessellation.h>
#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyRefiner.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <shared_mutex>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

namespace Bfr = OpenSubdiv::Bfr;
namespace Far = OpenSubdiv::Far;

// What OpenSubdiv interpolates.
template <int N>
struct Element
{
    float v[N];

    void Clear() { std::fill(v, v + N, 0.0f); }
    void AddWithWeight(Element const& other, float weight)
    {
        for (int c = 0; c < N; ++c)
            v[c] += other.v[c] * weight;
    }
};

template <int N>
std::vector<Element<N>> ToElements(std::vector<float> const& values)
{
    std::vector<Element<N>> elements(values.size() / N);
    std::memcpy(elements.data(), values.data(), elements.size() * sizeof(Element<N>));
    return elements;
}

template <int N>
std::vector<float> ToFloats(std::vector<Element<N>> const& elements)
{
    std::vector<float> values(elements.size() * N);
    std::memcpy(values.data(), elements.data(), values.size() * sizeof(float));
    return values;
}

// A buffer of level 0 through all of them. interpolate(level, from, &to), and count(level).
template <int N, class Interpolate, class Count>
void Refine(int levels, std::vector<Element<N>>* buffer, Interpolate const& interpolate, Count const& count)
{
    for (int level = 1; level <= levels; ++level)
    {
        std::vector<Element<N>> next(size_t(count(level)));
        interpolate(level, *buffer, next);
        *buffer = std::move(next);
    }
}

template <int N>
void RefinePrimvar(Far::TopologyRefiner const& refiner, int channel, HdUcrCagePrimvar* primvar)
{
    using Elements = std::vector<Element<N>>;
    const Far::PrimvarRefiner interpolator(refiner);
    const int levels = refiner.GetMaxLevel();
    const auto vertices = [&](int level) { return refiner.GetLevel(level).GetNumVertices(); };
    Elements values = ToElements<N>(primvar->values);
    if (primvar->kind == HdUcrCagePrimvar::Kind::Vertex)
    {
        Refine(levels, &values, [&](int l, Elements const& from, Elements& to) { interpolator.Interpolate(l, from, to); },
               vertices);
        Elements limit(values.size());
        interpolator.Limit(values, limit);
        values = std::move(limit);
    }
    else if (primvar->kind == HdUcrCagePrimvar::Kind::Varying)
        Refine(levels, &values,
               [&](int l, Elements const& from, Elements& to) { interpolator.InterpolateVarying(l, from, to); }, vertices);
    else
    {
        Refine(levels, &values,
               [&](int l, Elements const& from, Elements& to) { interpolator.InterpolateFaceVarying(l, from, to, channel); },
               [&](int level) { return refiner.GetLevel(level).GetNumFVarValues(channel); });
        Elements limit(values.size());
        interpolator.LimitFaceVarying(values, limit, channel);
        values = std::move(limit);
    }
    primvar->values = ToFloats(values);
}

// Normals where the surface has a hard crease or corner, which no one normal a point can give.
class Normals
{
public:
    Normals(Far::TopologyLevel const& level, std::vector<Element<3>> const& points) : _level(level), _points(points) {}

    // Whether the faces around a point do not share one normal.
    bool IsHard(int vertex) const
    {
        if (_level.IsVertexInfSharp(vertex) && _level.GetVertexFaces(vertex).size() > 1)
            return true;
        for (const int edge : Range(_level.GetVertexEdges(vertex)))
            if (_IsHardEdge(edge))
                return true;
        return false;
    }

    // The mean over the faces around vertex that face reaches without crossing a hard edge.
    GfVec3f At(int vertex, int face) const
    {
        std::vector<int> reached = {face};
        GfVec3f sum(0.0f);
        for (size_t i = 0; i < reached.size(); ++i)
        {
            sum += _FaceNormal(reached[i]);
            for (const int edge : Range(_level.GetFaceEdges(reached[i])))
            {
                const auto ends = _level.GetEdgeVertices(edge);
                if ((ends[0] != vertex && ends[1] != vertex) || _IsHardEdge(edge))
                    continue;
                for (const int next : Range(_level.GetEdgeFaces(edge)))
                    if (std::find(reached.begin(), reached.end(), next) == reached.end())
                        reached.push_back(next);
            }
        }
        const float length = sum.GetLength();
        return length > 0.0f ? sum / length : GfVec3f(0.0f, 0.0f, 1.0f);
    }

private:
    // OpenSubdiv's index arrays, for range loops.
    struct Range
    {
        explicit Range(Far::ConstIndexArray const& a) : first(a.begin()), last(a.end()) {}
        const int* begin() const { return first; }
        const int* end() const { return last; }
        const int* first;
        const int* last;
    };

    bool _IsHardEdge(int edge) const { return _level.IsEdgeInfSharp(edge) && !_level.IsEdgeBoundary(edge); }
    // As long as the face is large.
    GfVec3f _FaceNormal(int face) const
    {
        const auto corners = _level.GetFaceVertices(face);
        const auto point = [&](int k) { return GfVec3f(_points[size_t(corners[k])].v); };
        return corners.size() == 4 ? GfCross(point(2) - point(0), point(3) - point(1))
                                   : GfCross(point(1) - point(0), point(2) - point(0));
    }

    Far::TopologyLevel const& _level;
    std::vector<Element<3>> const& _points;
};

// Whether the refiner may read the topology: it checks none of this itself.
bool IsReadable(PxOsdMeshTopology const& topology, size_t points, std::vector<HdUcrCagePrimvar> const& primvars)
{
    const bool loop = topology.GetScheme() == PxOsdOpenSubdivTokens->loop;
    const VtIntArray& counts = topology.GetFaceVertexCounts();
    const VtIntArray& indices = topology.GetFaceVertexIndices();
    size_t corners = 0;
    for (const int count : counts)
    {
        if (count < 3 || (loop && count != 3))
            return false;
        corners += size_t(count);
    }
    if (corners == 0 || corners != indices.size())
        return false;
    for (const int index : indices)
        if (index < 0 || size_t(index) >= points)
            return false;
    for (const HdUcrCagePrimvar& primvar : primvars)
        if (primvar.kind == HdUcrCagePrimvar::Kind::FaceVarying && primvar.indices.size() != corners)
            return false;
    return true;
}

// The face-varying channels of primvars, those with the same seams sharing one, and each one's; -1
// for other kinds.
std::vector<VtIntArray> Channels(std::vector<HdUcrCagePrimvar> const& primvars, std::vector<int>* channelOf)
{
    std::vector<VtIntArray> channels;
    channelOf->assign(primvars.size(), -1);
    for (size_t i = 0; i < primvars.size(); ++i)
    {
        if (primvars[i].kind != HdUcrCagePrimvar::Kind::FaceVarying)
            continue;
        const auto found = std::find(channels.begin(), channels.end(), primvars[i].indices);
        (*channelOf)[i] = int(found - channels.begin());
        if (found == channels.end())
            channels.push_back(primvars[i].indices);
    }
    return channels;
}

// The lengths of a cage's edges; per unit of distance from the eye, where that decides.
std::vector<float> EdgeLengths(Far::TopologyLevel const& cage, HdUcrRefinement const& refinement,
                               VtVec3fArray const& points)
{
    std::vector<float> lengths(size_t(cage.GetNumEdges()));
    for (size_t e = 0; e < lengths.size(); ++e)
    {
        const auto ends = cage.GetEdgeVertices(int(e));
        const GfVec3f a = points[size_t(ends[0])], b = points[size_t(ends[1])];
        lengths[e] = (a - b).GetLength();
        if (refinement.local)
        {
            const GfVec3d from = refinement.objectToWorld.Transform(GfVec3d(a));
            const GfVec3d along = refinement.objectToWorld.Transform(GfVec3d(b)) - from;
            const double t = GfDot(refinement.eye - from, along) / std::max(along.GetLengthSq(), 1e-30);
            const double distance = (from + along * std::clamp(t, 0.0, 1.0) - refinement.eye).GetLength();
            lengths[e] = float(lengths[e] / std::max(distance, 1e-9));
        }
    }
    return lengths;
}

// Into how many parts each edge of a cage is cut (HdUcrDicer).
std::vector<int> EdgeRates(SdfPath const& path, Far::TopologyLevel const& cage, HdUcrRefinement const& refinement,
                           std::vector<float> const& lengths, bool loop)
{
    constexpr int kMostParts = 1024;
    const float longest = lengths.empty() ? 0.0f : *std::max_element(lengths.begin(), lengths.end());
    const auto rates = [&](int level, float edgeLength) {
        std::vector<int> result(lengths.size());
        for (size_t e = 0; e < lengths.size(); ++e)
        {
            const float parts = edgeLength > 0.0f ? std::ceil(lengths[e] / edgeLength - 1e-3f) : 1.0f;
            result[e] = std::clamp(int(std::min(parts, float(kMostParts))), 1 << std::min(level, 10), kMostParts);
        }
        return result;
    };
    const auto triangles = [&](std::vector<int> const& r) {
        double sum = 0.0;
        for (int f = 0; f < cage.GetNumFaces(); ++f)
        {
            const auto edges = cage.GetFaceEdges(f);
            double mean = 0.0;
            for (int k = 0; k < edges.size(); ++k)
                mean += double(r[size_t(edges[k])]) / edges.size();
            sum += loop ? mean * mean : 0.5 * edges.size() * mean * mean;
        }
        return sum;
    };

    if (!(longest > 0.0f))
        return rates(0, 0.0f);
    float edgeLength = refinement.edgeLength;
    if (!(edgeLength > 0.0f) && refinement.triangles > 0)
        // Shorter by a fourth root of two a step, a fifth more triangles or so.
        for (float next = longest; triangles(rates(0, next)) <= double(refinement.triangles) &&
                                   next > longest / float(kMostParts);
             next *= 0.84f)
            edgeLength = next;
    int level = refinement.level;
    std::vector<int> result = rates(level, edgeLength);
    if (triangles(result) > double(kMaxSubdividedTriangles))
    {
        do
        {
            if (level > 0)
                --level;
            else if (edgeLength > 0.0f)
                edgeLength *= 1.19f;
            else
                break;
            result = rates(level, edgeLength);
        } while (triangles(result) > double(kMaxSubdividedTriangles));
        TF_WARN("usdcc Render: %s is refined less than asked for, to %.0f triangles", path.GetText(), triangles(result));
    }
    return result;
}

using CagePrimvars = std::vector<HdUcrCagePrimvar>;

// A part of a limit surface that is one cubic both ways, by its Bezier points: a regular face of four
// sides, or a square of an irregular one.
class Cubic
{
public:
    // Where it has to be known, of its square: a cubic is known by four of its points, each way.
    static constexpr int kPlaces = 16;
    static void Place(int k, float uv[2])
    {
        uv[0] = float(k % 4) / 3.0f;
        uv[1] = float(k / 4) / 3.0f;
    }

    // places are relative to origin, near to them, to have all digits for the shape.
    Cubic(float const (&places)[kPlaces][3], const float* origin)
    {
        std::copy_n(origin, 3, _origin);
        for (int k = 1; k < kPlaces; ++k)
            for (int x = 0; x < 3; ++x)
                _size = std::max(_size, std::abs(places[k][x] - places[0][x]));
        const auto bezier = [](float const (&p)[4], float (&b)[4]) {
            b[0] = p[0];
            b[1] = (-5.0f * p[0] + 18.0f * p[1] - 9.0f * p[2] + 2.0f * p[3]) / 6.0f;
            b[2] = (2.0f * p[0] - 9.0f * p[1] + 18.0f * p[2] - 5.0f * p[3]) / 6.0f;
            b[3] = p[3];
        };
        for (int x = 0; x < 3; ++x)
        {
            float rows[4][4], points[4][4];
            for (int v = 0; v < 4; ++v)
                bezier({places[v * 4][x], places[v * 4 + 1][x], places[v * 4 + 2][x], places[v * 4 + 3][x]}, rows[v]);
            for (int u = 0; u < 4; ++u)
            {
                float column[4];
                bezier({rows[0][u], rows[1][u], rows[2][u], rows[3][u]}, column);
                for (int v = 0; v < 4; ++v)
                    points[v][u] = column[v];
            }
            for (int v = 0; v < 4; ++v)
            {
                const float(&b)[4] = points[v];
                _rows[v][0][x] = b[0];
                _rows[v][1][x] = 3.0f * (b[1] - b[0]);
                _rows[v][2][x] = 3.0f * (b[0] - 2.0f * b[1] + b[2]);
                _rows[v][3][x] = b[3] - b[0] + 3.0f * (b[1] - b[2]);
            }
        }
    }

    // The places at wanted, by their number in uv, and the unit normals there. One is 0 where the surface
    // has next to no area, too little to tell its derivatives from rounding. The square starts at corner and
    // is one part of parts wide.
    void Evaluate(const float* uv, std::vector<int> const& wanted, GfVec3f* places, GfVec3f* facing,
                  GfVec2f const& corner = GfVec2f(0.0f), float parts = 1.0f) const
    {
        constexpr size_t kMany = 16;  // at a time, which compilers make vectors of
        const float least = 1e-5f * _size * _size;
        for (size_t first = 0; first < wanted.size(); first += kMany)
        {
            const size_t count = std::min(kMany, wanted.size() - first);
            float s[kMany], t[kMany];
            for (size_t i = 0; i < kMany; ++i)
            {
                const size_t from = size_t(wanted[first + std::min(i, count - 1)]);
                s[i] = (uv[from * 2] - corner[0]) * parts;
                t[i] = (uv[from * 2 + 1] - corner[1]) * parts;
            }
            float p[3][kMany] = {}, du[3][kMany] = {}, dv[3][kMany] = {};
            for (int v = 0; v < 4; ++v)
            {
                float weight[kMany], along[kMany];
                Weights(v, t, weight, along);
                for (int x = 0; x < 3; ++x)
                {
                    // Horner's rule in the power basis, for the row and its derivative.
                    const float a = _rows[v][0][x], b = _rows[v][1][x], c = _rows[v][2][x], d = _rows[v][3][x];
                    for (size_t i = 0; i < kMany; ++i)
                    {
                        const float row = ((d * s[i] + c) * s[i] + b) * s[i] + a;
                        const float rowU = (3.0f * d * s[i] + 2.0f * c) * s[i] + b;
                        p[x][i] += weight[i] * row;
                        du[x][i] += weight[i] * rowU;
                        dv[x][i] += along[i] * row;
                    }
                }
            }
            float n[3][kMany];
            for (size_t i = 0; i < kMany; ++i)
            {
                const float x = du[1][i] * dv[2][i] - du[2][i] * dv[1][i];
                const float y = du[2][i] * dv[0][i] - du[0][i] * dv[2][i];
                const float z = du[0][i] * dv[1][i] - du[1][i] * dv[0][i];
                const float length = std::sqrt(x * x + y * y + z * z);
                const float scale = length > least ? 1.0f / length : 0.0f;
                n[0][i] = x * scale;
                n[1][i] = y * scale;
                n[2][i] = z * scale;
            }
            for (size_t i = 0; i < count; ++i)
            {
                const size_t to = size_t(wanted[first + i]);
                places[to] = GfVec3f(p[0][i] + _origin[0], p[1][i] + _origin[1], p[2][i] + _origin[2]);
                facing[to] = GfVec3f(n[0][i], n[1][i], n[2][i]);
            }
        }
    }

private:
    // Of Bezier point k, at many places.
    template <size_t N>
    static void Weights(int k, float const (&t)[N], float (&w)[N], float (&along)[N])
    {
        for (size_t i = 0; i < N; ++i)
        {
            const float a = t[i], s = 1.0f - a;
            w[i] = k == 0 ? s * s * s : k == 1 ? 3.0f * a * s * s : k == 2 ? 3.0f * a * a * s : a * a * a;
            along[i] = 3.0f * (k == 0 ? -s * s : k == 1 ? s * s - 2.0f * a * s : k == 2 ? 2.0f * a * s - a * a : a * a);
        }
    }

    float _rows[4][4][3] = {};  // along v Bezier points, along u the powers
    float _origin[3] = {};
    float _size = 0.0f;
};

class Dicer final : public HdUcrDicer
{
public:
    using Surface = Bfr::Surface<float>;
    using Descriptor = Surface::PointDescriptor;
    using Cache = Bfr::SurfaceFactoryCacheThreaded<std::shared_mutex, std::shared_lock<std::shared_mutex>,
                                                   std::unique_lock<std::shared_mutex>>;

    Dicer(PxOsdTopologyRefinerSharedPtr refiner, HdUcrRefinement const& refinement)
        : _refiner(std::move(refiner)), _factory(*_refiner), _cage(_refiner->GetLevel(0)), _refinement(refinement)
    {
    }

    // Decides the cut; false when nothing is left of the mesh.
    bool Cut(SdfPath const& path, VtVec3fArray const& measured, bool loop, bool flat, bool keep, const Dicer* before)
    {
        _lengths = EdgeLengths(_cage, _refinement, measured);
        // Where edges get longer in turn, as on a tyre that rolls, a cut for each place would not do for the
        // next. So lengths there have been count too, less each time.
        if (before && before->_lengths.size() == _lengths.size())
            for (size_t e = 0; e < _lengths.size(); ++e)
                _lengths[e] = std::max(_lengths[e], 0.9f * before->_lengths[e]);
        _rates = EdgeRates(path, _cage, _refinement, _lengths, loop);
        // How long the parts were made, the longest of all for those of short edges.
        for (size_t e = 0; e < _lengths.size(); ++e)
            _longestPart = std::max(_longestPart, _lengths[e] / float(_rates[e]));

        // Where everything goes. The points of the cage come first, then those along its edges,
        // then those within its faces; those two faces share are made by one of them.
        const int faceCount = _cage.GetNumFaces();
        _faces.resize(size_t(faceCount));
        _vertexOwner.assign(size_t(_cage.GetNumVertices()), -1);
        _edgeOwner.assign(_rates.size(), -1);
        _edgeFirst.resize(_rates.size());
        _points = size_t(_cage.GetNumVertices());
        for (size_t e = 0; e < _rates.size(); ++e)
        {
            _edgeFirst[e] = _points;
            _points += size_t(_rates[e]) - 1;
        }
        for (int f = 0; f < faceCount; ++f)
        {
            Face& face = _faces[size_t(f)];
            face.inner = _points;
            face.triangle = _triangles;
            if (_cage.IsFaceHole(f) || !_factory.FaceHasLimitSurface(f))
                continue;
            const Bfr::Tessellation pattern = _Pattern(f);
            if (!pattern.IsValid())
                continue;
            face.used = true;
            _points += size_t(pattern.GetNumInteriorCoords());
            _triangles += size_t(pattern.GetNumFacets());
            for (const int v : _cage.GetFaceVertices(f))
                if (_vertexOwner[size_t(v)] < 0)
                    _vertexOwner[size_t(v)] = f;
            for (const int e : _cage.GetFaceEdges(f))
                if (_edgeOwner[size_t(e)] < 0)
                    _edgeOwner[size_t(e)] = f;
        }
        if (_triangles == 0)
            return false;

        // Sides of hard edges have normals of their own, and so have the faces of plain polygons.
        _hard = flat;
        for (int v = 0; v < _cage.GetNumVertices() && !_hard; ++v)
            _hard = _cage.IsVertexInfSharp(v) && _cage.GetVertexFaces(v).size() > 1;
        for (int e = 0; e < _cage.GetNumEdges() && !_hard; ++e)
            _hard = _cage.IsEdgeInfSharp(e) && !_cage.IsEdgeBoundary(e);

        if (keep)
        {
            _surfaces.resize(size_t(faceCount));
            WorkParallelForN(size_t(faceCount), [&](size_t begin, size_t end) {
                for (size_t f = begin; f < end; ++f)
                    if (_faces[f].used)
                        _factory.InitVertexSurface(int(f), &_surfaces[f]);
            }, 64);
            _FindSquares();
        }
        return true;
    }

    // The triangles, and the primvars on them.
    void Connect(std::vector<int> const& channelOf, CagePrimvars* primvars, ucr::MeshArrays* mesh) const
    {
        using Kind = HdUcrCagePrimvar::Kind;
        mesh->triangles.assign(_triangles * 3, 0);
        mesh->faceIds.assign(_triangles, 0);
        mesh->normalsPerCorner = _hard;
        std::vector<std::vector<float>> refined(primvars->size());
        for (size_t i = 0; i < refined.size(); ++i)
            refined[i].assign(((*primvars)[i].kind == Kind::FaceVarying ? _triangles * 3 : _points) *
                                  (*primvars)[i].width, 0.0f);
        WorkParallelForN(_faces.size(), [&](size_t begin, size_t end) {
            Surface vertex, varying, seamed;
            Piece piece;
            std::vector<float> patch, values;
            for (size_t f = begin; f < end; ++f)
            {
                const Face& face = _faces[f];
                if (!face.used)
                    continue;
                _Lay(int(f), true, &piece);
                const size_t count = piece.ids.size(), corners = piece.facets.size();
                for (size_t t = 0; t < corners / 3; ++t)
                    mesh->faceIds[face.triangle + t] = int(f);
                for (size_t c = 0; c < corners; ++c)
                    mesh->triangles[face.triangle * 3 + c] = uint32_t(piece.ids[size_t(piece.facets[c])]);

                for (size_t k = 0; k < primvars->size(); ++k)
                {
                    const HdUcrCagePrimvar& primvar = (*primvars)[k];
                    const int width = int(primvar.width);
                    Surface* from = primvar.kind == Kind::Vertex ? &vertex : primvar.kind == Kind::Varying ? &varying : &seamed;
                    if (primvar.kind == Kind::Vertex    ? !_factory.InitVertexSurface(int(f), from)
                        : primvar.kind == Kind::Varying ? !_factory.InitVaryingSurface(int(f), from)
                                                        : !_factory.InitFaceVaryingSurface(int(f), from, channelOf[k]))
                        continue;
                    patch.resize(size_t(from->GetNumPatchPoints()) * primvar.width);
                    from->PreparePatchPoints(primvar.values.data(), Descriptor(width), patch.data(), Descriptor(width));
                    values.resize(count * primvar.width);
                    for (size_t i = 0; i < count; ++i)
                        from->Evaluate(&piece.coords[i * 2], patch.data(), Descriptor(width), &values[i * primvar.width]);
                    if (primvar.kind == Kind::FaceVarying)
                        for (size_t c = 0; c < corners; ++c)
                            std::copy_n(&values[size_t(piece.facets[c]) * primvar.width], width,
                                        &refined[k][(face.triangle * 3 + c) * primvar.width]);
                    else
                        for (size_t i = 0; i < count; ++i)
                            if (piece.mine[i])
                                std::copy_n(&values[i * primvar.width], width,
                                            &refined[k][size_t(piece.ids[i]) * primvar.width]);
                }
            }
        }, 64);
        for (size_t i = 0; i < refined.size(); ++i)
            (*primvars)[i].values = std::move(refined[i]);
    }

    size_t PointCount() const override { return _points; }
    size_t NormalCount() const override { return _hard ? _triangles * 3 : _points; }
    size_t CagePointCount() const override { return size_t(_cage.GetNumVertices()); }

    void Evaluate(const float* cage, float* positions, float* normals) const override
    {
        // The points no face has.
        const auto clear = [&](size_t first, size_t count) {
            std::fill_n(positions + first * 3, count * 3, 0.0f);
            if (!_hard)
                std::fill_n(normals + first * 3, count * 3, 0.0f);
        };
        for (size_t v = 0; v < _vertexOwner.size(); ++v)
            if (_vertexOwner[v] < 0)
                clear(v, 1);
        for (size_t e = 0; e < _edgeOwner.size(); ++e)
            if (_edgeOwner[e] < 0)
                clear(_edgeFirst[e], size_t(_rates[e]) - 1);

        WorkParallelForN(_faces.size(), [&](size_t begin, size_t end) {
            Surface made;
            Piece piece;
            std::vector<float> patch;
            std::vector<GfVec3f> places, facing;
            std::vector<int> wanted, inSquare;
            std::vector<float> controls;
            for (size_t f = begin; f < end; ++f)
            {
                const Face& face = _faces[f];
                if (!face.used)
                    continue;
                const Surface* surface = _surfaces.empty() ? &made : &_surfaces[f];
                if (_surfaces.empty())
                    _factory.InitVertexSurface(int(f), &made);
                _Lay(int(f), _hard, &piece);
                const size_t count = piece.ids.size();
                places.resize(count);
                facing.resize(count);
                if (!surface->IsValid())
                {
                    std::fill(places.begin(), places.end(), GfVec3f(0.0f));
                    std::fill(facing.begin(), facing.end(), GfVec3f(0.0f));
                }
                else
                {
                    // What OpenSubdiv evaluates, for the first place that needs it.
                    patch.clear();
                    const auto prepare = [&] {
                        if (!patch.empty())
                            return;
                        patch.resize(size_t(surface->GetNumPatchPoints()) * 3);
                        surface->PreparePatchPoints(cage, Descriptor(3), patch.data(), Descriptor(3));
                    };
                    // Where it is regular, a face of four sides is one cubic, which is evaluated faster than by
                    // OpenSubdiv: that makes the weights of 16 points for every place.
                    const bool cubic = count > 24 && surface->IsRegular() &&
                                       _factory.GetFaceParameterization(int(f)).GetType() == Bfr::Parameterization::QUAD;
                    const auto evaluate = [&](size_t i) {
                        GfVec3f du, dv;
                        prepare();
                        surface->Evaluate(&piece.coords[i * 2], patch.data(), Descriptor(3), places[i].data(), du.data(),
                                          dv.data());
                        facing[i] = GfCross(du, dv);
                        if (facing[i].GetLength() > 1e-20f)
                            facing[i].Normalize();
                        else
                            facing[i] = GfVec3f(0.0f);
                        return facing[i] != GfVec3f(0.0f);
                    };
                    // What another face makes is needed here for the sides of hard edges only, and next to
                    // where the surface folds up.
                    wanted.clear();
                    for (size_t i = 0; i < count; ++i)
                        if (_hard || piece.mine[i])
                            wanted.push_back(int(i));
                    // The rest is OpenSubdiv's: near to irregular vertices, and where the surface folds up.
                    std::fill(facing.begin(), facing.end(), GfVec3f(0.0f));
                    if (!_firstSquare.empty())
                        _EvaluateSquares(f, *surface, cage, piece.coords.data(), wanted, places.data(), facing.data(), &controls,
                                         &inSquare);
                    else if (cubic)
                    {
                        prepare();
                        controls = patch;
                        for (size_t i = 0; i < controls.size(); ++i)
                            controls[i] -= patch[i % 3];
                        float at[Cubic::kPlaces][3], uv[2];
                        for (int k = 0; k < Cubic::kPlaces; ++k)
                        {
                            Cubic::Place(k, uv);
                            surface->Evaluate(uv, controls.data(), Descriptor(3), at[k]);
                        }
                        Cubic(at, patch.data()).Evaluate(piece.coords.data(), wanted, places.data(), facing.data());
                    }
                    bool whole = true;
                    for (const int i : wanted)
                        if (facing[size_t(i)] == GfVec3f(0.0f))
                            whole = evaluate(size_t(i)) && whole;
                    if (!whole)
                    {
                        if (!_hard)
                        {
                            for (size_t i = 0; i < count; ++i)
                                if (!piece.mine[i])
                                    evaluate(i);
                            _Lay(int(f), true, &piece);
                        }
                        // There its derivatives give no normal: its neighbours' will do.
                        for (size_t t = 0; t + 2 < piece.facets.size(); t += 3)
                        {
                            const int* facet = &piece.facets[t];
                            const GfVec3f sum = facing[size_t(facet[0])] + facing[size_t(facet[1])] + facing[size_t(facet[2])];
                            for (size_t c = 0; c < 3; ++c)
                                if (facing[size_t(facet[c])] == GfVec3f(0.0f) && sum.GetLength() > 0.0f)
                                    facing[size_t(facet[c])] = sum.GetNormalized();
                        }
                    }
                }
                for (size_t i = 0; i < count; ++i)
                    if (piece.mine[i])
                    {
                        std::copy_n(places[i].data(), 3, positions + size_t(piece.ids[i]) * 3);
                        if (!_hard)
                            std::copy_n(facing[i].data(), 3, normals + size_t(piece.ids[i]) * 3);
                    }
                if (_hard)
                    for (size_t c = 0; c < piece.facets.size(); ++c)
                        std::copy_n(facing[size_t(piece.facets[c])].data(), 3, normals + (face.triangle * 3 + c) * 3);
            }
        }, 64);
    }

    bool Fits(VtVec3fArray const& cage) const override
    {
        if (cage.size() != CagePointCount())
            return false;
        const std::vector<float> lengths = EdgeLengths(_cage, _refinement, cage);
        for (size_t e = 0; e < lengths.size(); ++e)
            if (!(lengths[e] <= kStretch * _longestPart * float(_rates[e])))
                return false;
        return true;
    }

private:
    static constexpr float kStretch = 1.5f;

    struct Face
    {
        bool used = false;
        size_t inner = 0, triangle = 0;
    };
    // The points of one face, those of the pattern: round the boundary first, from each corner along
    // its edge.
    struct Piece
    {
        std::vector<float> coords;
        std::vector<int> facets;
        std::vector<int> ids;    // of the points, in the mesh
        std::vector<char> mine;  // whether this face makes them
    };

    Bfr::Tessellation _Pattern(int f) const
    {
        const auto edges = _cage.GetFaceEdges(f);
        int few[8];
        std::vector<int> many;
        int* outer = few;
        if (edges.size() > 8)
        {
            many.resize(size_t(edges.size()));
            outer = many.data();
        }
        for (int k = 0; k < edges.size(); ++k)
            outer[k] = _rates[size_t(edges[k])];
        return Bfr::Tessellation(_factory.GetFaceParameterization(f), edges.size(), outer);
    }

    void _Lay(int f, bool facets, Piece* piece) const
    {
        const Bfr::Tessellation pattern = _Pattern(f);
        const size_t count = size_t(pattern.GetNumCoords());
        piece->coords.resize(count * 2);
        pattern.GetCoords(piece->coords.data());
        piece->facets.resize(facets ? size_t(pattern.GetNumFacets()) * 3 : 0);
        if (facets)
            pattern.GetFacets(piece->facets.data());
        piece->ids.resize(count);
        piece->mine.resize(count);
        size_t at = 0;
        const auto vertices = _cage.GetFaceVertices(f), edges = _cage.GetFaceEdges(f);
        for (int k = 0; k < vertices.size(); ++k)
        {
            const size_t v = size_t(vertices[k]), e = size_t(edges[k]);
            piece->ids[at] = int(v);
            piece->mine[at++] = _vertexOwner[v] == f;
            const bool forward = _cage.GetEdgeVertices(int(e))[0] == vertices[k], own = _edgeOwner[e] == f;
            for (int i = 1; i < _rates[e]; ++i)
            {
                piece->ids[at] = int(_edgeFirst[e]) + (forward ? i : _rates[e] - i) - 1;
                piece->mine[at++] = own;
            }
        }
        std::iota(piece->ids.begin() + std::ptrdiff_t(at), piece->ids.end(), int(_faces[size_t(f)].inner));
        std::fill(piece->mine.begin() + std::ptrdiff_t(at), piece->mine.end(), char(1));
    }

    // The squares of faces that are one cubic each, by trying: whole faces that are regular, and of the others
    // what a few steps of halving find. What the cage's points have to do with a square's places depends on
    // how they are connected alone, and is the same for most faces.
    void _FindSquares()
    {
        std::map<std::vector<float>, uint32_t> known;
        std::vector<float> weights;
        _firstSquare.assign(_faces.size() + 1, 0);
        for (size_t f = 0; f < _faces.size(); ++f)
        {
            _firstSquare[f] = uint32_t(_squares.size());
            if (!_faces[f].used || !_surfaces[f].IsValid() ||
                _factory.GetFaceParameterization(int(f)).GetType() != Bfr::Parameterization::QUAD)
                continue;
            const size_t points = size_t(_Pattern(int(f)).GetNumCoords());
            const auto look = [&](auto const& self, GfVec2f corner, int parts) -> void {
                if (points / size_t(parts * parts) < 8)
                    return;
                if (_IsCubic(_surfaces[f], corner, float(parts), &weights))
                {
                    const auto [found, added] = known.emplace(weights, uint32_t(_weights.size()));
                    if (added)
                        _weights.push_back(weights);
                    _squares.push_back({corner, float(parts), found->second});
                }
                else if (parts < 8)
                    for (int k = 0; k < 4; ++k)
                        self(self, corner + GfVec2f(float(k % 2), float(k / 2)) / float(parts * 2), parts * 2);
            };
            look(look, GfVec2f(0.0f), 1);
        }
        _firstSquare.back() = uint32_t(_squares.size());
    }

    // weights gets those of the control points for each of the square's places.
    static bool _IsCubic(Surface const& surface, GfVec2f const& corner, float parts, std::vector<float>* weights)
    {
        const size_t count = size_t(surface.GetNumControlPoints());
        const auto at = [&](float u, float v, float* w) {
            const float uv[2] = {corner[0] + u / parts, corner[1] + v / parts};
            surface.EvaluateStencil(uv, w);
        };
        weights->assign(count * Cubic::kPlaces, 0.0f);
        for (int k = 0; k < Cubic::kPlaces; ++k)
        {
            float uv[2];
            Cubic::Place(k, uv);
            at(uv[0], uv[1], &(*weights)[size_t(k) * count]);
        }
        if (surface.IsRegular())
            return true;
        // Lagrange's polynomials of the four places say what a cubic would have elsewhere.
        const auto lagrange = [](float t, float (&l)[4]) {
            const float a = 3.0f * t, b = a - 1.0f, c = a - 2.0f, d = a - 3.0f;
            l[0] = -b * c * d / 6.0f;
            l[1] = a * c * d / 2.0f;
            l[2] = -a * b * d / 2.0f;
            l[3] = a * b * c / 6.0f;
        };
        std::vector<float> there(count);
        for (const auto& [u, v] : {std::pair(0.03f, 0.02f), std::pair(0.97f, 0.04f), std::pair(0.02f, 0.96f),
                                   std::pair(0.98f, 0.97f), std::pair(0.45f, 0.55f), std::pair(0.12f, 0.48f),
                                   std::pair(0.52f, 0.13f), std::pair(0.88f, 0.57f), std::pair(0.42f, 0.87f)})
        {
            at(u, v, there.data());
            float lu[4], lv[4];
            lagrange(u, lu);
            lagrange(v, lv);
            for (size_t c = 0; c < count; ++c)
            {
                float sum = 0.0f;
                for (size_t k = 0; k < Cubic::kPlaces; ++k)
                    sum += lu[k % 4] * lv[k / 4] * (*weights)[k * count + c];
                if (std::abs(sum - there[c]) > 3e-6f)
                    return false;
            }
        }
        return true;
    }

    void _EvaluateSquares(size_t f, Surface const& surface, const float* cage, const float* uv, std::vector<int> const& wanted,
                          GfVec3f* places, GfVec3f* facing, std::vector<float>* controls, std::vector<int>* inside) const
    {
        const uint32_t first = _firstSquare[f], last = _firstSquare[f + 1];
        if (first == last)
            return;
        const size_t count = size_t(surface.GetNumControlPoints());
        controls->resize(count * 3);
        surface.GatherControlPoints(cage, Descriptor(3), controls->data(), Descriptor(3));
        const float origin[3] = {(*controls)[0], (*controls)[1], (*controls)[2]};
        for (size_t i = 0; i < count * 3; ++i)
            (*controls)[i] -= origin[i % 3];
        for (uint32_t k = first; k < last; ++k)
        {
            const Square& square = _squares[k];
            const std::vector<int>* those = &wanted;
            if (square.parts > 1.0f)
            {
                inside->clear();
                const float width = 1.0f / square.parts;
                for (const int i : wanted)
                    if (uv[i * 2] >= square.corner[0] && uv[i * 2] <= square.corner[0] + width &&
                        uv[i * 2 + 1] >= square.corner[1] && uv[i * 2 + 1] <= square.corner[1] + width)
                        inside->push_back(i);
                those = inside;
            }
            if (those->empty())
                continue;
            float at[Cubic::kPlaces][3] = {};
            const float* weight = _weights[square.weights].data();
            for (auto& place : at)
                for (size_t c = 0; c < count; ++c, ++weight)
                    for (size_t x = 0; x < 3; ++x)
                        place[x] += *weight * (*controls)[c * 3 + x];
            Cubic(at, origin).Evaluate(uv, *those, places, facing, square.corner, square.parts);
        }
    }

    // A square of a face, from corner on and one part of parts wide, and the weights of its places.
    struct Square
    {
        GfVec2f corner;
        float parts;
        uint32_t weights;
    };

    const PxOsdTopologyRefinerSharedPtr _refiner;
    const Bfr::RefinerSurfaceFactory<Cache> _factory;
    const Far::TopologyLevel& _cage;
    const HdUcrRefinement _refinement;
    std::vector<float> _lengths;  // of the edges, for the cut
    std::vector<int> _rates;      // the parts of each edge
    float _longestPart = 0.0f;
    std::vector<Face> _faces;
    std::vector<int> _vertexOwner, _edgeOwner;
    std::vector<size_t> _edgeFirst;
    std::vector<Surface> _surfaces;  // of each face, when kept
    std::vector<Square> _squares;    // and what of it is cubic
    std::vector<uint32_t> _firstSquare;
    std::vector<std::vector<float>> _weights;
    size_t _points = 0, _triangles = 0;
    bool _hard = false;
};

}  // namespace

bool HdUcrSubdivide(SdfPath const& path, PxOsdMeshTopology const& topology, int level,
                    std::vector<HdUcrCagePrimvar>* primvars, ucr::MeshArrays* mesh)
{
    if (level < 1 || !IsReadable(topology, mesh->positions.size() / 3, *primvars))
        return false;

    // Each step makes four faces of one, after Catmull-Clark's first has made a quad of each corner.
    uint64_t triangles = topology.GetScheme() == PxOsdOpenSubdivTokens->loop
                             ? 4 * uint64_t(topology.GetFaceVertexCounts().size())
                             : 2 * uint64_t(topology.GetFaceVertexIndices().size());
    int levels = 1;
    for (; levels < level && triangles * 4 <= kMaxSubdividedTriangles; ++levels)
        triangles *= 4;
    if (levels < level)
        TF_WARN("usdcc Render: %s is refined %d times instead of %d, to %llu triangles", path.GetText(), levels, level,
                static_cast<unsigned long long>(triangles));

    std::vector<int> channelOf;
    const std::vector<VtIntArray> channels = Channels(*primvars, &channelOf);

    const PxOsdTopologyRefinerSharedPtr refiner = PxOsdRefinerFactory::Create(topology, channels, TfToken(path.GetString()));
    if (!refiner)
        return false;
    Far::TopologyRefiner::UniformOptions options(levels);
    options.fullTopologyInLastLevel = true;  // the limit needs it
    refiner->RefineUniform(options);
    const Far::TopologyLevel& last = refiner->GetLevel(levels);

    // The points, and the limit surface's tangents for its normals.
    std::vector<Element<3>> points = ToElements<3>(mesh->positions);
    const Far::PrimvarRefiner interpolator(*refiner);
    Refine(levels, &points,
           [&](int l, std::vector<Element<3>> const& from, std::vector<Element<3>>& to) { interpolator.Interpolate(l, from, to); },
           [&](int l) { return refiner->GetLevel(l).GetNumVertices(); });
    std::vector<Element<3>> limit(points.size()), along(points.size()), across(points.size());
    interpolator.Limit(points, limit, along, across);

    const Normals hardNormals(last, limit);
    const size_t vertexCount = limit.size();
    std::vector<GfVec3f> normals(vertexCount);
    std::vector<bool> hard(vertexCount);
    bool anyHard = false;
    for (size_t v = 0; v < vertexCount; ++v)
    {
        GfVec3f n = GfCross(GfVec3f(along[v].v), GfVec3f(across[v].v));
        const float length = n.GetLength();
        hard[v] = hardNormals.IsHard(int(v));
        anyHard = anyHard || hard[v];
        if (length > 0.0f)
            normals[v] = n / length;
        else if (const auto faces = last.GetVertexFaces(int(v)); faces.size() > 0)
            normals[v] = hardNormals.At(int(v), faces[0]);  // tangents that coincide
        else
            normals[v] = GfVec3f(0.0f, 0.0f, 1.0f);
    }

    for (size_t i = 0; i < primvars->size(); ++i)
    {
        HdUcrCagePrimvar& primvar = (*primvars)[i];
        switch (primvar.width)
        {
        case 1: RefinePrimvar<1>(*refiner, channelOf[i], &primvar); break;
        case 2: RefinePrimvar<2>(*refiner, channelOf[i], &primvar); break;
        case 3: RefinePrimvar<3>(*refiner, channelOf[i], &primvar); break;
        default: RefinePrimvar<4>(*refiner, channelOf[i], &primvar); break;
        }
    }

    // The refined faces as triangles, wound to the right whichever way the cage was.
    std::vector<int> faces;       // of each triangle, in the last level
    std::vector<int> corners;     // of its face, three a triangle
    mesh->positions = ToFloats(limit);
    mesh->triangles.clear();
    mesh->faceIds.clear();
    for (int f = 0; f < last.GetNumFaces(); ++f)
    {
        if (last.IsFaceHole(f))
            continue;
        int cage = f;
        for (int l = levels; l > 0; --l)
            cage = refiner->GetLevel(l).GetFaceParentFace(cage);
        const auto vertices = last.GetFaceVertices(f);
        for (int k = 1; k + 1 < vertices.size(); ++k)
        {
            faces.push_back(f);
            mesh->faceIds.push_back(cage);
            for (const int corner : {0, k, k + 1})
            {
                corners.push_back(corner);
                mesh->triangles.push_back(uint32_t(vertices[corner]));
            }
        }
    }

    mesh->normalsPerCorner = anyHard;
    mesh->normals.clear();
    mesh->normals.reserve(3 * (anyHard ? corners.size() : vertexCount));
    const auto append = [mesh](GfVec3f const& n) { mesh->normals.insert(mesh->normals.end(), n.data(), n.data() + 3); };
    if (anyHard)
        for (size_t c = 0; c < corners.size(); ++c)
        {
            const uint32_t v = mesh->triangles[c];
            append(hard[v] ? hardNormals.At(int(v), faces[c / 3]) : normals[v]);
        }
    else
        for (const GfVec3f& n : normals)
            append(n);

    for (size_t i = 0; i < primvars->size(); ++i)
    {
        HdUcrCagePrimvar& primvar = (*primvars)[i];
        if (primvar.kind != HdUcrCagePrimvar::Kind::FaceVarying)
            continue;
        std::vector<float> values;
        values.reserve(corners.size() * primvar.width);
        for (size_t c = 0; c < corners.size(); ++c)
        {
            const size_t index = size_t(last.GetFaceFVarValues(faces[c / 3], channelOf[i])[corners[c]]);
            const float* value = primvar.values.data() + index * primvar.width;
            values.insert(values.end(), value, value + primvar.width);
        }
        primvar.values = std::move(values);
    }
    return true;
}

std::shared_ptr<const HdUcrDicer> HdUcrDicer::Make(SdfPath const& path, PxOsdMeshTopology const& authored,
                                                   HdUcrRefinement const& refinement, VtVec3fArray const& measured,
                                                   bool keep, std::vector<HdUcrCagePrimvar>* primvars,
                                                   ucr::MeshArrays* mesh, HdUcrDicer const* before)
{
    if (!IsReadable(authored, measured.size(), *primvars))
        return nullptr;
    const bool loop = authored.GetScheme() == PxOsdOpenSubdivTokens->loop;
    const bool flat = !loop && authored.GetScheme() != PxOsdOpenSubdivTokens->catmullClark;
    PxOsdMeshTopology topology(flat ? PxOsdOpenSubdivTokens->bilinear : authored.GetScheme(), authored.GetOrientation(),
                               authored.GetFaceVertexCounts(), authored.GetFaceVertexIndices(),
                               authored.GetHoleIndices(), authored.GetSubdivTags());
    std::vector<int> channelOf;
    const std::vector<VtIntArray> channels = Channels(*primvars, &channelOf);
    PxOsdTopologyRefinerSharedPtr refiner = PxOsdRefinerFactory::Create(topology, channels, TfToken(path.GetString()));
    if (!refiner)
        return nullptr;
    auto dicer = std::make_shared<Dicer>(std::move(refiner), refinement);
    if (!dicer->Cut(path, measured, loop, flat, keep, static_cast<const Dicer*>(before)))
        return nullptr;
    dicer->Connect(channelOf, primvars, mesh);
    return dicer;
}

PXR_NAMESPACE_CLOSE_SCOPE
