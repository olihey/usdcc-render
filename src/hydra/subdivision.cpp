#include "hydra/subdivision.h"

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
#include <mutex>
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

// Into how many parts each edge of a cage is cut (HdUcrDice).
std::vector<int> EdgeRates(SdfPath const& path, Far::TopologyLevel const& cage, HdUcrRefinement const& refinement,
                           VtVec3fArray const& points, bool loop)
{
    constexpr int kMostParts = 1024;
    std::vector<float> lengths(size_t(cage.GetNumEdges()));  // of distance, where that decides
    float longest = 0.0f;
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
        longest = std::max(longest, lengths[e]);
    }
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

bool HdUcrDice(SdfPath const& path, PxOsdMeshTopology const& authored, HdUcrRefinement const& refinement,
               VtVec3fArray const& measured, std::vector<HdUcrCagePrimvar>* primvars, ucr::MeshArrays* mesh)
{
    using Surface = Bfr::Surface<float>;
    using Descriptor = Surface::PointDescriptor;
    using Kind = HdUcrCagePrimvar::Kind;
    const size_t cagePoints = mesh->positions.size() / 3;
    if (measured.size() != cagePoints || !IsReadable(authored, cagePoints, *primvars))
        return false;
    const bool flat = authored.GetScheme() != PxOsdOpenSubdivTokens->catmullClark &&
                      authored.GetScheme() != PxOsdOpenSubdivTokens->loop;
    PxOsdMeshTopology topology(flat ? PxOsdOpenSubdivTokens->bilinear : authored.GetScheme(), authored.GetOrientation(),
                               authored.GetFaceVertexCounts(), authored.GetFaceVertexIndices(),
                               authored.GetHoleIndices(), authored.GetSubdivTags());
    std::vector<int> channelOf;
    const std::vector<VtIntArray> channels = Channels(*primvars, &channelOf);
    const PxOsdTopologyRefinerSharedPtr refiner =
        PxOsdRefinerFactory::Create(topology, channels, TfToken(path.GetString()));
    if (!refiner)
        return false;
    using Cache = Bfr::SurfaceFactoryCacheThreaded<std::shared_mutex, std::shared_lock<std::shared_mutex>,
                                                   std::unique_lock<std::shared_mutex>>;
    const Bfr::RefinerSurfaceFactory<Cache> factory(*refiner);
    const Far::TopologyLevel& cage = refiner->GetLevel(0);
    const std::vector<int> rates =
        EdgeRates(path, cage, refinement, measured, topology.GetScheme() == PxOsdOpenSubdivTokens->loop);

    // First where everything goes. The points of the cage come first, then those along its edges,
    // then those within its faces; those two faces share are made by one of them.
    const int faceCount = cage.GetNumFaces();
    struct Face
    {
        bool used = false;
        size_t inner = 0, triangle = 0;
    };
    std::vector<Face> faces(static_cast<size_t>(faceCount) + 1);
    std::vector<int> vertexOwner(size_t(cage.GetNumVertices()), -1), edgeOwner(rates.size(), -1);
    std::vector<size_t> edgeFirst(rates.size());
    size_t pointCount = size_t(cage.GetNumVertices());
    for (size_t e = 0; e < rates.size(); ++e)
    {
        edgeFirst[e] = pointCount;
        pointCount += size_t(rates[e]) - 1;
    }
    const auto tessellate = [&](int f, Bfr::Parameterization const& parameters) {
        const auto edges = cage.GetFaceEdges(f);
        std::vector<int> outer(size_t(edges.size()));
        for (int k = 0; k < edges.size(); ++k)
            outer[size_t(k)] = rates[size_t(edges[k])];
        return Bfr::Tessellation(parameters, int(outer.size()), outer.data());
    };
    size_t triangleCount = 0;
    for (int f = 0; f < faceCount; ++f)
    {
        Face& face = faces[size_t(f)];
        face.inner = pointCount;
        face.triangle = triangleCount;
        if (cage.IsFaceHole(f) || !factory.FaceHasLimitSurface(f))
            continue;
        const Bfr::Tessellation pattern = tessellate(f, factory.GetFaceParameterization(f));
        if (!pattern.IsValid())
            continue;
        face.used = true;
        pointCount += size_t(pattern.GetNumInteriorCoords());
        triangleCount += size_t(pattern.GetNumFacets());
        for (const int v : cage.GetFaceVertices(f))
            if (vertexOwner[size_t(v)] < 0)
                vertexOwner[size_t(v)] = f;
        for (const int e : cage.GetFaceEdges(f))
            if (edgeOwner[size_t(e)] < 0)
                edgeOwner[size_t(e)] = f;
    }
    if (triangleCount == 0)
        return false;

    // Sides of hard edges have normals of their own, and so have the faces of plain polygons.
    bool hard = flat;
    for (int v = 0; v < cage.GetNumVertices() && !hard; ++v)
        hard = cage.IsVertexInfSharp(v) && cage.GetVertexFaces(v).size() > 1;
    for (int e = 0; e < cage.GetNumEdges() && !hard; ++e)
        hard = cage.IsEdgeInfSharp(e) && !cage.IsEdgeBoundary(e);

    std::vector<float> positions(pointCount * 3, 0.0f), normals((hard ? triangleCount * 3 : pointCount) * 3, 0.0f);
    mesh->triangles.assign(triangleCount * 3, 0);
    mesh->faceIds.assign(triangleCount, 0);
    std::vector<std::vector<float>> refined(primvars->size());
    for (size_t i = 0; i < refined.size(); ++i)
        refined[i].assign(((*primvars)[i].kind == Kind::FaceVarying ? triangleCount * 3 : pointCount) *
                              (*primvars)[i].width, 0.0f);
    const float* cagePositions = mesh->positions.data();

    WorkParallelForN(static_cast<size_t>(faceCount), [&](size_t begin, size_t end) {
        Surface surface, varying, seamed;
        std::vector<float> coords, patch, values;
        std::vector<int> facets, ids;
        std::vector<char> mine;
        std::vector<GfVec3f> faceNormals;
        for (size_t f = begin; f < end; ++f)
        {
            const Face& face = faces[f];
            if (!face.used || !factory.InitVertexSurface(int(f), &surface))
                continue;
            const Bfr::Tessellation pattern = tessellate(int(f), surface.GetParameterization());
            const size_t count = size_t(pattern.GetNumCoords()), facetCount = size_t(pattern.GetNumFacets());
            coords.resize(count * 2);
            pattern.GetCoords(coords.data());
            facets.resize(facetCount * 3);
            pattern.GetFacets(facets.data());

            // The pattern goes round the boundary first, from each corner along its edge.
            ids.clear();
            mine.clear();
            const auto vertices = cage.GetFaceVertices(int(f)), edges = cage.GetFaceEdges(int(f));
            for (int k = 0; k < vertices.size(); ++k)
            {
                const size_t v = size_t(vertices[k]), e = size_t(edges[k]);
                ids.push_back(int(v));
                mine.push_back(vertexOwner[v] == int(f));
                const bool forward = cage.GetEdgeVertices(int(e))[0] == vertices[k];
                for (int i = 1; i < rates[e]; ++i)
                {
                    ids.push_back(int(edgeFirst[e]) + (forward ? i : rates[e] - i) - 1);
                    mine.push_back(edgeOwner[e] == int(f));
                }
            }
            for (size_t i = ids.size(), inner = face.inner; i < count; ++i)
            {
                ids.push_back(int(inner++));
                mine.push_back(1);
            }

            faceNormals.resize(count);
            patch.resize(size_t(surface.GetNumPatchPoints()) * 3);
            surface.PreparePatchPoints(cagePositions, Descriptor(3), patch.data(), Descriptor(3));
            for (size_t i = 0; i < count; ++i)
            {
                GfVec3f p, du, dv;
                surface.Evaluate(&coords[i * 2], patch.data(), Descriptor(3), p.data(), du.data(), dv.data());
                faceNormals[i] = GfCross(du, dv);
                if (mine[i])
                    std::copy_n(p.data(), 3, &positions[size_t(ids[i]) * 3]);
            }
            for (size_t t = 0; t < facetCount; ++t)
            {
                mesh->faceIds[face.triangle + t] = int(f);
                for (size_t c = 0; c < 3; ++c)
                    mesh->triangles[(face.triangle + t) * 3 + c] = uint32_t(ids[size_t(facets[t * 3 + c])]);
            }
            // Where the surface folds up its derivatives give no normal: its neighbours' will do.
            for (size_t i = 0; i < count; ++i)
            {
                GfVec3f& n = faceNormals[i];
                if (n.GetLength() > 1e-20f)
                    n.Normalize();
                else
                    n = GfVec3f(0.0f);
            }
            for (size_t t = 0; t < facetCount; ++t)
            {
                const int* facet = &facets[t * 3];
                GfVec3f sum = faceNormals[size_t(facet[0])] + faceNormals[size_t(facet[1])] + faceNormals[size_t(facet[2])];
                for (size_t c = 0; c < 3; ++c)
                    if (faceNormals[size_t(facet[c])] == GfVec3f(0.0f) && sum.GetLength() > 0.0f)
                        faceNormals[size_t(facet[c])] = sum.GetNormalized();
            }
            if (hard)
                for (size_t c = 0; c < facetCount * 3; ++c)
                    std::copy_n(faceNormals[size_t(facets[c])].data(), 3, &normals[(face.triangle * 3 + c) * 3]);
            else
                for (size_t i = 0; i < count; ++i)
                    if (mine[i])
                        std::copy_n(faceNormals[i].data(), 3, &normals[size_t(ids[i]) * 3]);

            for (size_t k = 0; k < primvars->size(); ++k)
            {
                const HdUcrCagePrimvar& primvar = (*primvars)[k];
                const int width = int(primvar.width);
                Surface* from = primvar.kind == Kind::Vertex ? &surface : primvar.kind == Kind::Varying ? &varying : &seamed;
                if ((primvar.kind == Kind::Varying && !factory.InitVaryingSurface(int(f), from)) ||
                    (primvar.kind == Kind::FaceVarying && !factory.InitFaceVaryingSurface(int(f), from, channelOf[k])))
                    continue;
                patch.resize(size_t(from->GetNumPatchPoints()) * primvar.width);
                from->PreparePatchPoints(primvar.values.data(), Descriptor(width), patch.data(), Descriptor(width));
                values.resize(count * primvar.width);
                for (size_t i = 0; i < count; ++i)
                    from->Evaluate(&coords[i * 2], patch.data(), Descriptor(width), &values[i * primvar.width]);
                if (primvar.kind == Kind::FaceVarying)
                    for (size_t c = 0; c < facetCount * 3; ++c)
                        std::copy_n(&values[size_t(facets[c]) * primvar.width], width,
                                    &refined[k][(face.triangle * 3 + c) * primvar.width]);
                else
                    for (size_t i = 0; i < count; ++i)
                        if (mine[i])
                            std::copy_n(&values[i * primvar.width], width, &refined[k][size_t(ids[i]) * primvar.width]);
            }
        }
    }, 64);

    mesh->positions = std::move(positions);
    mesh->normals = std::move(normals);
    mesh->normalsPerCorner = hard;
    for (size_t i = 0; i < refined.size(); ++i)
        (*primvars)[i].values = std::move(refined[i]);
    return true;
}

PXR_NAMESPACE_CLOSE_SCOPE
