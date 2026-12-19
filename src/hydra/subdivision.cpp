#include "hydra/subdivision.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/pxOsd/refinerFactory.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <opensubdiv/far/primvarRefiner.h>
#include <opensubdiv/far/topologyRefiner.h>

#include <algorithm>
#include <cstring>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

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

    // Primvars with the same seams share a channel.
    std::vector<VtIntArray> channels;
    std::vector<int> channelOf(primvars->size(), -1);
    for (size_t i = 0; i < primvars->size(); ++i)
    {
        const HdUcrCagePrimvar& primvar = (*primvars)[i];
        if (primvar.kind != HdUcrCagePrimvar::Kind::FaceVarying)
            continue;
        const auto found = std::find(channels.begin(), channels.end(), primvar.indices);
        channelOf[i] = int(found - channels.begin());
        if (found == channels.end())
            channels.push_back(primvar.indices);
    }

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

PXR_NAMESPACE_CLOSE_SCOPE
