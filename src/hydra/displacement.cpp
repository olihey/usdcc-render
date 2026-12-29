#include "hydra/displacement.h"

#include "hydra/textureLoader.h"
#include "kernel/material/material_eval.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/work/loops.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// The program's textures, sampled as the kernels do (device/metal/kernels.metal).
class Textures
{
public:
    explicit Textures(std::vector<ucr::TextureDesc> const& textures)
    {
        for (const ucr::TextureDesc& texture : textures)
        {
            Entry entry;
            if (texture.image)
                entry.tiles[-1] = {texture.image, texture.image->pixels()};
            for (const ucr::TextureDesc::Tile& tile : texture.tiles)
                if (tile.image)
                    entry.tiles[tile.index] = {tile.image, tile.image->pixels()};
            entry.udim = !texture.tiles.empty();
            _entries.push_back(std::move(entry));
        }
    }

    bool Sample(uint32_t id, float u, float v, uint32_t addressU, uint32_t addressV, float* out) const
    {
        if (id >= _entries.size() || !std::isfinite(u) || !std::isfinite(v))
            return false;
        const Entry& entry = _entries[id];
        int tile = -1;
        if (entry.udim)
        {
            const float fu = std::floor(u), fv = std::floor(v);
            if (fu < 0.0f || fv < 0.0f || fu >= 10.0f || fv >= 10.0f)
                return false;
            tile = int(fu) + 10 * int(fv);
            u -= fu;
            v -= fv;
            addressU = addressV = UCR_ADDRESS_CLAMP;
        }
        const auto found = entry.tiles.find(tile);
        if (found == entry.tiles.end() || !found->second.pixels)
            return false;
        if ((addressU == UCR_ADDRESS_CONSTANT && (u < 0.0f || u > 1.0f)) ||
            (addressV == UCR_ADDRESS_CONSTANT && (v < 0.0f || v > 1.0f)))
            return false;
        const ucr::TextureImage& image = *found->second.image;
        const uint8_t* pixels = found->second.pixels->data();
        const float x = u * float(image.width) - 0.5f, y = v * float(image.height) - 0.5f;
        const float x0 = std::floor(x), y0 = std::floor(y), fx = x - x0, fy = y - y0;
        GfVec4f sum(0.0f);
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i)
            {
                const size_t column = Wrap(double(x0) + i, image.width, addressU);
                const size_t row = Wrap(double(y0) + j, image.height, addressV);
                sum += HdUcrTexel(image, pixels, row * size_t(image.width) + column) * (i ? fx : 1.0f - fx) *
                       (j ? fy : 1.0f - fy);
            }
        std::copy_n(sum.data(), 4, out);
        return true;
    }

private:
    static size_t Wrap(double i, int size, uint32_t mode)
    {
        const double n = size;
        if (mode == UCR_ADDRESS_PERIODIC)
            i -= n * std::floor(i / n);
        else if (mode == UCR_ADDRESS_MIRROR)
        {
            i -= 2.0 * n * std::floor(i / (2.0 * n));
            if (i >= n)
                i = 2.0 * n - 1.0 - i;
        }
        return size_t(std::clamp(i, 0.0, n - 1.0));
    }

    struct Image
    {
        std::shared_ptr<const ucr::TextureImage> image;
        std::shared_ptr<const std::vector<uint8_t>> pixels;
    };
    struct Entry
    {
        std::map<int, Image> tiles;  // -1 for what is no UDIM set
        bool udim = false;
    };
    std::vector<Entry> _entries;
};

// A point of the mesh for the program. World space is the mesh's own, as instances share its shape.
struct PointEnv
{
    const HdUcrDisplacer::Surface* mesh = nullptr;
    const Textures* textures = nullptr;
    uint32_t vertex = 0;
    uint32_t corner = 0;  // one of the triangles' corners that is at the vertex
    GfVec3f p, n, t, b;

    static void Put(GfVec3f const& v, float* out)
    {
        std::copy_n(v.data(), 3, out);
        out[3] = 0.0f;
    }
    bool texture(uint32_t id, float u, float v, uint32_t addressU, uint32_t addressV, float* out, float = 0.0f)
    {
        return textures->Sample(id, u, v, addressU, addressV, out);
    }
    bool primvar(uint32_t id, float* out)
    {
        for (const ucr::MeshDesc::Primvar& primvar : mesh->primvars)
        {
            if (primvar.name != id)
                continue;
            size_t index = 0;
            if (primvar.interpolation == UCR_PRIMVAR_UNIFORM)
                index = corner / 3;
            else if (primvar.interpolation == UCR_PRIMVAR_VERTEX)
                index = vertex;
            else if (primvar.interpolation == UCR_PRIMVAR_CORNER)
                index = corner;
            if ((index + 1) * primvar.width > primvar.data.size())
                return false;
            std::copy_n(primvar.data.data() + index * primvar.width, primvar.width, out);
            return true;
        }
        return false;
    }
    void position(uint32_t, float* out) { Put(p, out); }
    void normal(uint32_t, float* out) { Put(n, out); }
    void tangent(uint32_t, float* out) { Put(t, out); }
    void bitangent(uint32_t, float* out) { Put(b, out); }
    // Nobody looks at a shape while it is made: as from straight above.
    void viewDirection(uint32_t, float* out) { Put(-n, out); }
    float time() { return 0.0f; }
    void transform(uint32_t, uint32_t, uint32_t, float*) {}
};

GfVec3f At(const float* values, size_t i)
{
    return GfVec3f(values + i * 3);
}

// Whether what a program says of a point is the same wherever the mesh's points are.
bool IgnoresShape(ucr::CompiledMaterial const& program)
{
    return std::none_of(program.code.begin(), program.code.end(), [](UcrInstr const& instruction) {
        switch (ucr_instr_opcode(instruction))
        {
        case UCR_OP_POSITION:
        case UCR_OP_NORMAL:
        case UCR_OP_TANGENT:
        case UCR_OP_BITANGENT:
        case UCR_OP_VIEWDIRECTION:
        case UCR_OP_TIME:
        case UCR_OP_TRANSFORM: return true;
        default: return false;
        }
    });
}

}  // namespace

// Points or triangles that are worth a task of their own.
constexpr size_t kGrain = 4096;

// Memory for the triangles' normals, which is used again while there are displacers: as many as are at
// work at one time.
struct HdUcrDisplacer::Scratch
{
    using Memory = std::pair<size_t, std::unique_ptr<float[]>>;

    Memory Take(size_t floats)
    {
        Memory memory;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!spare.empty())
            {
                memory = std::move(spare.back());
                spare.pop_back();
            }
        }
        if (memory.first < floats)
            memory = {floats, std::unique_ptr<float[]>(new float[floats])};
        return memory;
    }
    void Give(Memory memory)
    {
        std::lock_guard<std::mutex> lock(mutex);
        spare.push_back(std::move(memory));
    }
    static std::shared_ptr<Scratch> Shared()
    {
        static std::mutex mutex;
        static std::weak_ptr<Scratch> shared;
        std::lock_guard<std::mutex> lock(mutex);
        std::shared_ptr<Scratch> scratch = shared.lock();
        if (!scratch)
            shared = scratch = std::make_shared<Scratch>();
        return scratch;
    }

    std::mutex mutex;
    std::vector<Memory> spare;
};

HdUcrDisplacer::HdUcrDisplacer(Surface surface, std::vector<std::shared_ptr<const HdUcrDisplacement>> displacements,
                               std::shared_ptr<const HdUcrFaceParts> parts, bool keep)
    : _surface(std::move(surface)), _displacements(std::move(displacements)), _parts(std::move(parts)), _scratch(Scratch::Shared())
{
    _keep = keep && std::all_of(_displacements.begin(), _displacements.end(), [](auto const& displacement) {
        return !displacement || IgnoresShape(displacement->program);
    });
    const size_t corners = _surface.triangles.size();
    _first.assign(_surface.vertices + 1, 0);
    _around.resize(corners);
    for (size_t c = 0; c < corners; ++c)
        ++_first[_surface.triangles[c] + 1];
    for (size_t v = 0; v < _surface.vertices; ++v)
        _first[v + 1] += _first[v];
    std::vector<uint32_t> next(_first.begin(), _first.end() - 1);
    for (size_t c = 0; c < corners; ++c)
        _around[next[_surface.triangles[c]]++] = uint32_t(c);
}

HdUcrDisplacer::~HdUcrDisplacer() = default;

int32_t HdUcrDisplacer::_PartAt(size_t corner) const
{
    return _parts ? _parts->Of(_surface.faceIds[corner / 3]) : 0;
}

// Runs the programs: how far each vertex goes along its tangent, bitangent and normal, and the tangents.
void HdUcrDisplacer::_Run(const float* positions, const float* normals, std::vector<float>* offsets,
                          std::vector<float>* tangents)
{
    const ucr::ArrayView<uint32_t>& triangles = _surface.triangles;
    const size_t corners = triangles.size(), vertices = _surface.vertices;
    const auto point = [&](size_t corner) { return At(positions, triangles[corner]); };

    // Tangents along the texture coordinates, a triangle's and then the mean of those at a vertex.
    const auto st = std::find_if(_surface.primvars.begin(), _surface.primvars.end(), [](ucr::MeshDesc::Primvar const& p) {
        return p.name == UCR_PRIMVAR_ST && p.width >= 2 &&
               (p.interpolation == UCR_PRIMVAR_VERTEX || p.interpolation == UCR_PRIMVAR_CORNER);
    });
    std::vector<GfVec3f> along;
    if (st != _surface.primvars.end())
    {
        along.assign(corners / 3, GfVec3f(0.0f));
        WorkParallelForN(along.size(), [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t)
            {
                const float* uv[3];
                for (size_t k = 0; k < 3; ++k)
                    uv[k] = st->data.data() +
                            (st->interpolation == UCR_PRIMVAR_CORNER ? t * 3 + k : triangles[t * 3 + k]) * st->width;
                const float du1 = uv[1][0] - uv[0][0], dv1 = uv[1][1] - uv[0][1];
                const float du2 = uv[2][0] - uv[0][0], dv2 = uv[2][1] - uv[0][1];
                const float det = du1 * dv2 - du2 * dv1;
                if (std::abs(det) > 1e-20f)
                    along[t] = ((point(t * 3 + 1) - point(t * 3)) * dv2 - (point(t * 3 + 2) - point(t * 3)) * dv1) / det;
            }
        }, kGrain);
    }

    std::vector<Textures> textures;  // of each part
    for (const auto& displacement : _displacements)
        textures.emplace_back(displacement ? displacement->textures : std::vector<ucr::TextureDesc>());
    offsets->assign(vertices * 3, 0.0f);
    tangents->assign(vertices * 3, 0.0f);
    _displaced.assign(vertices, 0);
    WorkParallelForN(vertices, [&](size_t begin, size_t end) {
        PointEnv env;
        env.mesh = &_surface;
        for (size_t v = begin; v < end; ++v)
        {
            if (_first[v] == _first[v + 1])
                continue;
            env.vertex = uint32_t(v);
            // The first side that shows decides.
            env.corner = _around[_first[v]];
            for (uint32_t i = _first[v]; i < _first[v + 1]; ++i)
                if (_PartAt(_around[i]) != HdUcrFaceParts::kHidden)
                {
                    env.corner = _around[i];
                    break;
                }
            const int32_t part = _PartAt(env.corner);
            const HdUcrDisplacement* displacement =
                part >= 0 && size_t(part) < _displacements.size() ? _displacements[size_t(part)].get() : nullptr;
            if (!displacement)
                continue;
            _displaced[v] = 1;
            const ucr::CompiledMaterial& program = displacement->program;
            env.textures = &textures[size_t(part)];
            env.p = At(positions, v);
            env.n = _Normal(normals, v, env.corner);
            env.t = GfVec3f(0.0f);
            if (!along.empty())
                for (uint32_t i = _first[v]; i < _first[v + 1]; ++i)
                    env.t += along[_around[i] / 3];
            env.t -= env.n * GfDot(env.n, env.t);
            if (!(env.t.GetLength() > 1e-12f))
                env.t = GfCross(std::abs(env.n[0]) < 0.9f ? GfVec3f(1, 0, 0) : GfVec3f(0, 1, 0), env.n);
            env.t.Normalize();
            env.b = GfCross(env.n, env.t);
            float slots[UCR_SLOT_STORAGE];
            std::copy_n(program.slots, UCR_SLOT_STORAGE, slots);
            ucr_material_run(program.code.data(), uint32_t(program.code.size()), program.constants.data(), slots, env);
            std::copy_n(slots, 3, offsets->data() + v * 3);
            std::copy_n(env.t.data(), 3, tangents->data() + v * 3);
        }
    }, kGrain);
}

// The mean normal of the sides at a vertex; corner is one of them.
GfVec3f HdUcrDisplacer::_Normal(const float* normals, size_t v, size_t corner) const
{
    GfVec3f n(0.0f);
    if (!_surface.normalsPerCorner)
        n = At(normals, v);
    else
        for (uint32_t i = _first[v]; i < _first[v + 1]; ++i)
            n += At(normals, _around[i]);
    return n.GetLength() > 1e-6f ? n.GetNormalized() : At(normals, _surface.normalsPerCorner ? corner : v);
}

void HdUcrDisplacer::Apply(float* positions, float* normals)
{
    const ucr::ArrayView<uint32_t>& triangles = _surface.triangles;
    const size_t corners = triangles.size(), vertices = _surface.vertices;
    if (corners == 0)
        return;

    std::vector<float> tangents;
    if (!_known)
    {
        _Run(positions, normals, &_offsets, &tangents);
        _all = std::all_of(_displaced.begin(), _displaced.end(), [](uint8_t d) { return d != 0; });
        _alongNormals = true;
        for (size_t v = 0; v < vertices && _alongNormals; ++v)
            _alongNormals = _offsets[v * 3] == 0.0f && _offsets[v * 3 + 1] == 0.0f;
        if (_alongNormals)
        {
            for (size_t v = 0; v < vertices; ++v)
                _offsets[v] = _offsets[v * 3 + 2];
            _offsets.resize(vertices);
            if (_keep)
                _offsets.shrink_to_fit();
        }
        // Those along tangents need them again for every shape.
        _known = _keep && _alongNormals;
        if (_known)
            _displacements.clear();  // and their textures
    }
    WorkParallelForN(vertices, [&](size_t begin, size_t end) {
        for (size_t v = begin; v < end; ++v)
        {
            if (!_displaced[v])
                continue;
            const GfVec3f p = At(positions, v), n = _Normal(normals, v, _around[_first[v]]);
            GfVec3f to;
            if (_alongNormals)
                to = p + n * _offsets[v];
            else
            {
                const GfVec3f t = At(tangents.data(), v);
                to = p + t * _offsets[v * 3] + GfCross(n, t) * _offsets[v * 3 + 1] + n * _offsets[v * 3 + 2];
            }
            if (std::isfinite(to[0]) && std::isfinite(to[1]) && std::isfinite(to[2]))
                std::copy_n(to.data(), 3, positions + v * 3);
        }
    }, kGrain);
    if (!_known)
        _offsets = std::vector<float>();

    // The new normals: of the triangles at a vertex, those on the same side of any hard edge. Two
    // are when their normals were about the same there.
    Scratch::Memory memory = _scratch->Take(corners);
    float* const flats = memory.second.get();  // three a triangle
    WorkParallelForN(corners / 3, [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t)
        {
            const GfVec3f a = At(positions, triangles[t * 3]);
            const GfVec3f n = GfCross(At(positions, triangles[t * 3 + 1]) - a, At(positions, triangles[t * 3 + 2]) - a);
            std::copy_n(n.data(), 3, &flats[t * 3]);
        }
    }, kGrain);
    const auto flat = [&](uint32_t corner) { return At(flats, corner / 3); };
    WorkParallelForN(vertices, [&](size_t begin, size_t end) {
        std::vector<GfVec3f> sides;
        for (size_t v = begin; v < end; ++v)
        {
            const uint32_t* const from = _around.data() + _first[v];
            const uint32_t* const to = _around.data() + _first[v + 1];
            // Around parts that keep their shape the normals are still right.
            if (from == to || (!_all && std::none_of(from, to, [&](uint32_t corner) {
                    const uint32_t* triangle = &triangles[corner / 3 * 3];
                    return _displaced[triangle[0]] || _displaced[triangle[1]] || _displaced[triangle[2]];
                })))
                continue;
            if (!_surface.normalsPerCorner)
            {
                GfVec3f sum(0.0f);
                for (const uint32_t* c = from; c != to; ++c)
                    sum += flat(*c);
                if (sum.GetLength() > 0.0f)
                    std::copy_n(sum.GetNormalized().data(), 3, normals + v * 3);
                continue;
            }
            sides.clear();
            for (const uint32_t* c = from; c != to; ++c)
                sides.push_back(At(normals, *c));
            for (size_t i = 0; i < sides.size(); ++i)
            {
                GfVec3f sum(0.0f);
                for (size_t j = 0; j < sides.size(); ++j)
                    if (j == i || GfDot(sides[i], sides[j]) > 0.9f)
                        sum += flat(from[j]);
                if (sum.GetLength() > 0.0f)
                    std::copy_n(sum.GetNormalized().data(), 3, normals + size_t(from[i]) * 3);
            }
        }
    }, kGrain);
    _scratch->Give(std::move(memory));
}

PXR_NAMESPACE_CLOSE_SCOPE
