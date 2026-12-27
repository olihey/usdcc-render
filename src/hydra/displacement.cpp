#include "hydra/displacement.h"

#include "hydra/textureLoader.h"
#include "kernel/material/material_eval.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/work/loops.h>

#include <algorithm>
#include <cmath>
#include <map>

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
    const ucr::MeshArrays* mesh = nullptr;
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
        for (const ucr::MeshArrays::Primvar& primvar : mesh->primvars)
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
            std::copy_n(&primvar.data[index * primvar.width], primvar.width, out);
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

GfVec3f At(std::vector<float> const& values, size_t i)
{
    return GfVec3f(&values[i * 3]);
}

}  // namespace

void HdUcrDisplace(std::vector<std::shared_ptr<const HdUcrDisplacement>> const& displacements,
                   HdUcrFaceParts const* parts, ucr::MeshArrays* mesh)
{
    const std::vector<uint32_t>& triangles = mesh->triangles;
    const size_t corners = triangles.size(), vertices = mesh->positions.size() / 3;
    if (corners == 0 || mesh->normals.empty())
        return;
    const auto point = [&](size_t corner) { return At(mesh->positions, triangles[corner]); };

    // The corners at each vertex.
    std::vector<uint32_t> first(vertices + 1, 0), around(corners);
    for (const uint32_t v : triangles)
        ++first[v + 1];
    for (size_t v = 0; v < vertices; ++v)
        first[v + 1] += first[v];
    {
        std::vector<uint32_t> next(first.begin(), first.end() - 1);
        for (size_t c = 0; c < corners; ++c)
            around[next[triangles[c]]++] = uint32_t(c);
    }

    const auto partAt = [&](size_t corner) { return parts ? parts->Of(mesh->faceIds[corner / 3]) : 0; };
    // The displacement of the part a corner is in; null for none.
    const auto displacementAt = [&](size_t corner) -> const HdUcrDisplacement* {
        const int32_t part = partAt(corner);
        return part >= 0 && size_t(part) < displacements.size() ? displacements[size_t(part)].get() : nullptr;
    };

    // Tangents along the texture coordinates, a triangle's and then the mean of those at a vertex.
    const auto st = std::find_if(mesh->primvars.begin(), mesh->primvars.end(), [](ucr::MeshArrays::Primvar const& p) {
        return p.name == UCR_PRIMVAR_ST && p.width >= 2 &&
               (p.interpolation == UCR_PRIMVAR_VERTEX || p.interpolation == UCR_PRIMVAR_CORNER);
    });
    std::vector<GfVec3f> along;
    if (st != mesh->primvars.end())
    {
        along.assign(corners / 3, GfVec3f(0.0f));
        WorkParallelForN(along.size(), [&](size_t begin, size_t end) {
            for (size_t t = begin; t < end; ++t)
            {
                const float* uv[3];
                for (size_t k = 0; k < 3; ++k)
                    uv[k] = &st->data[(st->interpolation == UCR_PRIMVAR_CORNER ? t * 3 + k : triangles[t * 3 + k]) * st->width];
                const float du1 = uv[1][0] - uv[0][0], dv1 = uv[1][1] - uv[0][1];
                const float du2 = uv[2][0] - uv[0][0], dv2 = uv[2][1] - uv[0][1];
                const float det = du1 * dv2 - du2 * dv1;
                if (std::abs(det) > 1e-20f)
                    along[t] = ((point(t * 3 + 1) - point(t * 3)) * dv2 - (point(t * 3 + 2) - point(t * 3)) * dv1) / det;
            }
        });
    }

    std::vector<Textures> textures;  // of each part
    for (const auto& displacement : displacements)
        textures.emplace_back(displacement ? displacement->textures : std::vector<ucr::TextureDesc>());
    std::vector<float> moved(mesh->positions);
    std::vector<uint8_t> displaced(vertices, 0);
    WorkParallelForN(vertices, [&](size_t begin, size_t end) {
        PointEnv env;
        env.mesh = mesh;
        for (size_t v = begin; v < end; ++v)
        {
            if (first[v] == first[v + 1])
                continue;
            env.vertex = uint32_t(v);
            // The first side that shows decides.
            env.corner = around[first[v]];
            for (uint32_t i = first[v]; i < first[v + 1]; ++i)
                if (partAt(around[i]) != HdUcrFaceParts::kHidden)
                {
                    env.corner = around[i];
                    break;
                }
            const HdUcrDisplacement* displacement = displacementAt(env.corner);
            if (!displacement)
                continue;
            displaced[v] = 1;
            const ucr::CompiledMaterial& program = displacement->program;
            env.textures = &textures[size_t(partAt(env.corner))];
            env.p = At(mesh->positions, v);
            env.n = env.t = GfVec3f(0.0f);
            for (uint32_t i = first[v]; i < first[v + 1]; ++i)
            {
                env.n += At(mesh->normals, mesh->normalsPerCorner ? around[i] : v);
                if (!along.empty())
                    env.t += along[around[i] / 3];
            }
            env.n = env.n.GetLength() > 1e-6f ? env.n.GetNormalized() : At(mesh->normals, mesh->normalsPerCorner ? env.corner : v);
            env.t -= env.n * GfDot(env.n, env.t);
            if (!(env.t.GetLength() > 1e-12f))
            {
                env.t = GfCross(std::abs(env.n[0]) < 0.9f ? GfVec3f(1, 0, 0) : GfVec3f(0, 1, 0), env.n);
            }
            env.t.Normalize();
            env.b = GfCross(env.n, env.t);
            float slots[UCR_SLOT_STORAGE];
            std::copy_n(program.slots, UCR_SLOT_STORAGE, slots);
            ucr_material_run(program.code.data(), uint32_t(program.code.size()), program.constants.data(), slots, env);
            const GfVec3f to = env.p + env.t * slots[0] + env.b * slots[1] + env.n * slots[2];
            if (std::isfinite(to[0]) && std::isfinite(to[1]) && std::isfinite(to[2]))
                std::copy_n(to.data(), 3, &moved[v * 3]);
        }
    });

    // The new normals: of the triangles at a vertex, those on the same side of any hard edge. Two
    // are when their normals were about the same there.
    mesh->positions = std::move(moved);
    std::vector<GfVec3f> flat(corners / 3);
    WorkParallelForN(flat.size(), [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t)
            flat[t] = GfCross(point(t * 3 + 1) - point(t * 3), point(t * 3 + 2) - point(t * 3));
    });
    std::vector<float> normals(mesh->normals.size());
    const auto put = [&](size_t at, GfVec3f const& sum) {
        const GfVec3f n = sum.GetLength() > 0.0f ? sum.GetNormalized() : At(mesh->normals, at);
        std::copy_n(n.data(), 3, &normals[at * 3]);
    };
    WorkParallelForN(vertices, [&](size_t begin, size_t end) {
        for (size_t v = begin; v < end; ++v)
        {
            // Around parts that keep their shape the normals are still right.
            if (std::none_of(around.begin() + first[v], around.begin() + first[v + 1], [&](uint32_t corner) {
                    const uint32_t* triangle = &triangles[corner / 3 * 3];
                    return displaced[triangle[0]] || displaced[triangle[1]] || displaced[triangle[2]];
                }))
            {
                for (uint32_t i = first[v]; i < first[v + 1]; ++i)
                {
                    const size_t at = mesh->normalsPerCorner ? around[i] : v;
                    std::copy_n(&mesh->normals[at * 3], 3, &normals[at * 3]);
                }
                continue;
            }
            if (!mesh->normalsPerCorner)
            {
                GfVec3f sum(0.0f);
                for (uint32_t i = first[v]; i < first[v + 1]; ++i)
                    sum += flat[around[i] / 3];
                put(v, sum);
                continue;
            }
            for (uint32_t i = first[v]; i < first[v + 1]; ++i)
            {
                const GfVec3f side = At(mesh->normals, around[i]);
                GfVec3f sum(0.0f);
                for (uint32_t j = first[v]; j < first[v + 1]; ++j)
                    if (j == i || GfDot(side, At(mesh->normals, around[j])) > 0.9f)
                        sum += flat[around[j] / 3];
                put(around[i], sum);
            }
        }
    });
    mesh->normals = std::move(normals);
}

PXR_NAMESPACE_CLOSE_SCOPE
