#include "hydra/faceParts.h"

#include <algorithm>
#include <limits>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// Appends the values of from at each of the places, size floats each.
void Gather(std::vector<float> const& from, std::vector<uint32_t> const& places, size_t size, size_t offset,
            std::vector<float>* to)
{
    to->reserve(to->size() + places.size() * size);
    for (const uint32_t place : places)
    {
        const auto first = from.begin() + std::ptrdiff_t(offset + size_t(place) * size);
        to->insert(to->end(), first, first + std::ptrdiff_t(size));
    }
}

}  // namespace

std::vector<ucr::MeshArrays> HdUcrSplitMesh(ucr::MeshArrays const& mesh, HdUcrFaceParts const& parts)
{
    const size_t triangles = mesh.triangles.size() / 3, vertices = mesh.positions.size() / 3 / mesh.keys;
    std::vector<std::vector<uint32_t>> trianglesOf(parts.materials.size());
    for (size_t t = 0; t < triangles; ++t)
        if (const int32_t part = parts.Of(mesh.faceIds[t]); part != HdUcrFaceParts::kHidden)
            trianglesOf[size_t(part)].push_back(uint32_t(t));

    constexpr uint32_t kUnused = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> renumbered(vertices, kUnused);
    std::vector<ucr::MeshArrays> result(parts.materials.size());
    for (size_t p = 0; p < result.size(); ++p)
    {
        const std::vector<uint32_t>& mine = trianglesOf[p];
        if (mine.empty())
            continue;
        ucr::MeshArrays& part = result[p];
        part.keys = mesh.keys;
        part.doubleSided = mesh.doubleSided;
        part.normalsPerCorner = mesh.normalsPerCorner;
        std::vector<uint32_t> used;  // the vertices of the whole mesh, by their numbers in the part
        part.triangles.reserve(mine.size() * 3);
        part.faceIds.reserve(mine.size());
        for (const uint32_t t : mine)
        {
            part.faceIds.push_back(mesh.faceIds[t]);
            for (size_t k = 0; k < 3; ++k)
            {
                const uint32_t v = mesh.triangles[size_t(t) * 3 + k];
                if (renumbered[v] == kUnused)
                {
                    renumbered[v] = uint32_t(used.size());
                    used.push_back(v);
                }
                part.triangles.push_back(renumbered[v]);
            }
        }
        for (const uint32_t v : used)
            renumbered[v] = kUnused;

        const size_t normals = mesh.normals.size() / mesh.keys;
        for (size_t key = 0; key < mesh.keys; ++key)
        {
            Gather(mesh.positions, used, 3, key * vertices * 3, &part.positions);
            if (normals > 0)
                Gather(mesh.normals, mesh.normalsPerCorner ? mine : used, mesh.normalsPerCorner ? 9 : 3, key * normals,
                       &part.normals);
        }
        for (const ucr::MeshArrays::Primvar& primvar : mesh.primvars)
        {
            ucr::MeshArrays::Primvar& mineOf = part.primvars.emplace_back();
            mineOf.name = primvar.name;
            mineOf.width = primvar.width;
            mineOf.interpolation = primvar.interpolation;
            switch (primvar.interpolation)
            {
            case UCR_PRIMVAR_UNIFORM: Gather(primvar.data, mine, primvar.width, 0, &mineOf.data); break;
            case UCR_PRIMVAR_VERTEX: Gather(primvar.data, used, primvar.width, 0, &mineOf.data); break;
            case UCR_PRIMVAR_CORNER: Gather(primvar.data, mine, size_t(primvar.width) * 3, 0, &mineOf.data); break;
            default: mineOf.data = primvar.data; break;
            }
        }
    }
    return result;
}

PXR_NAMESPACE_CLOSE_SCOPE
