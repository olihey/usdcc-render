#include "core/scene.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include <unistd.h>

namespace ucr {

UcrMaterialGpu defaultMaterial()
{
    UcrMaterialGpu m{};
    ucr_material_set_defaults(m.slots);
    for (int c = 0; c < 3; ++c)
        m.slots[UCR_SLOT_BASE_COLOR + c] = 0.18f;
    m.slots[UCR_SLOT_SPECULAR_ROUGHNESS] = 0.5f;
    return m;
}

MeshDesc::~MeshDesc()
{
    std::free(block);
}

std::shared_ptr<const MeshDesc> makeMesh(const MeshArrays& arrays)
{
    auto mesh = std::make_shared<MeshDesc>();
    mesh->normalsPerCorner = arrays.normalsPerCorner;
    mesh->doubleSided = arrays.doubleSided;
    mesh->keys = arrays.keys;
    mesh->spheres = arrays.spheres;
    mesh->segmentControls = arrays.segmentControls;
    mesh->primvars.resize(arrays.primvars.size());

    // Twice over the arrays: to add up their sizes, and to copy them.
    size_t offset = 0;
    const auto place = [&](const auto& from, auto* to) {
        const size_t bytes = from.size() * sizeof(from[0]);
        if (mesh->block)
        {
            char* at = static_cast<char*>(mesh->block) + offset;
            if (bytes > 0)
                std::memcpy(at, from.data(), bytes);
            to->first = reinterpret_cast<decltype(to->first)>(at);
            to->count = from.size();
        }
        offset += (bytes + 15) / 16 * 16;
    };
    const auto placeAll = [&] {
        offset = 0;
        place(arrays.positions, &mesh->positions);
        place(arrays.normals, &mesh->normals);
        place(arrays.triangles, &mesh->triangles);
        place(arrays.faceIds, &mesh->faceIds);
        place(arrays.controls, &mesh->controls);
        place(arrays.segments, &mesh->segments);
        for (size_t i = 0; i < arrays.primvars.size(); ++i)
        {
            const MeshArrays::Primvar& from = arrays.primvars[i];
            MeshDesc::Primvar& to = mesh->primvars[i];
            to.name = from.name;
            to.width = from.width;
            to.interpolation = from.interpolation;
            place(from.data, &to.data);
        }
    };
    placeAll();
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    // At least 16 bytes past the arrays: an empty one at the end still has an address inside.
    mesh->blockSize = (offset + 16 + page - 1) / page * page;
    if (posix_memalign(&mesh->block, page, mesh->blockSize) != 0)
    {
        mesh->block = nullptr;
        return nullptr;
    }
    placeAll();
    return mesh;
}

VolumeDesc::~VolumeDesc()
{
    std::free(block);
}

bool VolumeDesc::allocate()
{
    const size_t cells = size_t(bricks[0]) * bricks[1] * bricks[2];
    const size_t values = brickCount * channels() * UCR_VOLUME_BRICK_VALUES;
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    blockSize = (cells * (sizeof(uint32_t) + sizeof(float)) + values * sizeof(uint16_t) + 16 + page - 1) / page * page;
    if (posix_memalign(&block, page, blockSize) != 0)
    {
        block = nullptr;
        return false;
    }
    index = static_cast<uint32_t*>(block);
    majorants = reinterpret_cast<float*>(index + cells);
    data = reinterpret_cast<uint16_t*>(majorants + cells);
    return true;
}

uint32_t primvarNameId(const std::string& name)
{
    static std::mutex mutex;
    static std::unordered_map<std::string, uint32_t> ids = {{"st", UCR_PRIMVAR_ST}};
    std::lock_guard<std::mutex> lock(mutex);
    auto found = ids.find(name);
    if (found != ids.end())
        return found->second;
    const uint32_t id = uint32_t(ids.size());
    ids.emplace(name, id);
    return id;
}

}  // namespace ucr
