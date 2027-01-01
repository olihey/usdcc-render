#include "core/scene.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#else
#include <unistd.h>
#endif

namespace ucr {

namespace {

// Whole pages, so that Metal may take the block as it is. The size is rounded up to pages. Elsewhere
// 4 KB will do: some arm64 Linux kernels have pages of 64 KB, which many small meshes would waste.
void* allocatePages(size_t* size)
{
#ifdef _WIN32
    const size_t page = 4096;
    *size = (*size + page - 1) / page * page;
    return _aligned_malloc(*size, page);
#else
#ifdef __APPLE__
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
#else
    const size_t page = 4096;
#endif
    *size = (*size + page - 1) / page * page;
    void* block = nullptr;
    return posix_memalign(&block, page, *size) == 0 ? block : nullptr;
#endif
}

void freePages(void* block)
{
#ifdef _WIN32
    _aligned_free(block);
#else
    std::free(block);
#endif
}

}  // namespace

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
    if (frame && block)
    {
        std::lock_guard<std::mutex> lock(frame->spareMutex);
        std::swap(frame->spare, block);
        std::swap(frame->spareSize, blockSize);
    }
    freePages(block);
    freePages(spare);
}

std::shared_ptr<const MeshDesc> makeMesh(const MeshArrays& arrays)
{
    auto mesh = std::make_shared<MeshDesc>();
    mesh->normalsPerCorner = arrays.normalsPerCorner;
    mesh->doubleSided = arrays.doubleSided;
    mesh->ribbons = arrays.ribbons;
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
    // At least 16 bytes past the arrays: an empty one at the end still has an address inside.
    mesh->blockSize = offset + 16;
    mesh->block = allocatePages(&mesh->blockSize);
    if (!mesh->block)
        return nullptr;
    placeAll();
    return mesh;
}

std::shared_ptr<const MeshDesc> makeShape(std::shared_ptr<const MeshDesc> frame, size_t positions, size_t normals,
                                          const std::function<void(float* positions, float* normals)>& fill)
{
    auto mesh = std::make_shared<MeshDesc>();
    const size_t normalsAt = (positions * sizeof(float) + 15) / 16 * 16;
    mesh->blockSize = normalsAt + normals * sizeof(float) + 16;
    {
        std::lock_guard<std::mutex> lock(frame->spareMutex);
        if (frame->spare && frame->spareSize >= mesh->blockSize)
        {
            mesh->blockSize = std::exchange(frame->spareSize, 0);
            mesh->block = std::exchange(frame->spare, nullptr);
        }
    }
    if (!mesh->block)
        mesh->block = allocatePages(&mesh->blockSize);
    if (!mesh->block)
        return nullptr;
    float* const toPositions = static_cast<float*>(mesh->block);
    float* const toNormals = reinterpret_cast<float*>(static_cast<char*>(mesh->block) + normalsAt);
    fill(toPositions, toNormals);
    mesh->positions = {toPositions, positions};
    mesh->normals = {toNormals, normals};
    mesh->keys = frame->keys;
    mesh->normalsPerCorner = frame->normalsPerCorner;
    mesh->doubleSided = frame->doubleSided;
    mesh->ribbons = frame->ribbons;
    mesh->triangles = frame->triangles;
    mesh->faceIds = frame->faceIds;
    mesh->controls = frame->controls;
    mesh->segments = frame->segments;
    mesh->segmentControls = frame->segmentControls;
    mesh->spheres = frame->spheres;
    mesh->primvars = frame->primvars;
    mesh->frame = std::move(frame);
    return mesh;
}

VolumeDesc::~VolumeDesc()
{
    freePages(block);
}

bool VolumeDesc::allocate()
{
    const size_t cells = size_t(bricks[0]) * bricks[1] * bricks[2];
    const size_t values = brickCount * channels() * UCR_VOLUME_BRICK_VALUES;
    blockSize = cells * (sizeof(uint32_t) + sizeof(float)) + values * sizeof(uint16_t) + 16;
    block = allocatePages(&blockSize);
    if (!block)
        return false;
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
