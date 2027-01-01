#include "device/scene_tables.h"

#include "kernel/integrator/cache_types.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <random>
#include <unordered_map>
#include <utility>

namespace ucr {

UcrMeshGpu meshRecord(const MeshDesc& mesh)
{
    UcrMeshGpu gpu{};
    gpu.primvarCount = uint32_t(mesh.primvars.size());
    gpu.triangleCount = uint32_t(mesh.triangleCount());
    if (mesh.isCurves())
        gpu.flags |= UCR_MESH_CURVES | (mesh.spheres ? UCR_MESH_SPHERES : 0u) |
                     (mesh.segmentControls == 2 ? UCR_MESH_STRAIGHT : 0u);
    gpu.keys = mesh.keys;
    gpu.keyPositions = uint32_t(mesh.vertexCount());
    gpu.keyNormals = uint32_t(mesh.normals.size() / 3 / gpu.keys);
    gpu.keyControls = uint32_t(mesh.controls.size() / 4 / gpu.keys);
    if (!mesh.normals.empty())
        gpu.flags |= UCR_MESH_HAS_NORMALS;
    if (mesh.normalsPerCorner)
        gpu.flags |= UCR_MESH_NORMALS_PER_CORNER;
    if (mesh.ribbons)
        gpu.flags |= UCR_MESH_RIBBONS;
    return gpu;
}

UcrInstanceGpu instanceRecord(const InstanceDesc& inst, size_t materialCount)
{
    const double* m = inst.objectToWorld;
    UcrInstanceGpu gpu{};
    // Row vectors to column vectors: row r of the 3x4 matrix is column r of Hydra's.
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            gpu.objectToWorld[r * 4 + c] = float(m[c * 4 + r]);
    // For column vectors the normal matrix is inverse(A)^T with A = transpose(L), L being
    // Hydra's 3x3 part; that is inverse(L), read row by row.
    const double a = m[0], b = m[1], c = m[2];
    const double d = m[4], e = m[5], f = m[6];
    const double g = m[8], h = m[9], k = m[10];
    const double det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    const double inv = std::abs(det) > 1e-30 ? 1.0 / det : 0.0;
    const double n[9] = {(e * k - f * h) * inv, (c * h - b * k) * inv, (b * f - c * e) * inv,
                         (f * g - d * k) * inv, (a * k - c * g) * inv, (c * d - a * f) * inv,
                         (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv};
    for (int i = 0; i < 9; ++i)
        gpu.normalToWorld[i] = float(n[i]);
    gpu.mesh = inst.mesh;
    gpu.material = inst.material < materialCount ? inst.material : 0;
    gpu.primId = inst.primId;
    gpu.instanceId = inst.instanceId;
    gpu.emitterOffset = inst.emitterOffset;
    gpu.linkMask = inst.linkMask;
    gpu.motionKeys = inst.motionKeys;
    gpu.motionOffset = inst.motionOffset;
    gpu.flags = inst.matte ? UCR_INSTANCE_MATTE : 0u;
    if (inst.ranked)
        gpu.flags |= UCR_INSTANCE_RANKED |
                     uint32_t(std::clamp(inst.priority, -UCR_INSTANCE_PRIORITY_ZERO, UCR_INSTANCE_PRIORITY_ZERO - 1) +
                              UCR_INSTANCE_PRIORITY_ZERO)
                         << UCR_INSTANCE_PRIORITY_SHIFT;
    return gpu;
}

namespace {

// A box in world space.
struct Box
{
    double lo[3] = {1e300, 1e300, 1e300};
    double hi[3] = {-1e300, -1e300, -1e300};
    bool empty() const { return lo[0] > hi[0]; }
    void add(const double p[3])
    {
        for (int c = 0; c < 3; ++c)
        {
            lo[c] = std::min(lo[c], p[c]);
            hi[c] = std::max(hi[c], p[c]);
        }
    }
    void add(const Box& b)
    {
        if (!b.empty())
        {
            add(b.lo);
            add(b.hi);
        }
    }
};

// Where an instance of points or curves can be while the shutter is open.
Box worldBounds(const MeshDesc& desc, const UcrInstanceGpu& inst, const std::vector<float>& motion)
{
    Box object;
    float radius = 0.0f;
    for (size_t i = 0; i + 3 < desc.controls.size(); i += 4)
    {
        const double p[3] = {desc.controls[i], desc.controls[i + 1], desc.controls[i + 2]};
        object.add(p);
        radius = std::max(radius, desc.controls[i + 3]);
    }
    Box world;
    if (object.empty())
        return world;
    for (int c = 0; c < 3; ++c)
    {
        object.lo[c] -= radius;
        object.hi[c] += radius;
    }
    // A key's 3x4 matrix, row by row as UcrInstanceGpu has it.
    const auto place = [&](const float* rows) {
        for (int corner = 0; corner < 8; ++corner)
        {
            const double p[3] = {(corner & 1) ? object.hi[0] : object.lo[0], (corner & 2) ? object.hi[1] : object.lo[1],
                                 (corner & 4) ? object.hi[2] : object.lo[2]};
            double q[3];
            for (int r = 0; r < 3; ++r)
                q[r] = rows[r * 4] * p[0] + rows[r * 4 + 1] * p[1] + rows[r * 4 + 2] * p[2] + rows[r * 4 + 3];
            world.add(q);
        }
    };
    if (inst.motionKeys > 1)
        for (uint32_t k = 0; k < inst.motionKeys; ++k)
        {
            // SceneDesc::motion has each key column by column.
            const float* from = motion.data() + (inst.motionOffset + k) * 12;
            float rows[12];
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 4; ++col)
                    rows[r * 4 + col] = from[col * 3 + r];
            place(rows);
        }
    else
        place(inst.objectToWorld);
    return world;
}

// The longest way through one of the mesh's spheres or strands (curves, their segments joined),
// in object space, at any of its keys: a ray that starts inside one leaves it before this far.
float longestWayThrough(const MeshDesc& desc)
{
    const uint32_t keys = std::max(desc.keys, 1u);
    const size_t controls = desc.controls.size() / 4 / keys;
    const uint32_t last = desc.segmentControls - 1;
    double longest = 0.0;
    Box strand;
    float radius = 0.0f;
    const auto finish = [&] {
        if (strand.empty())
            return;
        double d = 0.0;
        for (int c = 0; c < 3; ++c)
            d += (strand.hi[c] - strand.lo[c] + 2.0 * radius) * (strand.hi[c] - strand.lo[c] + 2.0 * radius);
        longest = std::max(longest, std::sqrt(d));
        strand = Box();
        radius = 0.0f;
    };
    for (size_t i = 0; i < desc.segments.size(); ++i)
    {
        // A strand goes on where a segment starts at the control point the one before ends at.
        if (desc.spheres || i == 0 || desc.segments[i] != desc.segments[i - 1] + last)
            finish();
        for (uint32_t k = 0; k < keys; ++k)
            for (uint32_t j = 0; j <= last; ++j)
            {
                const float* p = desc.controls.data() + (k * controls + desc.segments[i] + j) * 4;
                const double q[3] = {p[0], p[1], p[2]};
                strand.add(q);
                radius = std::max(radius, p[3]);
            }
    }
    finish();
    return float(longest);
}

// How much an instance makes things longer at most: the Frobenius norm of its matrices' 3x3.
float stretch(const UcrInstanceGpu& inst, const std::vector<float>& motion)
{
    double most = 0.0;
    const auto of = [&](const float* m, int r0, int r1, int r2) {
        double s = 0.0;
        for (int i : {r0, r1, r2})
            for (int j = 0; j < 3; ++j)
                s += double(m[i + j]) * m[i + j];
        most = std::max(most, std::sqrt(s));
    };
    if (inst.motionKeys > 1)
        for (uint32_t k = 0; k < inst.motionKeys; ++k)
            of(motion.data() + (inst.motionOffset + k) * 12, 0, 3, 6);  // column by column: the 3x3 first
    else
        of(inst.objectToWorld, 0, 4, 8);
    return float(most);
}

}  // namespace

bool isSolid(const MeshDesc& mesh, const std::vector<UcrMaterialGpu>& materials, uint32_t material)
{
    if (!mesh.isCurves())
        return false;
    if (material >= materials.size())
        return true;
    // Of a composite, the surfaces that follow it: any that is hair is met in passing.
    size_t last = material;
    if ((materials[material].flags & UCR_MATERIAL_COMPOSITE) != 0u)
        last = std::min(material + size_t(materials[material].slots[UCR_COMPOSITE_SLOT_COUNT]), materials.size() - 1);
    for (size_t m = material; m <= last; ++m)
        if ((materials[m].flags & UCR_MATERIAL_HAIR) != 0u)
            return false;
    return true;
}

SolidExtent solidExtent(const SceneDesc& scene, const std::vector<UcrMaterialGpu>& materials)
{
    SolidExtent out;
    Box box;
    float reach = 0.0f;
    std::unordered_map<const MeshDesc*, float> through;
    for (const InstanceDesc& desc : scene.instances)
    {
        if (desc.mesh >= scene.meshes.size() || !scene.meshes[desc.mesh])
            continue;
        const MeshDesc& mesh = *scene.meshes[desc.mesh];
        const UcrInstanceGpu inst = instanceRecord(desc, materials.size());
        if (!isSolid(mesh, materials, inst.material))
            continue;
        box.add(worldBounds(mesh, inst, scene.motion));
        auto known = through.find(&mesh);
        if (known == through.end())
            known = through.emplace(&mesh, longestWayThrough(mesh)).first;
        reach = std::max(reach, known->second * stretch(inst, scene.motion));
    }
    if (box.empty())
        return out;
    double size = 0.0, far = 1.0;
    for (int c = 0; c < 3; ++c)
    {
        out.bounds[c] = float(0.5 * (box.lo[c] + box.hi[c]));
        size += (box.hi[c] - box.lo[c]) * (box.hi[c] - box.lo[c]);
        far = std::max(far, std::max(std::fabs(box.lo[c]), std::fabs(box.hi[c])));
    }
    // A little beyond, where nothing inside is.
    out.bounds[3] = float(0.5 * std::sqrt(size) * 1.001 + 1e-4 * far);
    out.reach = std::max(reach * 1.001f + float(1e-4 * far), 1e-6f);
    return out;
}

bool volumeRecord(const VolumeDesc& volume, const VolumeInstanceDesc& inst, UcrVolumeGpu* out)
{
    UcrVolumeGpu gpu{};
    // Voxels to the world, whose inverse the kernels need; rows of m are for row vectors.
    double m[4][4] = {};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            for (int k = 0; k < 4; ++k)
                m[r][c] += volume.gridToVolume[r * 4 + k] * inst.volumeToWorld[k * 4 + c];
    const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (!(std::abs(det) > 1e-300))
        return false;
    for (int r = 0; r < 3; ++r)
    {
        double offset = 0.0;
        for (int c = 0; c < 3; ++c)
        {
            // The inverse's element (c, r), which for column vectors is at row r, column c.
            const int a = (r + 1) % 3, b = (r + 2) % 3, d = (c + 1) % 3, e = (c + 2) % 3;
            const double inverse = (m[a][d] * m[b][e] - m[a][e] * m[b][d]) / det;
            gpu.worldToGrid[r * 4 + c] = float(inverse);
            offset -= m[3][c] * inverse;
        }
        gpu.worldToGrid[r * 4 + 3] = float(offset);
    }
    for (int k = 0; k < 3; ++k)
    {
        gpu.bricks[k] = volume.bricks[k];
        gpu.extinction[k] = volume.extinction[k];
        gpu.albedo[k] = volume.albedo[k];
        gpu.emission[k] = volume.emission[k];
    }
    gpu.channels = volume.channels();
    gpu.extinctionChannels = volume.extinctionChannels;
    gpu.scatteringChannels = volume.scatteringChannels;
    gpu.emissionChannels = volume.emissionChannels;
    gpu.anisotropy = volume.anisotropy;
    gpu.primId = inst.primId;
    gpu.instanceId = inst.instanceId;
    gpu.linkMask = inst.linkMask;
    gpu.flags = inst.matte ? UCR_INSTANCE_MATTE : 0u;
    *out = gpu;
    return true;
}

std::vector<UcrMaterialGpu> materialTable(const SceneDesc& scene)
{
    std::vector<UcrMaterialGpu> materials = scene.materials;
    if (materials.empty())
        materials.push_back(defaultMaterial());
    return materials;
}

bool sceneMoves(const SceneDesc& scene)
{
    return !scene.motion.empty() ||
           std::any_of(scene.meshes.begin(), scene.meshes.end(), [](const auto& mesh) { return mesh->keys > 1; });
}

bool sceneHasCutouts(const std::vector<UcrMaterialGpu>& materials)
{
    return std::any_of(materials.begin(), materials.end(),
                       [](const UcrMaterialGpu& m) { return (m.flags & UCR_MATERIAL_HAS_OPACITY) != 0u; });
}

bool sceneHasPriorities(const SceneDesc& scene)
{
    return std::any_of(scene.instances.begin(), scene.instances.end(),
                       [](const InstanceDesc& inst) { return inst.ranked; });
}

namespace {

// The parts of OpenPBR a material may have somewhere.
uint32_t materialParts(const UcrMaterialGpu& m)
{
    const uint32_t features = m.flags >> UCR_MATERIAL_FEATURE_SHIFT;
    return ((m.flags & UCR_MATERIAL_HAS_COAT) != 0u ? UCR_PART_COAT : 0u) |
           ((m.flags & UCR_MATERIAL_HAS_FUZZ) != 0u ? UCR_PART_FUZZ : 0u) |
           ((m.flags & UCR_MATERIAL_HAS_THIN_FILM) != 0u ? UCR_PART_THIN_FILM : 0u) |
           ((m.flags & UCR_MATERIAL_THIN_WALLED) != 0u ? UCR_PART_THIN_WALLED : 0u) |
           ((features & UCR_FEATURE_DISPERSION) != 0u ? UCR_PART_DISPERSION : 0u) |
           ((features & UCR_FEATURE_TRANSLUCENCY) != 0u ? UCR_PART_TRANSLUCENCY : 0u) |
           ((features & UCR_FEATURE_METALLIC) != 0u ? UCR_PART_METAL : 0u);
}

// About what the parts cost: the layers hold all that is below them several times over.
int partsCost(uint32_t parts)
{
    int cost = 0;
    for (const auto& [part, share] : {std::pair<uint32_t, int>{UCR_PART_FUZZ, 8}, {UCR_PART_COAT, 6},
                                      {UCR_PART_DISPERSION, 4}, {UCR_PART_TRANSLUCENCY, 3}, {UCR_PART_THIN_FILM, 3},
                                      {UCR_PART_METAL, 1}, {UCR_PART_THIN_WALLED, 1}})
        cost += (parts & part) != 0u ? share : 0;
    return cost;
}

}  // namespace

uint64_t bsdfKinds(const std::vector<UcrMaterialGpu>& materials, size_t most)
{
    std::vector<uint32_t> kinds;
    uint32_t plain = 0u;  // the parts of all the plain ones, which are one kind
    bool hasPlain = false;
    for (const UcrMaterialGpu& m : materials)
    {
        if ((m.flags & (UCR_MATERIAL_HAIR | UCR_MATERIAL_COMPOSITE)) != 0u)
            continue;
        const uint32_t parts = materialParts(m);
        if ((parts & UCR_PARTS_LARGE) == 0u)
        {
            plain |= parts;
            hasPlain = true;
        }
        else if (std::find(kinds.begin(), kinds.end(), parts) == kinds.end())
            kinds.push_back(parts);
    }
    if (hasPlain || kinds.empty())
        kinds.push_back(plain);
    while (kinds.size() > most)
    {
        // The two whose hits lose least by sharing their code.
        size_t a = 0, b = 1;
        int least = INT_MAX;
        for (size_t i = 0; i < kinds.size(); ++i)
            for (size_t k = i + 1; k < kinds.size(); ++k)
            {
                const int loss = 2 * partsCost(kinds[i] | kinds[k]) - partsCost(kinds[i]) - partsCost(kinds[k]);
                if (loss < least)
                {
                    least = loss;
                    a = i;
                    b = k;
                }
            }
        const uint32_t both = kinds[a] | kinds[b];
        kinds.erase(kinds.begin() + long(b));
        kinds.erase(kinds.begin() + long(a));
        if (std::find(kinds.begin(), kinds.end(), both) == kinds.end())
            kinds.push_back(both);
    }
    std::sort(kinds.begin(), kinds.end(), [](uint32_t a, uint32_t b) {
        const int costA = partsCost(a), costB = partsCost(b);
        return costA != costB ? costA < costB : a < b;
    });
    uint64_t packed = 0;
    for (size_t i = 0; i < kinds.size(); ++i)
        packed |= uint64_t(0x80u | kinds[i]) << (8 * i);
    return packed;
}

bool bsdfKindsCalled(uint64_t kinds)
{
    constexpr int kMostInlined = 6;
    int large = 0;
    for (; kinds != 0; kinds >>= 8)
        large += (kinds & UCR_PARTS_LARGE) != 0u ? 1 : 0;
    return large > kMostInlined;
}

bool bsdfKindsCover(uint64_t kinds, uint64_t wanted)
{
    for (; wanted != 0; wanted >>= 8)
    {
        const uint64_t parts = wanted & 0xffu;
        bool found = false;
        for (uint64_t k = kinds; k != 0 && !found; k >>= 8)
            found = (k & parts) == parts;
        if (!found)
            return false;
    }
    return true;
}

std::vector<UcrTextureGpu> textureTable(const SceneDesc& scene, std::vector<const TextureImage*>* images)
{
    const auto usable = [](const TextureImage* image) {
        return image && image->width > 0 && image->height > 0 ? image : nullptr;
    };
    std::vector<UcrTextureGpu> table(scene.textures.size());
    images->assign(scene.textures.size(), nullptr);
    for (size_t i = 0; i < scene.textures.size(); ++i)
    {
        const TextureDesc& t = scene.textures[i];
        if (t.tiles.empty())
        {
            (*images)[i] = usable(t.image.get());
            continue;
        }
        int count = 0;
        for (const TextureDesc::Tile& tile : t.tiles)
            count = std::max(count, tile.index + 1);
        const size_t first = table.size();
        table[i].flags = UCR_TEXTURE_UDIM;
        table[i].udimFirst = uint32_t(first);
        table[i].udimCount = uint32_t(count);
        table.resize(first + size_t(count), UcrTextureGpu{});
        images->resize(table.size(), nullptr);
        for (const TextureDesc::Tile& tile : t.tiles)
            (*images)[first + size_t(tile.index)] = usable(tile.image.get());
    }
    return table;
}

bool hasLightChoice(const SceneDesc& scene)
{
    if (scene.infiniteLightCount + scene.emitters.size() > 1u)
        return true;
    // The infinite lights come first, and of the domes only those with an image are among them.
    return scene.infiniteLightCount == 1u && scene.lights[0].type == UCR_LIGHT_DOME;
}

UcrFrameParams frameParams(const FrameRequest& request, const SceneDesc* scene, const SceneCounts& counts)
{
    UcrFrameParams params{};
    for (int i = 0; i < 16; ++i)
    {
        params.clipToWorld[i] = float(request.clipToWorld[i]);
        params.worldToClip[i] = float(request.worldToClip[i]);
    }
    for (int i = 0; i < 2; ++i)
    {
        params.ndcScale[i] = request.ndcScale[i];
        params.ndcOffset[i] = request.ndcOffset[i];
    }
    for (int i = 0; i < 2; ++i)
    {
        params.lensNear[i] = request.lensNear[i];
        params.lensFar[i] = request.lensFar[i];
    }
    for (int i = 0; i < 4; ++i)
        params.solidBounds[i] = counts.solids.bounds[i];
    params.solidReach = counts.solids.reach;
    params.pixelOffsetX = request.pixelOffset[0];
    params.pixelOffsetY = request.pixelOffset[1];
    params.sampledLightCount = scene ? scene->sampledLightCount : 0u;
    params.infiniteLightCount = scene ? scene->infiniteLightCount : 0u;
    params.emitterCount = scene ? uint32_t(scene->emitters.size()) : 0u;
    params.lightCount = scene ? uint32_t(scene->lights.size()) : 0u;
    params.width = params.outputWidth = uint32_t(request.width);
    params.height = params.outputHeight = uint32_t(request.height);
    params.blend = 1.0f;
    params.sampleIndex = request.sampleIndex;
    params.samplesPerPixel = std::max<uint32_t>(request.samplesPerPixel, 1);
    params.maxBounces = request.maxBounces;
    // The clamp is of the image, a path's light is the scene's: what the exposure makes of it later.
    params.exposure = request.exposure > 0.0f && std::isfinite(request.exposure) ? request.exposure : 1.0f;
    params.clampIndirect = request.clampIndirect / params.exposure;
    params.glossyFilter = request.glossyFilter;
    params.seed = request.seed;
    params.instanceCount = counts.instances;
    params.volumeCount = counts.volumes;
    params.debugView = request.debugView;
    const bool domeSeen = request.domeVisibleToCamera && !(scene && scene->domeIsDefault);
    params.flags = (domeSeen ? UCR_FRAME_DOME_VISIBLE_TO_CAMERA : 0u) | (counts.cutouts ? UCR_FRAME_HAS_CUTOUTS : 0u) |
                   (request.fastBsdf ? UCR_FRAME_FAST_BSDF : 0u) |
                   (scene && scene->hidesFromCamera ? UCR_FRAME_CAMERA_MASK : 0u) |
                   (scene && hasLightChoice(*scene) ? UCR_FRAME_LIGHT_CHOICE : 0u) |
                   (counts.nested ? UCR_FRAME_NESTED : 0u);
    params.textureCount = counts.textures;
    params.noiseThreshold = std::max(request.noiseThreshold, 0.0f);
    params.minSamples = std::max<uint32_t>(request.minSamples, 2);
    params.maxSamples = request.maxSamples;
    params.frameTime = request.frameTime;
    params.frame = request.frame;
    params.cameraKeys = uint32_t(std::min<size_t>(request.cameraMotion.size() / 16, UCR_MAX_CAMERA_KEYS));
    std::copy_n(request.cameraMotion.begin(), params.cameraKeys * 16, params.cameraMotion);
    return params;
}

void interactiveSize(int width, int height, float scale, int* inputWidth, int* inputHeight)
{
    *inputWidth = std::clamp(int(std::ceil(float(width) * scale)), 1, std::max(width, 1));
    *inputHeight = std::clamp(int(std::ceil(float(height) * scale)), 1, std::max(height, 1));
}

void interactiveJitter(uint32_t frame, float* out)
{
    const auto radicalInverse = [](uint32_t i, uint32_t base) {
        float f = 1.0f, r = 0.0f;
        for (; i > 0u; i /= base)
        {
            f /= float(base);
            r += f * float(i % base);
        }
        return r;
    };
    const uint32_t i = frame % 32u + 1u;
    out[0] = radicalInverse(i, 2) - 0.5f;
    out[1] = radicalInverse(i, 3) - 0.5f;
}

void interactiveParams(UcrFrameParams& params, int inputWidth, int inputHeight)
{
    params.width = uint32_t(inputWidth);
    params.height = uint32_t(inputHeight);
    params.ndcScale[0] *= float(params.outputWidth) / float(params.width);
    params.ndcScale[1] *= float(params.outputHeight) / float(params.height);
    params.samplesPerPixel = 1;
    params.cameraKeys = 0;
    params.debugView = UCR_DEBUG_VIEW_NONE;
    params.flags |= UCR_FRAME_INTERACTIVE;
}

std::vector<float> initialCacheParameters()
{
    std::vector<float> parameters(UCR_CACHE_PARAMETERS);
    std::mt19937 random(1);
    std::uniform_real_distribution<float> small(-1e-2f, 1e-2f), even(-1.0f, 1.0f);
    for (size_t i = 0; i < parameters.size(); ++i)
    {
        const size_t w = i - std::min<size_t>(i, UCR_CACHE_GRID);
        const bool bias = w % (UCR_CACHE_WIDTH + 1) == UCR_CACHE_WIDTH;
        parameters[i] = i < UCR_CACHE_GRID ? small(random)
                        : bias             ? 0.0f
                                           : even(random) * std::sqrt(6.0f / float(UCR_CACHE_WIDTH));
        if (w >= 2 * UCR_CACHE_LAYER)
            parameters[i] = bias ? -1.0f : parameters[i] * 0.1f;
    }
    return parameters;
}

UcrAovFrame aovFrame(const FrameRequest& request)
{
    UcrAovFrame frame{};
    frame.channelCount = uint32_t(std::min<size_t>(request.aovs.size(), UCR_MAX_AOVS));
    frame.cryptoMask = request.cryptoMask;
    for (uint32_t k = 0; k < UCR_CRYPTO_LAYERS; ++k)
        frame.cryptoLayers += request.cryptoMask >> k & 1u;
    for (int i = 0; i < 16; ++i)
        frame.worldToView[i] = float(request.worldToView[i]);
    for (uint32_t c = 0; c < frame.channelCount; ++c)
    {
        frame.channels[c] = request.aovs[c];
        if (request.aovs[c].type != UCR_AOV_LPE || frame.lpeCount == UCR_MAX_LPES || !request.lpes ||
            request.aovs[c].param >= request.lpes->start.size())
            continue;
        frame.lpeStart[frame.lpeCount] = request.lpes->start[request.aovs[c].param];
        frame.lpeChannel[frame.lpeCount++] = c;
    }
    return frame;
}

GuideStep guideStep(const UcrFrameParams& params)
{
    const uint32_t s = params.sampleIndex, previous = s - std::min(s, params.samplesPerPixel);
    if (s == 0u)
        return GuideStep::Clear;
    if (previous >= UCR_GUIDE_TRAIN_SAMPLES)
        return GuideStep::None;
    // Exponential early refits (1, 2, 4, 8, 16, 32), then every 16 samples up to UCR_GUIDE_TRAIN_SAMPLES.
    if (s <= 32u)
    {
        for (uint32_t k = 1u; k <= 32u; k <<= 1u)
            if (previous < k && s >= k)
                return GuideStep::Build;
        return GuideStep::None;
    }
    return s / 16u != previous / 16u ? GuideStep::Build : GuideStep::None;
}

bool checksNoise(const UcrFrameParams& params)
{
    const uint32_t samples = params.sampleIndex + params.samplesPerPixel;
    return params.noiseThreshold > 0.0f && samples >= params.minSamples && samples % 4u == 0u;
}

}  // namespace ucr
