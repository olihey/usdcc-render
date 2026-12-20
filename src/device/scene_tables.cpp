#include "device/scene_tables.h"

#include <algorithm>
#include <cmath>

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
    return gpu;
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
    params.clampIndirect = request.clampIndirect;
    params.glossyFilter = request.glossyFilter;
    params.seed = request.seed;
    params.instanceCount = counts.instances;
    params.volumeCount = counts.volumes;
    params.debugView = request.debugView;
    const bool domeSeen = request.domeVisibleToCamera && !(scene && scene->domeIsDefault);
    params.flags = (domeSeen ? UCR_FRAME_DOME_VISIBLE_TO_CAMERA : 0u) | (counts.cutouts ? UCR_FRAME_HAS_CUTOUTS : 0u);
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
