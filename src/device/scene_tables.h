// What every backend makes of a scene and a frame's request for the kernels, the same for all of
// them; only where memory is differs (docs/ARCHITECTURE.md §5).
#pragma once

#include "device/device.h"
#include "kernel/film/aov_types.h"
#include "kernel/scene/scene_types.h"

#include <cstdint>
#include <vector>

namespace ucr {

// A mesh but for its pointers.
UcrMeshGpu meshRecord(const MeshDesc& mesh);
UcrInstanceGpu instanceRecord(const InstanceDesc& inst, size_t materialCount);
// A volume but for its pointers; false when its place has no inverse.
bool volumeRecord(const VolumeDesc& volume, const VolumeInstanceDesc& inst, UcrVolumeGpu* gpu);
// The scene's materials, or the default one.
std::vector<UcrMaterialGpu> materialTable(const SceneDesc& scene);
// Whether anything is somewhere else, or of another shape, while the shutter is open.
bool sceneMoves(const SceneDesc& scene);
bool sceneHasCutouts(const std::vector<UcrMaterialGpu>& materials);

// The table of a scene's textures: first as its programs number them, then the tiles of UDIM sets.
// images has the image of each entry that is loaded, null for the others; a backend sets handles.
std::vector<UcrTextureGpu> textureTable(const SceneDesc& scene, std::vector<const TextureImage*>* images);

// What a device counted when it built the scene.
struct SceneCounts
{
    uint32_t instances = 0;
    uint32_t volumes = 0;
    uint32_t textures = 0;
    bool cutouts = false;
};
UcrFrameParams frameParams(const FrameRequest& request, const SceneDesc* scene, const SceneCounts& counts);

// A frame's AOVs but for its pointers.
UcrAovFrame aovFrame(const FrameRequest& request);

// Path guiding: what is done to its grid before a frame's samples. The distributions change most in
// the first samples; later they are refitted every eighth sample (that reads the whole grid), and
// once training ends (UCR_GUIDE_TRAIN_SAMPLES) no more. Between refits samples keep using the last
// ones, which keeps each sample's pdfs consistent.
enum class GuideStep { None, Clear, Build };
GuideStep guideStep(const UcrFrameParams& params);

// Whether the film is looked through for pixels that may stop after a frame: at even sample counts
// from minSamples on, every fourth sample, as that costs two passes over it.
bool checksNoise(const UcrFrameParams& params);

}  // namespace ucr
