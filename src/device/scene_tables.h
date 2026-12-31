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
// Whether some instance says a priority among dielectrics that overlap (UCR_FRAME_NESTED).
bool sceneHasPriorities(const SceneDesc& scene);
// The kinds of materials there are, for a fast BSDF compiled for each (kernel/closure/bsdf_kind.h): a
// byte for each from the lowest on, 0x80 and its UCR_PART_*. A kind with less comes before one with
// more, and every material's parts are in some kind. At most 8: beyond that, like ones become one.
// most: fewer than 8, for kernels that have room for no more (Metal's, UCR_METAL_BSDF_KINDS).
uint64_t bsdfKinds(const std::vector<UcrMaterialGpu>& materials, size_t most = 8);
// Whether kernels with those kinds are to call the closures of the large ones (UCR_PARTS_LARGE), and the hit
// with them, or to have it all inlined. Inlined is faster, by up to two fifths, but each copy takes longer to
// compile and leaves less to gain: with eight of them nothing, for 19 seconds instead of 8.
bool bsdfKindsCalled(uint64_t kinds);
// Whether kernels with some kinds do for materials of others.
bool bsdfKindsCover(uint64_t kinds, uint64_t wanted);

// The table of a scene's textures: first as its programs number them, then the tiles of UDIM sets.
// images has the image of each entry that is loaded, null for the others; a backend sets handles.
std::vector<UcrTextureGpu> textureTable(const SceneDesc& scene, std::vector<const TextureImage*>* images);

// Points and curves whose material is not hair are solid, as Embree's are: tracers that do not
// see their walls from inside search for them (kernel/integrator/solids.h).
bool isSolid(const MeshDesc& mesh, const std::vector<UcrMaterialGpu>& materials, uint32_t material);
// A sphere around them and the longest way through one of them; reach 0 when there are none.
struct SolidExtent
{
    float bounds[4] = {};  // centre and radius
    float reach = 0.0f;
};
SolidExtent solidExtent(const SceneDesc& scene, const std::vector<UcrMaterialGpu>& materials);

// What a device counted when it built the scene.
struct SceneCounts
{
    uint32_t instances = 0;
    uint32_t volumes = 0;
    uint32_t textures = 0;
    bool cutouts = false;
    SolidExtent solids;
    bool nested = false;  // sceneHasPriorities
};

// Whether next event estimation has a choice between lights (UCR_FRAME_LIGHT_CHOICE).
bool hasLightChoice(const SceneDesc& scene);

UcrFrameParams frameParams(const FrameRequest& request, const SceneDesc* scene, const SceneCounts& counts);

// Interactive frames (kernel/integrator/interactive.h): the size a film's are traced at,
void interactiveSize(int width, int height, float scale, int* inputWidth, int* inputHeight);
// the jitter of one, from the pixel centre in traced pixels with y up (Halton 2, 3 over 32 frames),
void interactiveJitter(uint32_t frame, float* out);
// and frameParams for one traced at inputWidth x inputHeight: a sample a pixel through the lens's
// centre at the frame's own time, without a debug view. Its jitter and the frame before it are the
// backend's to fill in.
void interactiveParams(UcrFrameParams& params, int inputWidth, int inputHeight);
// The radiance cache's parameters before it has learnt anything (kernel/integrator/cache.h): small
// features, the layers' weights at random for their width, the last layer's tenfold smaller and its
// biases at -1 (little light, at first).
std::vector<float> initialCacheParameters();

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
