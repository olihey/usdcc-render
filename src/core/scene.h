// The scene as the renderer sees it, built by the Hydra layer and handed to a device. No Hydra
// or GPU types here (docs/ARCHITECTURE.md §3).
//
// Meshes are shared, immutable objects: a changed mesh is a new object, so a device can keep
// what it built for a mesh for as long as the same object is in the scene. Prims with the same
// geometry share one.
#pragma once

#include "kernel/film/aov_types.h"
#include "kernel/scene/scene_types.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ucr {

// A run of values that something else owns.
template <class T>
struct ArrayView
{
    const T* first = nullptr;
    size_t count = 0;

    const T* data() const { return first; }
    size_t size() const { return count; }
    bool empty() const { return count == 0; }
    const T& operator[](size_t i) const { return first[i]; }
};

// What a mesh is made from (makeMesh).
struct MeshArrays
{
    // A mesh that changes shape while the shutter is open has its positions, normals and controls
    // this many times over, at even times from when it opens to when it closes.
    uint32_t keys = 1;
    std::vector<float> positions;       // xyz per vertex, object space
    std::vector<float> normals;         // xyz per vertex or per triangle corner, may be empty
    bool normalsPerCorner = false;
    // Seen from both sides. Emissive one-sided meshes are sampled as lights from the front only
    // (the side of the triangles' winding).
    bool doubleSided = false;
    // Curves as flat ribbons (hydra/curves.cpp). Each piece has four vertices in a row: the two sides
    // of its start and the two of its end, its triangles being 0 1 3 and 0 3 2. With n the normal and s
    // from the first side to the second, n x s goes along the curve: that is the surface's tangent.
    bool ribbons = false;
    std::vector<uint32_t> triangles;    // three vertex indices per triangle
    std::vector<int32_t> faceIds;       // authored face of each triangle

    // Round curves instead of triangles: straight or cubic Bezier segments, connected where one
    // starts at the control point the one before ends at. positions and normals are empty then, and
    // triangles holds for each segment the vertices of its two ends, the second one twice, which is
    // how primvars are read (their values being per end, or per curve in faceIds).
    std::vector<float> controls;     // xyz and radius
    std::vector<uint32_t> segments;  // first control point of each
    uint32_t segmentControls = 4;    // control points of a segment: 4, or 2 for straight ones
    bool spheres = false;            // each segment stands for a sphere

    // Numeric primvars other than points and normals, ready for the kernels: uniform ones per
    // triangle, face-varying ones per triangle corner.
    struct Primvar
    {
        uint32_t name = 0;  // primvarNameId
        uint32_t width = 1;
        uint32_t interpolation = UCR_PRIMVAR_CONSTANT;
        std::vector<float> data;
    };
    std::vector<Primvar> primvars;
};

// The same, in one block of memory that starts and ends on a page: a GPU that shares memory with
// the CPU reads it in place, so a mesh is in memory once. It never changes.
struct MeshDesc
{
    MeshDesc() = default;
    ~MeshDesc();
    MeshDesc(const MeshDesc&) = delete;
    MeshDesc& operator=(const MeshDesc&) = delete;

    void* block = nullptr;
    size_t blockSize = 0;

    uint32_t keys = 1;
    ArrayView<float> positions;
    ArrayView<float> normals;
    bool normalsPerCorner = false;
    bool doubleSided = false;
    bool ribbons = false;
    ArrayView<uint32_t> triangles;
    ArrayView<int32_t> faceIds;
    ArrayView<float> controls;  // round curves, as in MeshArrays
    ArrayView<uint32_t> segments;
    uint32_t segmentControls = 4;
    bool spheres = false;
    struct Primvar
    {
        uint32_t name = 0;
        uint32_t width = 1;
        uint32_t interpolation = UCR_PRIMVAR_CONSTANT;
        ArrayView<float> data;
    };
    std::vector<Primvar> primvars;

    // Of a mesh that deforms: what stays the same as it does, a mesh without positions and normals that
    // all its shapes share. Its own block has those two alone then; the other arrays are the frame's. What
    // a device built for one shape can be refitted to another of the same frame.
    std::shared_ptr<const MeshDesc> frame;
    // Of a frame: the memory of a shape that is gone, for the next one. New memory costs time, as the
    // system clears it page by page.
    mutable std::mutex spareMutex;
    mutable void* spare = nullptr;
    mutable size_t spareSize = 0;

    size_t vertexCount() const { return positions.size() / 3 / keys; }
    size_t triangleCount() const { return triangles.size() / 3; }  // or segments
    bool isCurves() const { return !segments.empty(); }
};

// Null when there is no memory for it.
std::shared_ptr<const MeshDesc> makeMesh(const MeshArrays& arrays);

// A shape of frame, with room for so many floats of positions and normals (of all its keys), which fill
// writes, every one of them. Null when there is no memory for it.
std::shared_ptr<const MeshDesc> makeShape(std::shared_ptr<const MeshDesc> frame, size_t positions, size_t normals,
                                          const std::function<void(float* positions, float* normals)>& fill);

struct InstanceDesc
{
    uint32_t mesh = 0;      // index into SceneDesc::meshes
    uint32_t material = 0;  // index into SceneDesc::materials
    // Object to world for row vectors (p' = p * M), row-major, as Hydra stores it.
    double objectToWorld[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    int32_t primId = -1;
    int32_t instanceId = -1;
    uint32_t emitterOffset = UCR_NO_EMITTER;  // UcrInstanceGpu::emitterOffset
    uint32_t linkMask = UCR_LINK_EVERYONE;    // UcrInstanceGpu::linkMask
    bool matte = false;                       // UCR_INSTANCE_MATTE
    // Its priority among dielectrics that overlap, more for what wins, when its prim says one
    // (UCR_INSTANCE_RANKED).
    bool ranked = false;
    int32_t priority = 0;
    // Where it is while the shutter is open, when it moves: that many keys of SceneDesc::motion, at
    // even times, from this one on.
    uint32_t motionKeys = 1;
    uint32_t motionOffset = 0;
    uint32_t cryptoIds[UCR_CRYPTO_LAYERS] = {0, 0, 0};  // cryptoHash of SceneDesc::cryptoNames
};

// A medium in space, as the kernels read it (UcrVolumeGpu says what its values are); like a mesh in
// one block of memory, shared and never changed.
struct VolumeDesc
{
    VolumeDesc() = default;
    ~VolumeDesc();
    VolumeDesc(const VolumeDesc&) = delete;
    VolumeDesc& operator=(const VolumeDesc&) = delete;

    void* block = nullptr;
    size_t blockSize = 0;

    uint32_t bricks[3] = {0, 0, 0};
    size_t brickCount = 0;  // those with something in them
    // Its place in the block: indices, majorants and values.
    uint32_t* index = nullptr;
    float* majorants = nullptr;
    uint16_t* data = nullptr;
    uint32_t extinctionChannels = 1;
    uint32_t scatteringChannels = 0;
    uint32_t emissionChannels = 0;
    float anisotropy = 0.0f;
    float extinction[3] = {1.0f, 1.0f, 1.0f};
    float albedo[3] = {0.0f, 0.0f, 0.0f};
    float emission[3] = {0.0f, 0.0f, 0.0f};
    // Its voxels, counted from 0 at the first brick, to the space of its prim, for row vectors.
    double gridToVolume[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    uint32_t channels() const { return extinctionChannels + scatteringChannels + emissionChannels; }
    // Memory for what bricks, brickCount and the channels say; false when there is none.
    bool allocate();
};

struct VolumeInstanceDesc
{
    uint32_t volume = 0;  // index into SceneDesc::volumes
    double volumeToWorld[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    int32_t primId = -1;
    int32_t instanceId = -1;
    uint32_t linkMask = UCR_LINK_EVERYONE;
    bool matte = false;

    bool operator==(const VolumeInstanceDesc& o) const
    {
        return volume == o.volume && std::equal(volumeToWorld, volumeToWorld + 16, o.volumeToWorld) &&
               primId == o.primId && instanceId == o.instanceId && linkMask == o.linkMask && matte == o.matte;
    }
};

// Texels of a texture, RGBA, rows bottom to top: row 0 is t = 0 of the texture coordinates, as
// USD's st has it. Colour data that is sRGB encoded stays so in Rgba8Srgb (the GPU decodes it);
// every other format holds linear values.
struct TextureImage
{
    // Grey (R) and grey-alpha (RG) images read as (g, g, g, 1) and (g, g, g, a).
    enum class Format
    {
        R8,
        R8Srgb,
        Rg8,
        Rgba8,
        Rgba8Srgb,
        R16Float,
        Rg16Float,
        Rgba16Float,
        Rgba32Float,
    };
    int width = 0;
    int height = 0;
    Format format = Format::Rgba8;

    size_t bytesPerPixel() const
    {
        switch (format)
        {
        case Format::R8:
        case Format::R8Srgb: return 1;
        case Format::Rg8:
        case Format::R16Float: return 2;
        case Format::Rg16Float:
        case Format::Rgba8:
        case Format::Rgba8Srgb: return 4;
        case Format::Rgba16Float: return 8;
        case Format::Rgba32Float: return 16;
        }
        return 4;
    }

    // The texels, rows bottom to top. A device that keeps its own copy releases them; asked for
    // again, they are read from the file again (null if they cannot be).
    std::shared_ptr<const std::vector<uint8_t>> pixels() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (!_pixels && reload)
        {
            std::vector<uint8_t> loaded = reload();
            if (loaded.size() == size_t(width) * size_t(height) * bytesPerPixel())
                _pixels = std::make_shared<const std::vector<uint8_t>>(std::move(loaded));
        }
        return _pixels;
    }
    void setPixels(std::vector<uint8_t> pixels)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _pixels = std::make_shared<const std::vector<uint8_t>>(std::move(pixels));
        _mips.reset();
    }
    // Frees the texels if they can be read again.
    void releasePixels() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (reload)
        {
            _pixels.reset();
            _mips.reset();
        }
    }
    std::function<std::vector<uint8_t>()> reload;

    struct MipLevel
    {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> pixels;
    };
    // Makes the smaller levels ahead, where images are loaded side by side: buildTextureMipChain then
    // has them for whoever asks first, and makes them again for others. Not of an image larger than 4K,
    // whose texels as floats would take much memory many times over; those wait for their turn.
    void prepareMipChain() const;
    std::unique_ptr<std::vector<MipLevel>> takeMipChain() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        return std::move(_mips);
    }

private:
    mutable std::mutex _mutex;
    mutable std::shared_ptr<const std::vector<uint8_t>> _pixels;
    mutable std::unique_ptr<std::vector<MipLevel>> _mips;  // made ahead and not taken yet
};

// Builds mip levels 1 .. N-1 for image via linear-space 2x2 box filtering (sRGB decoded before
// averaging and re-encoded after). Empty for 1x1 or unloaded images.
std::vector<TextureImage::MipLevel> buildTextureMipChain(const TextureImage& image);

// A texture a material reads, by file and the colour space its texels are in ("auto" decides by
// the file's format, as UsdUVTexture does). image is null when the file could not be read; the
// material's default value stands in.
struct TextureDesc
{
    std::string path;  // may hold <UDIM>
    std::string colorSpace;
    // Of a dome light's image: its format by UsdLux (texture:format), where that is not a lat-long or may
    // not be one. The image is made into a lat-long once it is read; empty for any other texture.
    std::string layout;
    std::shared_ptr<const TextureImage> image;
    // A UDIM set: its tiles, by index (tile number - 1001, so u + 10 v of the tile's corner).
    struct Tile
    {
        int index = 0;
        std::shared_ptr<const TextureImage> image;
    };
    std::vector<Tile> tiles;
};

struct SceneDesc
{
    std::vector<std::shared_ptr<const MeshDesc>> meshes;
    std::vector<UcrMaterialGpu> materials;
    std::vector<UcrInstr> materialCode;     // the programs of all materials
    std::vector<float> materialConstants;  // and their constants
    std::vector<TextureDesc> textures;      // indexed by the programs' IMAGE instructions
    std::vector<InstanceDesc> instances;
    std::vector<float> motion;  // of moving instances, 12 floats a key: objectToWorld without its last column
    std::vector<std::shared_ptr<const VolumeDesc>> volumes;
    std::vector<VolumeInstanceDesc> volumeInstances;
    std::vector<UcrLightGpu> lights;
    std::vector<float> lightData;  // dome importance maps (UcrLightGpu::dataOffset)
    uint32_t sampledLightCount = 0;  // the lights next event estimation picks from come first
    uint32_t infiniteLightCount = 0;  // and of them, distant lights and the domes that are sampled first
    std::vector<UcrLightTreeNodeGpu> lightTree;
    std::vector<UcrEmitterGpu> emitters;
    // The names of the light groups lights are in: group g (UcrLightGpu::group) is lightGroups[g - 1].
    std::vector<std::string> lightGroups;
    // Cryptomatte's manifests, each layer's names by their hash; empty until an image wants them.
    std::map<uint32_t, std::string> cryptoNames[UCR_CRYPTO_LAYERS];
    float domeRadiance[3] = {0.0f, 0.0f, 0.0f};
    // The dome stands in for the lights of a scene that has none: it lights the scene but is
    // never seen by camera rays, so an application's own background shows through (alpha 0).
    bool domeIsDefault = false;
    // Something is not seen by camera rays: it lacks UCR_LINK_EVERYONE in its linkMask.
    bool hidesFromCamera = false;
    // Increases with every change, so a device can tell whether it has this scene already.
    uint64_t version = 0;
    // Increases when materials, lights or anything but the place of instances changed: what an
    // image of the scene before says about its light no longer holds.
    uint64_t shadingVersion = 0;
};

// The surface of geometry without a material: UsdPreviewSurface's defaults.
UcrMaterialGpu defaultMaterial();

// A stable id for a primvar name, the same for the life of the process. "st" is
// UCR_PRIMVAR_ST.
uint32_t primvarNameId(const std::string& name);

}  // namespace ucr
