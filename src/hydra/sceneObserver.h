// Builds the renderer's scene from the terminal scene index (docs/ARCHITECTURE.md §4.2): meshes,
// instancers (point and native instancing, nested), UsdPreviewSurface and MaterialX surface
// constants, dome and distant lights.
//
// Notices only record what changed; the scene is rebuilt when the render pass asks for it.
// Triangulated meshes are kept per prim path until their topology or primvars change, and
// the device keeps what it built for each mesh object, so edits that do not touch geometry
// cost a scene traversal and an instance rebuild.
#pragma once

#include "core/dome_map.h"
#include "core/scene.h"
#include "hydra/backPlate.h"
#include "hydra/displacement.h"
#include "hydra/faceParts.h"
#include "hydra/shutter.h"
#include "hydra/subdivision.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/range3f.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/sceneIndexObserver.h>
#include <pxr/usd/sdf/path.h>

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ucr {
struct NetworkDesc;
}

PXR_NAMESPACE_OPEN_SCOPE

class HdRenderIndex;

// The light a surface gives as well, as radiance: a mesh light's (UsdLux's MeshLightAPI).
struct HdUcrSurfaceLight
{
    // materialSyncMode: materialGlowTintsLight, independent, noMaterialResponse.
    enum class Sync
    {
        Tint,
        Add,
        Alone,
    };
    bool on = false;
    Sync sync = Sync::Tint;
    GfVec3f radiance{0.0f};
};

// displayColor and displayOpacity: what a prim that has no material is shown with.
struct HdUcrDisplayStyle
{
    GfVec3f color{0.18f};
    float opacity = 1.0f;
    bool hasColor = false, hasOpacity = false;        // it is said, by the prim or for an instance of it
    bool colorVaries = false, opacityVaries = false;  // over the prim: read from its primvars where it is hit
};

// The view surfaces are refined for (docs/ARCHITECTURE.md §4.4).
struct HdUcrView
{
    GfMatrix4d worldToClip = GfMatrix4d(1.0);
    GfVec2f ndcPerPixel = GfVec2f(0.0f);
    float edgePixels = 0.0f;  // the edges' length on screen; 0 leaves refinement to the complexity

    bool operator==(HdUcrView const& o) const
    {
        return edgePixels == o.edgePixels &&
               (edgePixels <= 0.0f || (worldToClip == o.worldToClip && ndcPerPixel == o.ndcPerPixel));
    }
    bool operator!=(HdUcrView const& o) const { return !(*this == o); }
};

class HdUcrSceneObserver final : public HdSceneIndexObserver
{
public:
    HdUcrSceneObserver();
    ~HdUcrSceneObserver() override;

    // Starts observing sceneIndex, or stops when it is null.
    void SetSceneIndex(HdSceneIndexBaseRefPtr const& sceneIndex);

    // The current scene, rebuilt if anything changed since the last call. The render index
    // supplies primId values, so the primId AOV matches Hydra's picking.
    // named asks for Cryptomatte's ids and names too.
    // Things that move while the shutter is open have their places and shapes over that time.
    // live: for a viewport. Meshes that deform keep how they were cut then, so that the next shape takes
    // less time.
    std::shared_ptr<const ucr::SceneDesc> GetScene(HdRenderIndex* renderIndex, bool named = false,
                                                   HdUcrShutter const& shutter = {}, HdUcrView const& view = {},
                                                   std::string const& workingColorSpace = {}, bool live = false);

    // Where a camera prim goes while the shutter is open, as what takes its place at the frame to
    // the one at even times, at most UCR_MAX_CAMERA_KEYS. Empty when it stands still.
    std::vector<GfMatrix4d> GetCameraMotion(SdfPath const& camera, HdUcrShutter const& shutter);

    // The back plates a view through a camera prim shows (hydra/backPlate.h).
    std::vector<HdUcrBackPlate> GetBackPlates(SdfPath const& camera);

    // Whether the active RenderSettings prim turns motion blur off.
    bool IsMotionBlurDisabled();
    // And depth of field.
    bool IsDepthOfFieldDisabled();
    // Current frame from the scene index's scene globals (0 when absent).
    float GetCurrentFrame();
    // Rendering color space from the active RenderSettings prim (empty when absent).
    std::string GetRenderingColorSpace();

    // The namespaced settings of the RenderSettings prim the scene globals name as active,
    // read straight from the scene index. Empty when there is none.
    VtDictionary GetActiveRenderSettings();

    // Keeps the scene GetScene() made last, and reads all the others above to keep them too. Until Follow()
    // they say the same, and only notices come from the scene index: a frame can be rendered on a thread of
    // its own then, while the application changes the scene. OpenUSD's scene indices may be read by many
    // threads at once, but not while they change.
    void Hold(SdfPath const& camera, HdUcrShutter const& shutter);
    void Follow();

    void PrimsAdded(const HdSceneIndexBase& sender, const AddedPrimEntries& entries) override;
    void PrimsRemoved(const HdSceneIndexBase& sender, const RemovedPrimEntries& entries) override;
    void PrimsDirtied(const HdSceneIndexBase& sender, const DirtiedPrimEntries& entries) override;
    void PrimsRenamed(const HdSceneIndexBase& sender, const RenamedPrimEntries& entries) override;

private:
    // A world transform and the instance index it came from (-1 when not instanced). For
    // Cryptomatte, the instance's path in the stage and the asset it is of, where native
    // instancing made it (point instancers' instances are named as their prototype).
    struct Placement
    {
        GfMatrix4d first;
        int second = -1;
        SdfPath origin;
        std::string asset;
        // By the render pass (hydra/renderPassSceneIndexPlugin.h), of the prim or of any instance it is in.
        bool cameraHidden = false;
        bool matte = false;
        // The colour and opacity of the instance, of the innermost instancer that has them.
        HdUcrDisplayStyle display;
        // Of light linking: of the outermost instance or point instancer it is in. Read at the frame's time.
        VtArray<TfToken> categories;
    };

    struct InstancerData
    {
        std::vector<Placement> placements;  // where the instancer itself is
        std::vector<SdfPath> prototypes;
        std::vector<std::vector<int>> instanceIndices;  // per prototype
        std::vector<GfMatrix4d> instanceTransforms;     // per instance
        std::vector<bool> mask;                         // per instance; empty shows all
        std::vector<SdfPath> locations;  // the scene index prims native instances were
        std::vector<bool> cameraHidden, matte;  // per instance; empty for none
        VtVec3fArray colors;                    // displayColor and displayOpacity per instance, or one for all
        std::vector<float> opacities;
        VtArray<TfToken> categories;  // of light linking: of a point instancer, for all its instances
        std::vector<VtArray<TfToken>> instanceCategories;  // and per instance, of native ones; empty for none
        bool visible = true;
    };

    // Reads the whole scene.
    void _Rebuild(HdRenderIndex* renderIndex);
    // Applies the pending edits to a copy of the scene, without reading the rest of it. False
    // when they need more than that (a texture to load, say); nothing is changed then.
    bool _Patch(HdRenderIndex* renderIndex);
    // The part of it for the meshes that deform. False when a mesh cannot take the place of the one before.
    bool _PatchMeshes(bool* emittersChanged);
    // Builds the meshes of prims, by toHash those that are not in _meshCache, in parallel; _Mesh() finds them.
    // Their recipes are in _recipes.
    void _BuildMeshes(std::vector<std::pair<SdfPath, HdSceneIndexPrim>> const& prims, std::vector<size_t> const& toHash);
    // Of the shared meshes, those nobody has any more.
    void _ForgetMeshes();
    void _ClearPending();
    // Adds a light prim to _building; false when the prim is not a light.
    bool _ReadLight(SdfPath const& path, HdSceneIndexPrim const& prim);
    // Once all lights and textures are in _building: the domes' importance maps, the default
    // lighting, the light tree.
    void _FinishLights();
    // The name of a prim in the stage: its origin, under the instance it is in.
    SdfPath _OriginPath(SdfPath const& path, HdContainerDataSourceHandle const& prim, SdfPath const& instance) const;
    // The asset a prim is part of: the nearest model above it with a name. Empty without one.
    const std::string& _AssetName(SdfPath const& path);
    uint32_t _CryptoId(uint32_t layer, std::string const& name);
    uint32_t _LightGroup(HdContainerDataSourceHandle const& light);
    uint32_t _LinkMask(HdContainerDataSourceHandle const& light, TfToken const& name);
    // At a time from the frame on: only transforms are read at other times than 0.
    const std::vector<Placement>& _Placements(SdfPath const& path, int depth, float time = 0.0f);
    const InstancerData& _Instancer(SdfPath const& path, int depth, float time);
    void _ClearPlacements();
    // The times at which what places a prim has samples round the shutter.
    const std::vector<float>& _PlacementTimes(SdfPath const& path, int depth);
    // Gives the count instances from first on, a prim's, their places over the shutter.
    void _SetMotion(SdfPath const& path, uint32_t first, uint32_t count);
    // What is done to a mesh besides reading it.
    struct Recipe;
    // Of a prim that is neither refined nor in parts: what its colours are converted to.
    Recipe _PlainRecipe() const;
    Recipe _Recipe(SdfPath const& path, HdSceneIndexPrim const& prim);
    // Whether another view or places want any mesh refined otherwise than it is.
    bool _RefinesOtherwise();
    struct Displacement;
    std::shared_ptr<const Displacement> _ReadDisplacement(SdfPath const& materialPath,
                                                          HdContainerDataSourceHandle const& prim);
    // The displacement of a material on a prim, null without.
    std::shared_ptr<const Displacement> _DisplacementOf(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim);
    // What a prim has for the strings and file names a material reads from primvars: it is compiled once for
    // each of these. Empty for a material that reads none.
    std::string _StringsKey(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim) const;
    // Reads the volumes of _volumePaths into _building, in place of those in it. After the lights, whose
    // categories their masks are of. Files already read for the same volume are not read again.
    void _ReadVolumes(HdRenderIndex* renderIndex);
    void _ReadVolume(HdRenderIndex* renderIndex, SdfPath const& path, HdSceneIndexPrim const& prim);
    // Reads the files of textures, new ones in parallel.
    void _LoadTextures(std::vector<ucr::TextureDesc>* textures);
    // The tiles there are of a UDIM set, from 0, udim being where <UDIM> is in its path.
    std::vector<int> _UdimTiles(std::string const& path, size_t udim);
    std::unordered_map<std::string, std::pair<std::filesystem::file_time_type, std::vector<int>>> _udimTiles;
    // What a prim is traced as: a mesh for each of its parts that has any triangles.
    struct MeshPart
    {
        uint32_t part = 0;  // of its HdUcrFaceParts
        std::shared_ptr<const ucr::MeshDesc> mesh;
    };
    using MeshParts = std::vector<MeshPart>;
    const MeshParts& _Mesh(SdfPath const& path, HdSceneIndexPrim const& prim);
    // The parts its GeomSubsets make of a mesh prim's faces; null when it is all one.
    std::shared_ptr<const HdUcrFaceParts> _ReadFaceParts(HdSceneIndexPrim const& prim,
                                                         std::vector<HdSceneIndexPrim> const& subsets) const;
    // The material of each part of a prim.
    std::vector<SdfPath> _PartMaterials(SdfPath const& path, HdSceneIndexPrim const& prim) const;
    // displayed: whether it is the one of the prim's display colour and opacity.
    uint32_t _Material(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim,
                       bool* displayed = nullptr);
    // The default surface in a display colour and opacity, with a light where it is one.
    uint32_t _DisplayMaterial(HdUcrDisplayStyle const& style, HdUcrSurfaceLight const& light = {});
    // The material of a prim that is a light: its own, or the display one, with the light.
    uint32_t _LightMaterial(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim,
                            HdUcrDisplayStyle const& style, HdUcrSurfaceLight const& light);
    // Compiles a material prim's network, its programs appended to _building's: one material, or a composite
    // and the surfaces it is of (UCR_MATERIAL_COMPOSITE). False, and materials as they were, where it cannot.
    // For a prim, whose primvars may hold strings and file names the material reads.
    bool _CompileMaterial(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim,
                          std::vector<UcrMaterialGpu>* materials, HdUcrSurfaceLight const& light = {});
    // The priority among dielectrics that overlap that the surface of a material's network says, where it
    // says one.
    bool _MaterialPriority(SdfPath const& materialPath, int32_t* priority);
    std::pair<bool, int32_t> _ReadMaterialPriority(SdfPath const& materialPath) const;
    bool _CompileNetwork(ucr::NetworkDesc const& network, std::string const& name, std::vector<UcrMaterialGpu>* materials,
                         HdContainerDataSourceHandle const& prim = nullptr, std::set<std::string>* strings = nullptr);
    // Adds what those made to the scene's materials, under a key.
    uint32_t _AddMaterial(std::string const& key, std::vector<UcrMaterialGpu> const& materials);

    // Of the scene index as it is now.
    std::vector<GfMatrix4d> _ReadCameraMotion(SdfPath const& camera, HdUcrShutter const& shutter) const;
    std::vector<HdUcrBackPlate> _ReadBackPlates(SdfPath const& camera) const;
    bool _ReadMotionBlurDisabled() const;
    bool _ReadDepthOfFieldDisabled() const;
    float _ReadCurrentFrame() const;
    std::string _ReadRenderingColorSpace() const;
    VtDictionary _ReadActiveRenderSettings() const;

    // What Hold() keeps besides the scene.
    struct Held
    {
        std::vector<GfMatrix4d> cameraMotion;
        std::vector<HdUcrBackPlate> backPlates;
        bool motionBlurDisabled = false;
        bool depthOfFieldDisabled = false;
        float currentFrame = 0.0f;
        std::string renderingColorSpace;
        VtDictionary activeRenderSettings;
    };
    std::optional<Held> _held;

    std::mutex _mutex;
    HdSceneIndexBaseRefPtr _sceneIndex;
    bool _dirty = true;  // read everything again
    // Which of a prim's material bindings count, first come first served: the active RenderSettings
    // prim's materialBindingPurposes. Empty stands for all purposes.
    TfTokenVector _materialPurposes;
    TfTokenVector _ReadMaterialPurposes() const;
    uint64_t _version = 0;
    uint64_t _shadingVersion = 0;

    // Edits since the last scene that _Patch can apply.
    std::unordered_set<SdfPath, SdfPath::Hash> _movedMeshes;
    std::unordered_set<SdfPath, SdfPath::Hash> _deformedMeshes;  // given other points or normals, nothing else
    std::unordered_set<SdfPath, SdfPath::Hash> _movedInstancers;
    std::unordered_set<SdfPath, SdfPath::Hash> _editedMaterials;
    bool _lightsEdited = false;
    bool _volumesEdited = false;
    // Meshes that may be shown or hidden otherwise than before. Those whose visibility changes over
    // time come here in every frame of playback; the scene is read again only when one did change.
    std::unordered_set<SdfPath, SdfPath::Hash> _toggledMeshes;

    // What the current scene was read from. A dirtied prim that is not here is not in it.
    struct MeshPrim
    {
        // Its parts one after the other, each with instanceCount instances in the same places.
        uint32_t firstInstance = 0;
        uint32_t instanceCount = 0;
        uint32_t partCount = 0;
        bool instanced = false;  // by an instancer
        bool shown = false;  // by its visibility and purpose
    };
    std::unordered_map<SdfPath, MeshPrim, SdfPath::Hash> _meshPrims;
    std::unordered_set<SdfPath, SdfPath::Hash> _instancerPrims;
    // The instancers a mesh or an instancer is instanced by.
    std::unordered_map<SdfPath, std::vector<SdfPath>, SdfPath::Hash> _instancedBy;
    bool _InstancerMoved(SdfPath const& path, int depth) const;
    // What each instancer's instances are shown with, hashed: other values are other materials.
    std::unordered_map<SdfPath, std::pair<uint64_t, uint64_t>, SdfPath::Hash> _instanceDisplays;
    std::unordered_set<SdfPath, SdfPath::Hash> _materialPrims;
    // Those some mesh light has a material of its own from, which an edit patches no program of.
    std::unordered_set<SdfPath, SdfPath::Hash> _lightMaterialPrims;
    bool _hasMeshLights = false;  // some mesh that is shown is a light
    // How each instance of a normalized mesh light stretches it (the products of its axes): its radiance is
    // over its area, so one that is moved to another size has another material.
    std::unordered_map<SdfPath, std::vector<std::array<double, 6>>, SdfPath::Hash> _normalizedLights;
    std::vector<SdfPath> _lightPrims;  // in the order they were read
    std::vector<SdfPath> _volumePaths;  // in the order they were read
    SdfPathVector _cameras;             // every camera prim: one may have a plate for all to see
    // Volumes, their fields and materials: a change of any reads the volumes again.
    std::unordered_set<SdfPath, SdfPath::Hash> _volumePrims;
    size_t _rebuiltCodeSize = 0;  // of the material programs after the last rebuild
    // The light linking categories lights name: a bit each, from 1 on.
    std::unordered_map<TfToken, uint32_t, TfToken::HashFunctor> _linkBits;
    bool _linkOverflow = false;
    bool _named = false;  // the scene has Cryptomatte's names
    std::string _workingColorSpace = "lin_rec709_scene";
    HdUcrShutter _shutter;
    std::shared_ptr<const ucr::SceneDesc> _scene;

    // A hash of everything a mesh is made from, and the meshes in use by it: prims with the same
    // geometry share one, however the stage came to have them.
    struct GeometryKey
    {
        uint64_t a = 0, b = 0;
        bool operator==(GeometryKey const& o) const { return a == o.a && b == o.b; }
        struct Hash
        {
            size_t operator()(GeometryKey const& k) const { return size_t(k.a); }
        };
    };
    struct SharedMesh
    {
        uint32_t part = 0;
        std::weak_ptr<const ucr::MeshDesc> mesh;
    };
    std::unordered_map<GeometryKey, std::vector<SharedMesh>, GeometryKey::Hash> _sharedMeshes;
    // Those of a key; empty when one is gone, or there are none.
    MeshParts _Shared(GeometryKey const& key) const;
    void _Share(GeometryKey const& key, MeshParts const& meshes);

    // Meshes cut by size that were built in a viewport: what they were made from but for their points,
    // and once those have changed what the next shape is made with.
    struct Deformer;
    struct Deforming
    {
        GeometryKey frame;
        std::shared_ptr<Deformer> deformer;
    };
    std::unordered_map<SdfPath, Deforming, SdfPath::Hash> _deforming;
    bool _live = false;

    // Kept across rebuilds until the prim's geometry changes.
    std::unordered_map<SdfPath, MeshParts, SdfPath::Hash> _meshCache;

    // Which faces of a mesh have which material, null for those all of one; kept until its faces, its
    // GeomSubsets or a binding of either change. And every GeomSubset of the scene.
    std::unordered_map<SdfPath, std::shared_ptr<const HdUcrFaceParts>, SdfPath::Hash> _faceParts;
    std::unordered_set<SdfPath, SdfPath::Hash> _subsetPrims;

    // The volumes in use, by everything they are made from; null for those with nothing to show.
    std::unordered_map<GeometryKey, std::shared_ptr<const ucr::VolumeDesc>, GeometryKey::Hash> _volumes;

    HdUcrView _view;
    bool _viewChanged = false;  // or something moved, since meshes were refined
    std::unordered_map<SdfPath, GeometryKey, SdfPath::Hash> _recipeKeys;  // of the meshes in the cache
    std::unordered_map<SdfPath, GfRange3f, SdfPath::Hash> _bounds;  // of meshes refined by size
    // Of the materials meshes are bound to, by the material and _StringsKey; null for those without.
    std::unordered_map<std::string, std::shared_ptr<const Displacement>> _displacements;
    // The primvars each material reads a string or a file name from.
    std::unordered_map<SdfPath, std::set<std::string>, SdfPath::Hash> _materialStrings;
    uint64_t _displacedTriangles = 0;  // a displaced mesh may have, where no size on screen decides

    // Valid during one rebuild.
    std::shared_ptr<ucr::SceneDesc> _building;
    std::unordered_map<SdfPath, Recipe, SdfPath::Hash> _recipes;
    std::unordered_map<SdfPath, GeometryKey, SdfPath::Hash> _geometryKeys;
    struct PlacementsAt
    {
        std::unordered_map<SdfPath, std::vector<Placement>, SdfPath::Hash> placements;
        std::unordered_map<SdfPath, InstancerData, SdfPath::Hash> instancers;
    };
    std::map<float, PlacementsAt> _placements;  // by time
    std::unordered_map<SdfPath, std::vector<float>, SdfPath::Hash> _placementTimes;
    std::unordered_map<SdfPath, std::string, SdfPath::Hash> _assetNames;
    std::unordered_map<std::string, uint32_t> _materialIndices;
    // What each material's surface says of its priority among dielectrics that overlap, and whether it
    // says one (_MaterialPriority).
    std::unordered_map<SdfPath, std::pair<bool, int32_t>, SdfPath::Hash> _materialPriorities;
    std::unordered_map<const ucr::MeshDesc*, uint32_t> _meshIndices;
    // Texture images by colour space and path, kept across rebuilds; null for files that
    // could not be read.
    std::unordered_map<std::string, std::shared_ptr<const ucr::TextureImage>> _textureCache;
    // Dome importance maps (kernel/light/dome.h), by the image they were made from.
    struct DomeMap
    {
        std::shared_ptr<const ucr::TextureImage> image;
        ucr::DomeMap map;
        float meanLuminance = 0.0f;  // over the sphere
    };
    std::unordered_map<std::string, DomeMap> _domeMaps;
    // The mean luminance of the textures of rect lights, by the image it is of.
    struct TextureMean
    {
        std::shared_ptr<const ucr::TextureImage> image;
        float luminance = 1.0f;
    };
    std::unordered_map<std::string, TextureMean> _textureMeans;
    float _TextureMean(std::string const& key, std::shared_ptr<const ucr::TextureImage> const& image);
    const DomeMap& _DomeMap(std::string const& key, std::shared_ptr<const ucr::TextureImage> const& image);
    static void _BuildLightTree(ucr::SceneDesc* scene);
};

PXR_NAMESPACE_CLOSE_SCOPE
