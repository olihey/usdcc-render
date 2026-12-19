// Builds the renderer's scene from the terminal scene index (docs/ARCHITECTURE.md §4.2): meshes,
// instancers (point and native instancing, nested), UsdPreviewSurface and MaterialX surface
// constants, dome and distant lights.
//
// Notices only record what changed; the scene is rebuilt when the render pass asks for it.
// Triangulated meshes are kept per prim path until their topology or primvars change, and
// the device keeps what it built for each mesh object, so edits that do not touch geometry
// cost a scene traversal and an instance rebuild.
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/sceneIndexObserver.h>
#include <pxr/usd/sdf/path.h>

#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

class HdRenderIndex;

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
    std::shared_ptr<const ucr::SceneDesc> GetScene(HdRenderIndex* renderIndex, bool named = false);

    // The namespaced settings of the RenderSettings prim the scene globals name as active,
    // read straight from the scene index. Empty when there is none.
    VtDictionary GetActiveRenderSettings();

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
    };

    struct InstancerData
    {
        std::vector<Placement> placements;  // where the instancer itself is
        std::vector<SdfPath> prototypes;
        std::vector<std::vector<int>> instanceIndices;  // per prototype
        std::vector<GfMatrix4d> instanceTransforms;     // per instance
        std::vector<bool> mask;                         // per instance; empty shows all
        std::vector<SdfPath> locations;  // the scene index prims native instances were
        bool visible = true;
    };

    // Reads the whole scene.
    void _Rebuild(HdRenderIndex* renderIndex);
    // Applies the pending edits to a copy of the scene, without reading the rest of it. False
    // when they need more than that (a texture to load, say); nothing is changed then.
    bool _Patch();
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
    const std::vector<Placement>& _Placements(SdfPath const& path, int depth);
    const InstancerData& _Instancer(SdfPath const& path, int depth);
    std::shared_ptr<const ucr::MeshDesc> _Mesh(SdfPath const& path,
                                               HdContainerDataSourceHandle const& prim);
    uint32_t _Material(SdfPath const& materialPath, HdContainerDataSourceHandle const& prim);
    // Compiles a material prim's network, its program appended to _building's.
    bool _CompileMaterial(SdfPath const& materialPath, UcrMaterialGpu* material);

    std::mutex _mutex;
    HdSceneIndexBaseRefPtr _sceneIndex;
    bool _dirty = true;  // read everything again
    uint64_t _version = 0;
    uint64_t _shadingVersion = 0;

    // Edits since the last scene that _Patch can apply.
    std::unordered_set<SdfPath, SdfPath::Hash> _movedMeshes;
    std::unordered_set<SdfPath, SdfPath::Hash> _movedInstancers;
    std::unordered_set<SdfPath, SdfPath::Hash> _editedMaterials;
    bool _lightsEdited = false;

    // What the current scene was read from. A dirtied prim that is not here is not in it.
    struct MeshPrim
    {
        uint32_t firstInstance = 0;
        uint32_t instanceCount = 0;
        bool instanced = false;  // by an instancer
    };
    std::unordered_map<SdfPath, MeshPrim, SdfPath::Hash> _meshPrims;
    std::unordered_set<SdfPath, SdfPath::Hash> _instancerPrims;
    // The instancers a mesh or an instancer is instanced by.
    std::unordered_map<SdfPath, std::vector<SdfPath>, SdfPath::Hash> _instancedBy;
    bool _InstancerMoved(SdfPath const& path, int depth) const;
    std::unordered_set<SdfPath, SdfPath::Hash> _materialPrims;
    std::vector<SdfPath> _lightPrims;  // in the order they were read
    size_t _rebuiltCodeSize = 0;  // of the material programs after the last rebuild
    // The light linking categories lights name: a bit each, from 1 on.
    std::unordered_map<TfToken, uint32_t, TfToken::HashFunctor> _linkBits;
    bool _linkOverflow = false;
    bool _named = false;  // the scene has Cryptomatte's names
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
    std::unordered_map<GeometryKey, std::weak_ptr<const ucr::MeshDesc>, GeometryKey::Hash> _sharedMeshes;

    // Kept across rebuilds until the prim's geometry changes.
    std::unordered_map<SdfPath, std::shared_ptr<const ucr::MeshDesc>, SdfPath::Hash> _meshCache;

    // Valid during one rebuild.
    std::shared_ptr<ucr::SceneDesc> _building;
    std::unordered_map<SdfPath, GeometryKey, SdfPath::Hash> _geometryKeys;
    std::unordered_map<SdfPath, std::vector<Placement>, SdfPath::Hash> _placements;
    std::unordered_map<SdfPath, InstancerData, SdfPath::Hash> _instancers;
    std::unordered_map<SdfPath, std::string, SdfPath::Hash> _assetNames;
    std::unordered_map<std::string, uint32_t> _materialIndices;
    std::unordered_map<const ucr::MeshDesc*, uint32_t> _meshIndices;
    // Texture images by colour space and path, kept across rebuilds; null for files that
    // could not be read.
    std::unordered_map<std::string, std::shared_ptr<const ucr::TextureImage>> _textureCache;
    // Dome importance maps (kernel/light/dome.h), by the image they were made from.
    struct DomeMap
    {
        std::shared_ptr<const ucr::TextureImage> image;
        uint32_t width = 0, height = 0;
        std::vector<float> data;  // CDF, probabilities, curve
        float meanLuminance = 0.0f;  // over the sphere
    };
    std::unordered_map<std::string, DomeMap> _domeMaps;
    const DomeMap& _DomeMap(std::string const& key, std::shared_ptr<const ucr::TextureImage> const& image);
    static void _BuildLightTree(ucr::SceneDesc* scene);
};

PXR_NAMESPACE_CLOSE_SCOPE
