// A mesh Rprim that M0 accepts and ignores. From M1 meshes are read from the scene index and
// this class only keeps Hydra's bookkeeping.
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/mesh.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcrMesh final : public HdMesh
{
public:
    explicit HdUcrMesh(SdfPath const& id);

    HdDirtyBits GetInitialDirtyBitsMask() const override;
    void Sync(HdSceneDelegate* sceneDelegate,
              HdRenderParam* renderParam,
              HdDirtyBits* dirtyBits,
              TfToken const& reprToken) override;

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override;
    void _InitRepr(TfToken const& reprToken, HdDirtyBits* dirtyBits) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
