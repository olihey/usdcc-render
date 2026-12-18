#include "hydra/mesh.h"

#include <pxr/imaging/hd/changeTracker.h>

PXR_NAMESPACE_OPEN_SCOPE

HdUcrMesh::HdUcrMesh(SdfPath const& id)
    : HdMesh(id)
{
}

HdDirtyBits HdUcrMesh::GetInitialDirtyBitsMask() const
{
    return HdChangeTracker::Clean;
}

void HdUcrMesh::Sync(HdSceneDelegate*, HdRenderParam*, HdDirtyBits* dirtyBits, TfToken const&)
{
    *dirtyBits = HdChangeTracker::Clean;
}

HdDirtyBits HdUcrMesh::_PropagateDirtyBits(HdDirtyBits bits) const
{
    return bits;
}

void HdUcrMesh::_InitRepr(TfToken const&, HdDirtyBits*)
{
}

PXR_NAMESPACE_CLOSE_SCOPE
