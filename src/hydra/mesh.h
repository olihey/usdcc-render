// The Rprims of geometry. They only keep Hydra's bookkeeping: the geometry is read from the scene
// index (sceneObserver.h).
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/basisCurves.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/mesh.h>
#include <pxr/imaging/hd/points.h>
#include <pxr/imaging/hd/field.h>
#include <pxr/imaging/hd/volume.h>

PXR_NAMESPACE_OPEN_SCOPE

template <class Base>
class HdUcrRprim final : public Base
{
public:
    explicit HdUcrRprim(SdfPath const& id) : Base(id) {}

    HdDirtyBits GetInitialDirtyBitsMask() const override { return HdChangeTracker::Clean; }
    void Sync(HdSceneDelegate*, HdRenderParam*, HdDirtyBits* dirtyBits, TfToken const&) override
    {
        *dirtyBits = HdChangeTracker::Clean;
    }

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const&, HdDirtyBits*) override {}
};

using HdUcrMesh = HdUcrRprim<HdMesh>;
using HdUcrBasisCurves = HdUcrRprim<HdBasisCurves>;
using HdUcrPoints = HdUcrRprim<HdPoints>;
using HdUcrVolume = HdUcrRprim<HdVolume>;

// A volume's field.
class HdUcrField final : public HdField
{
public:
    explicit HdUcrField(SdfPath const& id) : HdField(id) {}
    HdDirtyBits GetInitialDirtyBitsMask() const override { return HdChangeTracker::Clean; }
    void Sync(HdSceneDelegate*, HdRenderParam*, HdDirtyBits* dirtyBits) override { *dirtyBits = HdChangeTracker::Clean; }
};

PXR_NAMESPACE_CLOSE_SCOPE
