// Turns tet meshes into meshes of their surface, NURBS patches into meshes and NURBS curves into
// basis curves for this renderer, so the scene observer only has to handle meshes, curves and
// points (modelled on Storm's plugins). By OpenUSD's own scene indices, so with their limits: a
// tet mesh is drawn where its surfaceFaceVertexIndices are authored, a patch is the subdivision
// surface of its control points and a curve the line through them, whatever their knots and
// weights.
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcr_ConvertedGeometrySceneIndexPlugin : public HdSceneIndexPlugin
{
public:
    HdUcr_ConvertedGeometrySceneIndexPlugin();

protected:
    HdSceneIndexBaseRefPtr _AppendSceneIndex(const HdSceneIndexBaseRefPtr& inputScene,
                                             const HdContainerDataSourceHandle& inputArgs) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
