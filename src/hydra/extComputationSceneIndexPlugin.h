// Computed primvars, the points and normals of a skinned mesh above all, become ordinary ones
// that run their computation when asked for a value, so the scene observer only has to read
// primvars (modelled on hdPrman's plugin).
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcr_ExtComputationSceneIndexPlugin : public HdSceneIndexPlugin
{
public:
    HdUcr_ExtComputationSceneIndexPlugin();

protected:
    HdSceneIndexBaseRefPtr _AppendSceneIndex(const HdSceneIndexBaseRefPtr& inputScene,
                                             const HdContainerDataSourceHandle& inputArgs) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
