// Moves points and instances along their authored velocities, so the scene observer only has to
// sample them at the times of the shutter.
#pragma once

#include <pxr/pxr.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcr_VelocityMotionSceneIndexPlugin : public HdSceneIndexPlugin
{
public:
    HdUcr_VelocityMotionSceneIndexPlugin();

protected:
    HdSceneIndexBaseRefPtr _AppendSceneIndex(const HdSceneIndexBaseRefPtr& inputScene,
                                             const HdContainerDataSourceHandle& inputArgs) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
