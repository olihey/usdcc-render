// Volumes (docs/ARCHITECTURE.md §4.7): OpenVDB grids and the material over them, run once for every
// voxel on the CPU, as the bricks the kernels track rays through (kernel/volume/volume.h).
#pragma once

#include "core/scene.h"
#include "material/compiler.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/usd/sdf/path.h>

#include <memory>
#include <string>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

struct HdUcrVolumeField
{
    uint32_t name = 0;     // a primvar name id, what the material reads it by
    std::string path;      // of the file
    std::string gridName;  // in it
    int gridIndex = 0;     // among those of that name
    GfMatrix4d toVolume = GfMatrix4d(1.0);  // from the field's space to the volume's
};

// MaterialCompiler::compileVolume's program over the fields. Null, *why saying so, when there is
// nothing to see or it cannot be read; *why may hold a warning otherwise too.
std::shared_ptr<const ucr::VolumeDesc> HdUcrBuildVolume(std::vector<HdUcrVolumeField> const& fields,
                                                       ucr::CompiledMaterial const& program, std::string* why);

PXR_NAMESPACE_CLOSE_SCOPE
