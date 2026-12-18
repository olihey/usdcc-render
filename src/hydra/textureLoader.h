// Reads texture files for the materials, through USD's Hio, so every format and asset resolver
// USD knows works (docs/ARCHITECTURE.md §8.3).
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>

#include <memory>
#include <string>

PXR_NAMESPACE_OPEN_SCOPE

// colorSpace: "auto" (by the file: 8-bit colour is sRGB), "srgb_texture", "raw" or a linear
// space such as "lin_rec709"; empty is raw. Null when the file cannot be read; *error says why.
std::shared_ptr<const ucr::TextureImage> HdUcrLoadTexture(const std::string& path,
                                                         const std::string& colorSpace,
                                                         std::string* error);

PXR_NAMESPACE_CLOSE_SCOPE
