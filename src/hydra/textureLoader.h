// Reads texture files for the materials, through USD's Hio, so every format and asset resolver
// USD knows works (docs/ARCHITECTURE.md §8.3).
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/vec4f.h>

#include <memory>
#include <string>

PXR_NAMESPACE_OPEN_SCOPE

// colorSpace: "auto" (by the file: 8-bit colour is sRGB), "srgb_texture", "raw" or a linear
// space such as "lin_rec709"; empty is raw. Null when the file cannot be read; *error says why.
std::shared_ptr<const ucr::TextureImage> HdUcrLoadTexture(const std::string& path,
                                                         const std::string& colorSpace,
                                                         std::string* error);

// A texel as linear RGBA, as the GPU reads it: grey images are (g, g, g, 1) or (g, g, g, a).
GfVec4f HdUcrTexel(ucr::TextureImage const& image, const uint8_t* pixels, size_t index);

PXR_NAMESPACE_CLOSE_SCOPE
