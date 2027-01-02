// Reads texture files for the materials, through USD's Hio, so every format and asset resolver
// USD knows works (docs/ARCHITECTURE.md §8.3).
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>

#include <memory>
#include <string>

PXR_NAMESPACE_OPEN_SCOPE

// Maps a USD / MaterialX color space name (e.g. "lin_rec709", "srgb_texture", "acescg",
// "lin_ap1_scene") to a canonical GfColorSpaceNames token; empty for raw/data/unknown.
TfToken HdUcrResolveColorSpace(const std::string& name);

// Converts an RGB triple from srcColorSpace into dstColorSpace (empty = lin_rec709_scene).
// Returns rgb unchanged when either space is raw/unknown or they match.
GfVec3f HdUcrConvertColor(GfVec3f rgb, const std::string& srcColorSpace, const std::string& dstColorSpace);

// The same for `count` colours of `width` floats each (3 or 4, the fourth left as it is), in place.
// What dstColorSpace cannot hold is cut at 0. False, and nothing changed, where there is nothing to
// convert.
bool HdUcrConvertColors(float* values, size_t count, uint32_t width, const std::string& srcColorSpace,
                        const std::string& dstColorSpace);

// colorSpace: "auto" (by the file: 8-bit colour is sRGB), "srgb_texture", "raw" or a linear
// space such as "lin_rec709" / "acescg"; empty is raw. workingColorSpace is the renderer's
// scene-linear working space (empty defaults to lin_rec709_scene). Null when the file cannot
// be read; *error says why.
std::shared_ptr<const ucr::TextureImage> HdUcrLoadTexture(
    const std::string& path,
    const std::string& colorSpace,
    std::string* error,
    const std::string& workingColorSpace = {});

// A dome light's image in one of UsdLux's formats (texture:format) as the lat-long the kernels read
// (kernel/light/dome.h), of about as many texels along the equator. layout is "mirroredBall",
// "angular" or "cubeMapVerticalCross"; "automatic" is a vertical cross where the image is 3 wide and 4
// high. Any other layout, and an automatic one of another shape, is a lat-long already: the image itself.
// In the three, +Z is in the middle of the image as in a lat-long, +X to its right and +Y up: a mirrored
// ball as a camera on +Z sees it, an angular map with the angle from +Z as the radius, and a cube
// unfolded round its +Z face, with +Y above it, -Y below it and -Z below that.
std::shared_ptr<const ucr::TextureImage> HdUcrDomeAsLatLong(std::shared_ptr<const ucr::TextureImage> const& image,
                                                            const std::string& layout);

// A texel as linear RGBA, as the GPU reads it: grey images are (g, g, g, 1) or (g, g, g, a).
GfVec4f HdUcrTexel(ucr::TextureImage const& image, const uint8_t* pixels, size_t index);

PXR_NAMESPACE_CLOSE_SCOPE
