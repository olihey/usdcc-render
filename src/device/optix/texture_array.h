// A texture's mip chain in the GPU's own layout, and the samplers that read it (texture_objects.h).
#pragma once

#include "core/scene.h"
#include "device/optix/cuda_api.h"
#include "device/optix/texture_objects.h"

#include <memory>
#include <string>
#include <vector>

namespace ucr::optix {

// Freed with it. The CUDA context it was made in must be current then.
class TextureArray
{
public:
    TextureArray() = default;
    ~TextureArray();
    TextureArray(const TextureArray&) = delete;
    TextureArray& operator=(const TextureArray&) = delete;

    // The image with texels in place of its own (TextureImage::pixels) and the levels of
    // buildTextureMipChain.
    bool create(const TextureImage& image, const std::vector<uint8_t>& texels, std::string* why);
    // What the kernels' table has of it: all but the UDIM set.
    void describe(UcrTextureOptix* entry) const;

private:
    CUmipmappedArray _levels = nullptr;
    CUtexObject _samplers[UCR_SAMPLER_COUNT] = {};
    int _width = 0, _height = 0, _levelCount = 0;
    unsigned _channels = 0;
};

}  // namespace ucr::optix
