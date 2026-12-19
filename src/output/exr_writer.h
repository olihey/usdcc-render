// Writes final frames: one OpenEXR file with a part for the image, each AOV and each Cryptomatte
// layer (docs/ARCHITECTURE.md §9). No Hydra here.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace ucr {

struct ExrChannel
{
    std::string name;             // within its part: "R", "cryptoObject00.R"
    const float* data = nullptr;  // the first pixel of the top row
    size_t pixelStride = 1;       // floats from a pixel to the next
    bool half = false;            // 16 bits are enough; never for depth or ids
};

struct ExrPart
{
    std::string name;
    std::vector<ExrChannel> channels;
    std::map<std::string, std::string> metadata;
};

struct ExrImage
{
    int width = 0, height = 0;  // of the pixels given: the data window
    // Where they are in the whole image, from its top left.
    int displayWidth = 0, displayHeight = 0;
    int x = 0, y = 0;
    float pixelAspect = 1.0f;
    std::vector<ExrPart> parts;
    std::map<std::string, std::string> metadata;  // of the first part
};

// Writes through a file beside path, so a file there is whole or the old one.
bool writeExr(const std::string& path, const ExrImage& image, std::string* error);

}  // namespace ucr
