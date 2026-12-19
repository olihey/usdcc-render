// Final-frame denoising with Intel Open Image Denoise (docs/ARCHITECTURE.md §11.3). Its library
// is looked for when first needed, not linked: without it images stay as rendered.
#pragma once

#include <memory>
#include <string>

namespace ucr {

class Denoiser
{
public:
    // Null, with why, when there is no library or it has no device. directory is searched after
    // the file UCR_OIDN_LIBRARY names.
    static std::unique_ptr<Denoiser> create(const std::string& directory, std::string* why);
    virtual ~Denoiser() = default;

    virtual std::string description() const = 0;
    // The guides of the images to come: four floats a pixel (the fourth unused), noisy as they
    // were rendered. albedo in [0, 1], normal of length 1 or less.
    virtual bool setGuides(int width, int height, const float* albedo, const float* normal, std::string* why) = 0;
    // Denoises scene-linear RGBA in place; alpha stays.
    virtual bool denoise(float* rgba, std::string* why) = 0;
};

}  // namespace ucr
