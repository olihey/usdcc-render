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

    // The same for an image that is denoised again and again while it converges, in memory the
    // denoiser reads as it is. Four floats a pixel; output's alpha is the caller's to write.
    struct Images
    {
        int width = 0, height = 0;
        float* color = nullptr;
        float* albedo = nullptr;
        float* normal = nullptr;
        float* output = nullptr;
    };
    // Valid until another size is asked for, output until takeImage().
    virtual bool images(int width, int height, Images* images, std::string* why) = 0;
    enum class Care
    {
        Quick,
        NoisyGuides,  // cleans the guides first, which are lost
        Finished,     // and takes the best quality
    };
    // Makes what the first denoiseImages() of a size and care needs, which can take longer than it.
    virtual void prepareImages(Care care) = 0;
    virtual bool denoiseImages(Care care, std::string* why) = 0;
    // The output of the last denoiseImages(), which the one after the next writes over.
    virtual const float* takeImage() = 0;
};

}  // namespace ucr
