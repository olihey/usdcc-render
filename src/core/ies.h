// IES photometric profiles (ANSI/IES LM-63) for UsdLuxShapingAPI's shaping:ies:file.
#pragma once

#include <string>
#include <vector>

namespace ucr
{

// A profile as the file gives it: candela (multipliers applied) at each pair of vertical and
// horizontal angle, in degrees. Type C photometry: vertical 0 points down the light's axis
// (UsdLux's -Z), horizontal 0 along the light's +X and 90 along +Y.
struct IesProfile
{
    std::vector<double> vertical;    // ascending
    std::vector<double> horizontal;  // ascending
    std::vector<double> candela;     // horizontal-major: candela[h * vertical.size() + v]
    int photometricType = 1;         // 1 C, 2 B, 3 A

    // Candela towards (theta, phi) in degrees, theta from the axis in [0, 180] and phi in
    // [0, 360). Symmetric profiles (one horizontal angle, 0-90, 0-180, 90-270) are mirrored;
    // vertical angles outside the profile are dark.
    double sample(double theta, double phi) const;
};

// Parses the text of a .ies file. False, with a reason in *error, when it is not one.
bool parseIes(const std::string& text, IesProfile* profile, std::string* error);

// The profile resampled for the kernel (kernel/light/light.h): height rows of theta from 0 to
// 180 degrees inclusive, width columns of phi over [0, 360) (one for profiles that do not vary
// with phi), each value candela. With normalize on they are divided by their mean over the sphere, or
// over a hemisphere for a profile whose vertical angles span no more than one: UsdLux leaves the
// divisor open, and this is that of its reference implementation (hdEmbree), Karma and RenderMan.
// *mean is the mean over the sphere of what was stored.
struct IesGrid
{
    std::vector<float> values;  // row-major
    int width = 0;
    int height = 0;
    double mean = 0.0;
};
IesGrid bakeIes(const IesProfile& profile, bool normalize);

}  // namespace ucr
