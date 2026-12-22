#include "core/ies.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace ucr
{
namespace
{

// The value of a piecewise linear function through (xs, ys) at x; xs ascending.
double interpolate(const std::vector<double>& xs, const double* ys, double x)
{
    if (xs.size() == 1 || x <= xs.front())
        return ys[0];
    if (x >= xs.back())
        return ys[xs.size() - 1];
    const size_t i = size_t(std::upper_bound(xs.begin(), xs.end(), x) - xs.begin()) - 1;
    const double span = xs[i + 1] - xs[i];
    const double t = span > 0.0 ? (x - xs[i]) / span : 0.0;
    return ys[i] + (ys[i + 1] - ys[i]) * t;
}

}  // namespace

double IesProfile::sample(double theta, double phi) const
{
    const size_t nv = vertical.size(), nh = horizontal.size();
    if (nv == 0 || nh == 0)
        return 0.0;
    const double eps = 1e-6;
    if (theta < vertical.front() - eps || theta > vertical.back() + eps)
        return 0.0;

    // Fold phi into the horizontal angles the profile gives.
    double f = std::fmod(phi, 360.0);
    if (f < 0.0)
        f += 360.0;
    const double h0 = horizontal.front(), h1 = horizontal.back();
    if (nh > 1)
    {
        if (std::fabs(h0) < eps && std::fabs(h1 - 90.0) < eps)  // quadrant symmetry
        {
            if (f > 180.0)
                f = 360.0 - f;
            if (f > 90.0)
                f = 180.0 - f;
        }
        else if (std::fabs(h0) < eps && std::fabs(h1 - 180.0) < eps)  // about the 0-180 plane
        {
            if (f > 180.0)
                f = 360.0 - f;
        }
        else if (std::fabs(h0 - 90.0) < eps && std::fabs(h1 - 270.0) < eps)  // about 90-270
        {
            if (f < 90.0)
                f = 180.0 - f;
            else if (f > 270.0)
                f = 540.0 - f;
        }
    }

    // Each horizontal angle's curve at theta, then across them.
    std::vector<double> atTheta(nh);
    for (size_t h = 0; h < nh; ++h)
        atTheta[h] = interpolate(vertical, candela.data() + h * nv, theta);
    return std::max(interpolate(horizontal, atTheta.data(), f), 0.0);
}

bool parseIes(const std::string& text, IesProfile* profile, std::string* error)
{
    const auto fail = [&](const char* why) {
        if (error)
            *error = why;
        return false;
    };
    const size_t tilt = text.find("TILT=");
    if (tilt == std::string::npos)
        return fail("no TILT= line");
    const size_t lineEnd = text.find('\n', tilt);
    if (lineEnd == std::string::npos)
        return fail("no data after TILT=");
    std::string tiltValue = text.substr(tilt + 5, lineEnd - tilt - 5);
    tiltValue.erase(std::remove_if(tiltValue.begin(), tiltValue.end(), [](char c) { return std::isspace((unsigned char)c); }),
                    tiltValue.end());

    std::vector<double> numbers;
    {
        std::string rest = text.substr(lineEnd + 1);
        std::replace(rest.begin(), rest.end(), ',', ' ');
        const char* p = rest.c_str();
        char* end = nullptr;
        for (;;)
        {
            const double v = std::strtod(p, &end);
            if (end == p)
                break;
            numbers.push_back(v);
            p = end;
        }
    }
    size_t at = 0;
    const auto take = [&](double* v) {
        if (at >= numbers.size())
            return false;
        *v = numbers[at++];
        return true;
    };
    double v = 0.0;
    if (tiltValue == "INCLUDE")
    {
        // Lamp to luminaire geometry, then pairs of angle and factor: not applied.
        double pairs = 0.0;
        if (!take(&v) || !take(&pairs) || pairs < 0.0)
            return fail("bad TILT=INCLUDE data");
        at += size_t(pairs) * 2;
    }
    else if (tiltValue != "NONE")
        return fail("TILT from a separate file is not supported");

    double lamps, lumens, multiplier, nv, nh, type, units, width, length, height;
    if (!take(&lamps) || !take(&lumens) || !take(&multiplier) || !take(&nv) || !take(&nh) || !take(&type) ||
        !take(&units) || !take(&width) || !take(&length) || !take(&height))
        return fail("truncated header");
    double ballast, ballastLamp, watts;
    if (!take(&ballast) || !take(&ballastLamp) || !take(&watts))
        return fail("truncated header");
    if (nv < 1.0 || nh < 1.0 || nv > 100000.0 || nh > 100000.0)
        return fail("bad angle counts");
    const size_t countV = size_t(nv), countH = size_t(nh);
    if (numbers.size() - at < countV + countH + countV * countH)
        return fail("truncated candela values");

    profile->photometricType = int(type);
    profile->vertical.assign(numbers.begin() + at, numbers.begin() + at + countV);
    at += countV;
    profile->horizontal.assign(numbers.begin() + at, numbers.begin() + at + countH);
    at += countH;
    // The ballast-lamp factor of LM-63-1995 is 1 ("future use") in later versions.
    const double scale = multiplier * ballast * (ballastLamp > 0.0 ? ballastLamp : 1.0);
    profile->candela.resize(countV * countH);
    for (size_t i = 0; i < countV * countH; ++i)
        profile->candela[i] = std::max(numbers[at + i], 0.0) * scale;
    if (!std::is_sorted(profile->vertical.begin(), profile->vertical.end()) ||
        !std::is_sorted(profile->horizontal.begin(), profile->horizontal.end()))
        return fail("angles are not ascending");
    return true;
}

IesGrid bakeIes(const IesProfile& profile, bool normalize)
{
    IesGrid grid;
    // Rows at least every degree, finer for finer profiles (to a quarter of a degree).
    double stepV = 1.0;
    for (size_t i = 1; i < profile.vertical.size(); ++i)
        if (profile.vertical[i] > profile.vertical[i - 1])
            stepV = std::min(stepV, profile.vertical[i] - profile.vertical[i - 1]);
    grid.height = std::clamp(int(std::ceil(180.0 / stepV)) + 1, 181, 721);
    // Columns as fine as the horizontal angles, mirrored over the full circle.
    if (profile.horizontal.size() <= 1)
        grid.width = 1;
    else
    {
        double stepH = 360.0;
        for (size_t i = 1; i < profile.horizontal.size(); ++i)
            if (profile.horizontal[i] > profile.horizontal[i - 1])
                stepH = std::min(stepH, profile.horizontal[i] - profile.horizontal[i - 1]);
        grid.width = std::clamp(int(std::ceil(360.0 / std::max(stepH, 0.5))), 8, 720);
    }
    grid.values.resize(size_t(grid.width) * grid.height);
    for (int r = 0; r < grid.height; ++r)
    {
        const double theta = 180.0 * r / (grid.height - 1);
        for (int c = 0; c < grid.width; ++c)
            grid.values[size_t(r) * grid.width + c] = float(profile.sample(theta, 360.0 * c / grid.width));
    }

    // The mean over the sphere of the grid as the kernel reads it: linear between rows, and
    // columns evenly spaced round the circle so a row's mean is the mean of its values.
    std::vector<double> rowMean(grid.height, 0.0);
    for (int r = 0; r < grid.height; ++r)
    {
        for (int c = 0; c < grid.width; ++c)
            rowMean[r] += grid.values[size_t(r) * grid.width + c];
        rowMean[r] /= grid.width;
    }
    double integral = 0.0;  // of f(theta) sin(theta) dtheta
    for (int r = 0; r + 1 < grid.height; ++r)
    {
        const double a = M_PI * r / (grid.height - 1), b = M_PI * (r + 1) / (grid.height - 1);
        const double fa = rowMean[r], slope = (rowMean[r + 1] - fa) / (b - a);
        integral += fa * (std::cos(a) - std::cos(b)) + slope * (-(b - a) * std::cos(b) + std::sin(b) - std::sin(a));
    }
    grid.mean = 0.5 * integral;  // 2 pi integral / 4 pi
    if (normalize && grid.mean > 0.0)
    {
        // A profile of a hemisphere may go a little past it: hdEmbree allows 0.1 radians.
        const bool hemisphere = profile.vertical.back() - profile.vertical.front() <= 90.0 + 18.0 / M_PI;
        const double divisor = hemisphere ? 2.0 * grid.mean : grid.mean;
        for (float& value : grid.values)
            value = float(value / divisor);
        grid.mean /= divisor;
    }
    return grid;
}

}  // namespace ucr
