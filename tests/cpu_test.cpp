// The CPU backend against the Metal one: the same scenes with the same random numbers, so images
// may differ only where rounding sends a path another way.
#include "viewport.h"

#include <chrono>

namespace {

struct Difference
{
    double mean = 0.0;   // of the two images' averages, relative
    double apart = 0.0;  // share of pixels more than a twentieth off
};

Difference compare(const Image& a, const Image& b)
{
    Difference d;
    double sumA = 0.0, sumB = 0.0;
    size_t off = 0;
    for (size_t p = 0; p < a.size() / 4; ++p)
    {
        bool far = false;
        for (size_t c = 0; c < 3; ++c)
        {
            const double x = a[p * 4 + c], y = b[p * 4 + c];
            sumA += x;
            sumB += y;
            far = far || !(std::abs(x - y) <= 0.05 * std::max({std::abs(x), std::abs(y), 0.02}));
        }
        off += far ? 1 : 0;
    }
    d.mean = std::abs(sumA - sumB) / std::max({std::abs(sumA), std::abs(sumB), 1e-6});
    d.apart = double(off) / double(a.size() / 4);
    return d;
}

struct Case
{
    const char* name;
    const char* file;
    GfVec3d eye;
    bool guiding;
};

}  // namespace

int main(int argc, char** argv)
{
    const std::string scenes = argc > 1 ? argv[1] : "tests/scenes";
    const Case cases[] = {
        {"features", "m1_features.usda", {3, 2.5, 5}, false}, {"materials", "m2_materials.usda", {0, 4, 12}, false},
        {"patterns", "m2_patterns.usda", {0, 4, 12}, false},  {"lights", "m3_lights.usda", {0, 4, 12}, false},
        {"products", "m5_products.usda", {3, 2.5, 5}, false}, {"guided", "guiding_room.usda", {1.5, 1, 1.5}, true},
    };
    for (const Case& c : cases)
    {
        std::map<std::string, Image> images[2];
        double seconds[2];
        for (int i = 0; i < 2; ++i)
        {
            // The camera is added to the session, not to the file.
            const UsdStageRefPtr stage = UsdStage::Open(scenes + "/" + c.file);
            stage->SetEditTarget(stage->GetSessionLayer());
            Viewport view(stage, c.eye, 32, {});
            view.set("ucr:backend", VtValue(std::string(i == 0 ? "metal" : "cpu")));
            view.set("ucr:pathGuiding", VtValue(c.guiding));
            const auto start = std::chrono::steady_clock::now();
            images[i] = view.at(0);
            seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        const std::string name = c.name;
        std::printf("%s: Metal %.2f s, CPU %.2f s\n", c.name, seconds[0], seconds[1]);
        double light = 0.0;
        for (const float v : images[0]["color"])
            light += v;
        check(light > 0.0, name + ": there is something to see");
        for (const auto& [aov, metal] : images[0])
        {
            const Difference d = compare(metal, images[1][aov]);
            char text[160];
            std::snprintf(text, sizeof(text), "%s, %s: averages %.2f %% apart, %.2f %% of pixels differ", c.name,
                          aov.c_str(), d.mean * 100.0, d.apart * 100.0);
            // Guiding learns in whatever order threads come, so only the averages agree.
            const bool loose = c.guiding && aov == "color";
            check(d.mean < (loose ? 0.03 : 0.01) && (loose || d.apart < 0.03), text);
        }
    }
    return failures == 0 ? 0 : 1;
}
