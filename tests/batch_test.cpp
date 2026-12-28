// A film whose samples a device takes many at a time (Device::samplesAtOnce) against one of a call a
// sample: the same to the bit, with the same samples taken. And that film read late, often or not at
// all, as its images are only copied for who reads them.
//
// Usage: batch_test <tests/scenes>
#include "viewport.h"

#include <pxr/base/tf/getenv.h>
#include <pxr/usd/sdf/layer.h>

#include <cstring>

namespace {

struct Film
{
    std::map<std::string, std::vector<char>> images;
    int samples = 0;
    int64_t active = 0;
    int calls = 0;
};

class Renderer
{
public:
    Renderer(const std::string& scene, const std::map<std::string, VtValue>& settings, int budgetMs, bool lens,
             const TfTokenVector& aovs)
        : _stage(UsdStage::Open(scene)), _aovs(aovs)
    {
        check(_stage && _engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), "renderer loads");
        if (lens)
        {
            _stage->SetEditTarget(_stage->GetSessionLayer());
            const UsdGeomCamera camera(_stage->GetPrimAtPath(SdfPath("/World/Camera")));
            camera.CreateFStopAttr().Set(1.0f);
            camera.CreateFocusDistanceAttr().Set(6.0f);
        }
        _engine.SetEnablePresentation(false);
        set("ucr:interactiveDenoise", VtValue(false));
        set("ucr:frameBudgetMs", VtValue(budgetMs));
        for (const auto& [name, value] : settings)
            set(name.c_str(), value);
        _engine.SetCameraPath(SdfPath("/World/Camera"));
        size(160, 90);
        _engine.SetRendererAovs(_aovs);
    }
    void set(const char* name, const VtValue& value) { _engine.SetRendererSetting(TfToken(name), value); }
    void size(int width, int height)
    {
        _engine.SetRenderBufferSize(GfVec2i(width, height));
        _engine.SetFraming(CameraUtilFraming(GfRect2i(GfVec2i(0, 0), width, height)));
    }
    void step() { _engine.Render(_stage->GetPseudoRoot(), UsdImagingGLRenderParams()); }
    Film finish(bool readEach = false)
    {
        Film film;
        do
        {
            step();
            ++film.calls;
            if (readEach)
                read();
        } while (!_engine.IsConverged() && film.calls < 100000);
        const VtDictionary stats = _engine.GetRenderStats();
        film.samples = VtDictionaryGet<int>(stats, "samples", VtDefault = -1);
        const auto active = stats.find("activePixels");
        film.active = active == stats.end() ? -1 : VtValue::Cast<int64_t>(active->second).GetWithDefault<int64_t>(-1);
        film.images = read();
        return film;
    }
    std::map<std::string, std::vector<char>> read()
    {
        std::map<std::string, std::vector<char>> images;
        for (const TfToken& name : _aovs)
        {
            HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(name);
            if (!buffer)
                continue;
            buffer->Resolve();
            const char* data = static_cast<const char*>(buffer->Map());
            const size_t pixels = size_t(buffer->GetWidth()) * buffer->GetHeight();
            images[name.GetString()].assign(data, data + pixels * HdDataSizeOfFormat(buffer->GetFormat()));
            buffer->Unmap();
        }
        return images;
    }

private:
    UsdStageRefPtr _stage;
    UsdImagingGLEngine _engine{ucrEngineParameters()};
    TfTokenVector _aovs;
};

void same(const Film& a, const Film& b, const std::string& what)
{
    check(a.samples == b.samples && a.active == b.active,
          what + ": the same samples (" + std::to_string(a.samples) + " and " + std::to_string(b.samples) + ")");
    for (const auto& [name, image] : a.images)
    {
        const auto other = b.images.find(name);
        size_t apart = 0, set = 0;
        if (other != b.images.end() && other->second.size() == image.size())
            for (size_t i = 0; i < image.size(); ++i)
            {
                apart += image[i] != other->second[i];
                set += image[i] != 0;
            }
        else
            apart = image.size();
        check(apart == 0 && set > 0, what + ": the same " + name + " (" + std::to_string(apart) + " bytes apart)");
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::fprintf(stderr, "usage: batch_test <tests/scenes>\n");
        return 2;
    }
    const std::string scenes = argv[1];
    using Settings = std::map<std::string, VtValue>;
    const TfTokenVector plain = {HdAovTokens->color};
    const TfTokenVector several = {HdAovTokens->color,  HdAovTokens->depth,           HdAovTokens->primId,
                                   HdAovTokens->normal, TfToken("CryptoObject00"), TfToken("sampleCount"),
                                   TfToken("lpe:C.*<L.>")};
    const auto samples = [](int most, float noise, int least) {
        return Settings{{"ucr:maxSamples", VtValue(most)},
                        {"ucr:noiseThreshold", VtValue(noise)},
                        {"ucr:minSamples", VtValue(least)}};
    };
    struct Case
    {
        const char* what;
        const char* scene;
        Settings settings;
        bool lens;
        TfTokenVector aovs;
    };
    Settings fireflies = samples(45, 0.0f, 16);
    fireflies["ucr:fireflyReweight"] = VtValue(true);
    const bool batches = TfGetenv("UCR_BACKEND", "") == "optix";
    for (const Case& c : {Case{"every sample", "m1_features", samples(45, 0.0f, 16), false, several},
                          Case{"adaptive", "m3_lights", samples(150, 0.1f, 7), false, several},
                          Case{"all stopped", "m2_patterns", samples(4096, 0.5f, 16), false, plain},
                          Case{"a lens", "m1_features", samples(45, 0.05f, 16), true, several},
                          Case{"fireflies", "m3_lights", fireflies, false, plain}})
    {
        const std::string scene = scenes + "/" + c.scene + ".usda";
        const Film one = Renderer(scene, c.settings, 0, c.lens, c.aovs).finish();
        check(one.calls >= one.samples, std::string(c.what) + ": a call for each sample without a budget");
        const Film many = Renderer(scene, c.settings, 2000, c.lens, c.aovs).finish();
        same(one, many, c.what);
        if (batches)
            check(many.calls <= 3, std::string(c.what) + ": few calls with one (" + std::to_string(many.calls) + ")");
    }

    const std::string scene = scenes + "/m1_features.usda";
    const Settings few = samples(20, 0.0f, 16);
    Renderer late(scene, few, 5, false, several);
    const Film once = late.finish();
    same(once, Renderer(scene, few, 5, false, several).finish(true), "read on every call");
    {
        // The image is finished, not read, and asked for again.
        Renderer again(scene, few, 5, false, several);
        Film film = again.finish();
        again.step();
        again.step();
        film.images = again.read();
        same(once, film, "read after more calls");
    }
    {
        // One that nobody reads, of another size, and then this one.
        Renderer sized(scene, few, 5, false, several);
        sized.size(320, 200);
        sized.step();
        sized.size(160, 90);
        same(once, sized.finish(), "after another size");
    }
    {
        // A debug view is shown whatever kernels render the image: a scene's own on OptiX have none.
        Settings view = few;
        view["ucr:debugView"] = VtValue(std::string("baseColor"));
        const std::vector<char>& image = once.images.at("color");
        const std::vector<char> shown = Renderer(scene, view, 2000, false, plain).finish().images.at("color");
        size_t apart = 0;
        for (size_t i = 0; i < std::min(image.size(), shown.size()); ++i)
            apart += image[i] != shown[i];
        check(shown.size() == image.size() && apart > image.size() / 10, "a debug view is not the image");
    }
    {
        // An unread image of a device that is no longer the one in use.
        Renderer switched(scene, few, 5, false, several);
        switched.step();
        switched.set("ucr:backend", VtValue(std::string("cpu")));
        const Film cpu = switched.finish();
        check(cpu.samples == 20 && !cpu.images.at("color").empty(), "another backend takes over");
        switched.set("ucr:backend", VtValue(TfGetenv("UCR_BACKEND", "auto")));
        same(once, switched.finish(), "and the first one again");
    }
    std::printf("%s\n", failures ? "batches: FAILED" : "batches: all passed");
    return failures ? 1 : 0;
}
