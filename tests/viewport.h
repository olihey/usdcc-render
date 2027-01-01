// A small viewport through UsdImagingGL whose AOVs tests read back as floats.
#pragma once

#include "engine.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/glf/simpleLight.h>
#include <pxr/imaging/glf/simpleMaterial.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

constexpr int kSize = 160;
inline int failures = 0;
// Every check, in order, for a test that reports them (parity_test's report).
inline std::vector<std::pair<bool, std::string>> checks;

inline void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    checks.emplace_back(ok, what);
    if (!ok)
        ++failures;
}

using Image = std::vector<float>;  // four floats a pixel

// The largest difference between two images, and between any of the AOVs of two frames.
inline double most(const Image& a, const Image& b)
{
    if (a.size() != b.size())
        return HUGE_VAL;
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i])  // infinities may be the same
        {
            const double off = std::abs(double(a[i]) - double(b[i]));
            d = std::max(d, std::isnan(off) ? HUGE_VAL : off);
        }
    return d;
}

inline double most(const std::map<std::string, Image>& a, const std::map<std::string, Image>& b)
{
    if (a.size() != b.size())
        return HUGE_VAL;
    double d = 0.0;
    for (const auto& [name, image] : a)
        d = std::max(d, b.count(name) ? most(image, b.at(name)) : HUGE_VAL);
    return d;
}

// Two renders of one thing are the same but for rounding, not to the bit: Metal's pipeline for a
// scene rounds differently from one for another. The tests wait for the scene's own
// (UCR_BENCH_EXACT, tests/CMakeLists.txt): the one for every scene, which renders until then, has
// the reference BSDF and sends the odd path another way.
constexpr double kRounding = 1e-5;

template <typename T>
void checkSame(const T& a, const T& b, const std::string& what)
{
    const double apart = most(a, b);
    char text[48];
    std::snprintf(text, sizeof(text), " (%.2e apart)", apart);
    check(apart < kRounding, what + text);
}

class Viewport
{
public:
    explicit Viewport(UsdStageRefPtr stage, const GfVec3d& eye = GfVec3d(3, 2.5, 5), int samples = 4,
                      const TfTokenVector& primvars = {TfToken("primvars:st"), TfToken("primvars:face")})
        : _stage(std::move(stage))
    {
        _names.insert(_names.end(), primvars.begin(), primvars.end());
        UsdGeomCamera camera = UsdGeomCamera::Define(_stage, SdfPath("/Camera"));
        camera.MakeMatrixXform().Set(GfMatrix4d(1.0).SetLookAt(eye, GfVec3d(0), GfVec3d(0, 1, 0)).GetInverse());
        check(_engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), "renderer loads");
        _engine.SetEnablePresentation(false);
        _engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(samples));
        _engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
        _engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
        _engine.SetCameraPath(SdfPath("/Camera"));
        _engine.SetRenderViewport(GfVec4d(0, 0, kSize, kSize));
        _engine.SetRendererAovs(_names);
    }
    void set(const char* setting, const VtValue& value)
    {
        if (std::string(setting) == "ucr:backend" && value.IsHolding<std::string>())
            _wanted = value.UncheckedGet<std::string>();
        _engine.SetRendererSetting(TfToken(setting), value);
    }
    // The active RenderPass and RenderSettings prims; empty for none.
    void pass(const SdfPath& path) { _engine.SetActiveRenderPassPrimPath(path); }
    void settings(const SdfPath& path) { _engine.SetActiveRenderSettingsPrimPath(path); }
    // A dome of the application's, which is on no stage.
    void appDome(bool on)
    {
        GlfSimpleLight dome;
        dome.SetIsDomeLight(true);
        dome.SetDiffuse(GfVec4f(1.0f));
        _engine.SetLightingState(on ? GlfSimpleLightVector{dome} : GlfSimpleLightVector(), GlfSimpleMaterial(),
                                 GfVec4f(0.0f));
    }
    // The camera, looking at the origin from eye.
    void look(const GfVec3d& eye)
    {
        UsdGeomCamera(_stage->GetPrimAtPath(SdfPath("/Camera")))
            .MakeMatrixXform()
            .Set(GfMatrix4d(1.0).SetLookAt(eye, GfVec3d(0), GfVec3d(0, 1, 0)).GetInverse());
    }
    VtDictionary stats() const { return _engine.GetRenderStats(); }
    bool command(const char* name) { return _engine.InvokeRendererCommand(TfToken(name)); }
    // The backend that rendered the last image.
    std::string backend() const
    {
        return VtDictionaryGet<std::string>(_engine.GetRenderStats(), "backend", VtDefault = std::string());
    }
    std::map<std::string, Image> at(int level, UsdTimeCode time = UsdTimeCode::Default())
    {
        UsdImagingGLRenderParams params;
        params.frame = time;
        params.complexity = 1.0f + 0.1f * float(level);
        for (int i = 0; i < 100000 && (i == 0 || !_engine.IsConverged()); ++i)
            _engine.Render(_stage->GetPseudoRoot(), params);
        // A backend that was asked for by name must be the one that rendered: one that cannot start
        // leaves its work to the CPU, and a test of it would then pass without testing it.
        if (!_wanted.empty() && _wanted != "auto")
            check(backend() == _wanted, "rendered by the " + _wanted + " backend (it was " + backend() + ")");
        std::map<std::string, Image> images;
        for (const TfToken& name : _names)
        {
            Image image(kSize * kSize * 4, 0.0f);
            if (HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(name))
            {
                buffer->Resolve();
                const void* data = buffer->Map();
                const size_t components = HdGetComponentCount(buffer->GetFormat());
                const HdFormat type = HdGetComponentFormat(buffer->GetFormat());
                for (size_t p = 0; p < kSize * kSize; ++p)
                    for (size_t c = 0; c < components; ++c)
                    {
                        const size_t i = p * components + c;
                        image[p * 4 + c] = type == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[i])
                                           : type == HdFormatInt32 ? float(static_cast<const int32_t*>(data)[i])
                                                                   : static_cast<const float*>(data)[i];
                    }
                buffer->Unmap();
            }
            else
                check(false, "has a buffer: " + name.GetString());
            images[name.GetString()] = std::move(image);
        }
        return images;
    }

private:
    UsdStageRefPtr _stage;
    UsdImagingGLEngine _engine{ucrEngineParameters()};
    TfTokenVector _names = {HdAovTokens->color, HdAovTokens->elementId, HdAovTokens->normal, TfToken("Peye")};
    std::string _wanted = TfGetenv("UCR_BACKEND", "");
};
