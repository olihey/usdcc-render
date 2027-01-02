// ucr: renders a stage's frames to OpenEXR files with usdcc Render (docs/ARCHITECTURE.md §9).
// What to render comes from the stage's RenderSettings prim, its products and vars; options
// say it for stages without one, and change it for those that have one.
#include "bench.h"
#include "core/aov.h"
#include "output/exr_writer.h"

#include <pxr/base/arch/env.h>
#include <pxr/base/arch/systemInfo.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/range2f.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/plug/plugin.h>
#include <pxr/base/plug/registry.h>
#include <pxr/base/tf/pathUtils.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/cameraUtil/framing.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hdx/tokens.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usd/editContext.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdHydra/renderPassAPI.h>
#include <pxr/usd/usdRender/pass.h>
#include <pxr/usd/usdRender/product.h>
#include <pxr/usd/usdRender/settings.h>
#include <pxr/usd/usdRender/spec.h>
#include <pxr/usd/usdRender/tokens.h>
#include <pxr/usd/usdUtils/timeCodeRange.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>
#include <pxr/usdImaging/usdImagingGL/renderParams.h>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

const char* const kUsage = R"(usage: ucr [options] stage.usd

Renders the stage's RenderSettings prim: its products, each a file with a part for every
render var. Without one, the image of one camera.

  -s, --settings PATH     the RenderSettings prim (default: the render pass's, else the stage's own)
  -p, --pass PATH         a RenderPass prim to render, once for each: its settings (unless -s names
                          others) and its collections
      --all-passes        all of the stage's RenderPass prims, one after the other
  -c, --camera PATH       the camera (default: the settings', else the stage's first)
  -f, --frames SPEC       frames: 1, 1:10, 1:10x2, or several separated by commas
  -o, --output FILE       the file to write; #### is the frame. Products without a name use it
                          too (default: the stage's name with .exr). "<pass>" (in quotes, for
                          the shell) is the render pass's name; without it _<pass> goes before the frame
  -r, --resolution WxH    pixels
  -a, --aov NAME          an AOV beside the image, once for each: normal, depth, albedo,
                          lpe:C<RD>.*[LO], primvars:st, cryptoObject, ...
  -n, --samples N         samples a pixel at most
  -d, --denoise MODE      off, color or all (the light path AOVs too)
      --refine LEVEL      how often subdivision surfaces are refined, 0 to 8 (default 2)
      --hide-dome         dome lights still light the scene and show in reflections, but not
                          behind it: the alpha there is 0, not 1
      --back-plates       the camera's back plates behind the scene, as a viewport shows them
                          (and no dome there)
      --set NAME=VALUE    any ucr: setting, with or without the prefix
      --list              what the stage asks for, without rendering
  -q, --quiet             no progress
  -h, --help

Benchmarks (docs/BENCHMARKS.md):
      --bench FILE        times every sample and writes them, with the time of everything
                          around them, as JSON
      --profile LEVEL     1 times samples (what --bench does); 2 also each GPU pass of a sample
      --count-paths       counts rays, shading and path lengths (CPU backend)
      --ablate LIST       leaves work out of the path tracer (Metal backend), to see what it
                          costs: primaryOnly, noMaterialCode, noTextures, noNee, noShadowRays,
                          lambert, separated by commas. The image is wrong. hashSampler puts a
                          hash in the Sobol sequence's place: the image is noisier. Or does it
                          twice, and the image is right: twicePrepare, twiceEval, twicePdf,
                          twiceSample, twiceTrace, twiceSurface; with idle the second call is
                          compiled in and never runs
      --features LIST     compiles the kernel with (+) or without (-) what materials may use,
                          whatever the scene's do (Metal backend): coatFuzz, dispersion,
                          translucency, metallic, as in +coatFuzz,-metallic
      --gpu-trace FILE    captures one sample's GPU commands as a .gputrace for Xcode (Metal)
      --gpu-trace-sample N  which sample (default 8)
      --no-output         renders without writing files
)";

struct Options
{
    std::string stage, output;
    SdfPath settings, camera;
    std::vector<SdfPath> passes;
    bool allPasses = false;
    std::vector<double> frames;
    GfVec2i resolution{0, 0};
    std::vector<std::string> aovs;
    std::vector<std::pair<std::string, std::string>> set;
    int refine = 2;
    bool hideDome = false, backPlates = false, list = false, quiet = false;
    // Benchmarks.
    std::string bench, ablate, features, gpuTrace;
    int profile = 0, gpuTraceSample = -1;
    bool countPaths = false, noOutput = false;
};

// A layer of a file: one AOV, or all of a Cryptomatte layer's.
struct Layer
{
    std::string name;
    std::vector<std::string> aovs;
    int components = 4;
    bool half = false;
    bool crypto = false;
};

struct Product
{
    std::string path;  // the file, with its frame still to be put in
    std::vector<Layer> layers;
};

// Products that show the same pixels are rendered together.
struct Pass
{
    SdfPath camera;
    GfVec2i resolution{1920, 1080};
    float pixelAspect = 1.0f;
    CameraUtilConformWindowPolicy policy = CameraUtilFit;
    GfRange2f dataWindowNDC{GfVec2f(0.0f), GfVec2f(1.0f)};
    bool motionBlur = true;
    bool depthOfField = true;
    std::map<std::string, VtValue> settings;  // ucr: ones the product has over the settings prim's
    std::vector<Product> products;
    bool sees(const Pass& other) const
    {
        return camera == other.camera && resolution == other.resolution && pixelAspect == other.pixelAspect &&
               policy == other.policy && dataWindowNDC == other.dataWindowNDC && motionBlur == other.motionBlur &&
               depthOfField == other.depthOfField && settings == other.settings;
    }
};

// A UsdRenderPass prim: what of the stage a render shows, and with which settings.
struct RenderPass
{
    SdfPath path, settings;
    std::string type, renderer, file;
    std::vector<std::string> command;
    SdfPathVector inputs;
};

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

Options parse(int argc, char** argv)
{
    Options options;
    const auto path = [](const std::string& text) {
        if (!SdfPath::IsValidPathString(text) || !SdfPath(text).IsAbsolutePath())
            fail("not a prim's path: " + text);
        return SdfPath(text);
    };
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        std::optional<std::string> joined;
        if (arg.rfind("--", 0) == 0)
            if (const size_t equals = arg.find('='); equals != std::string::npos)
            {
                joined = arg.substr(equals + 1);
                arg.resize(equals);
            }
        const auto is = [&arg](const char* shortName, const char* longName) { return arg == shortName || arg == longName; };
        const auto value = [&]() -> std::string {
            if (joined)
                return *joined;
            if (i + 1 >= argc)
                fail(arg + " needs a value");
            return argv[++i];
        };
        if (is("-h", "--help"))
        {
            std::fputs(kUsage, stdout);
            std::exit(0);
        }
        else if (is("-s", "--settings"))
            options.settings = path(value());
        else if (is("-p", "--pass"))
        {
            const SdfPath pass = path(value());
            if (std::find(options.passes.begin(), options.passes.end(), pass) == options.passes.end())
                options.passes.push_back(pass);
        }
        else if (arg == "--all-passes")
            options.allPasses = true;
        else if (is("-c", "--camera"))
            options.camera = path(value());
        else if (is("-o", "--output"))
            options.output = value();
        else if (is("-a", "--aov"))
            options.aovs.push_back(value());
        else if (is("-n", "--samples"))
            options.set.emplace_back("ucr:maxSamples", value());
        else if (is("-d", "--denoise"))
            options.set.emplace_back("ucr:denoise", value());
        else if (arg == "--refine")
        {
            const std::string text = value();
            if (text.size() != 1 || text[0] < '0' || text[0] > '8')
                fail("a refine level is 0 to 8, not " + text);
            options.refine = text[0] - '0';
        }
        else if (arg == "--hide-dome")
            options.hideDome = true;
        else if (arg == "--back-plates")
            options.backPlates = true;
        else if (arg == "--list")
            options.list = true;
        else if (arg == "--bench")
            options.bench = value();
        else if (arg == "--profile")
            options.profile = std::atoi(value().c_str());
        else if (arg == "--count-paths")
            options.countPaths = true;
        else if (arg == "--ablate")
            options.ablate = value();
        else if (arg == "--features")
            options.features = value();
        else if (arg == "--gpu-trace")
            options.gpuTrace = value();
        else if (arg == "--gpu-trace-sample")
            options.gpuTraceSample = std::atoi(value().c_str());
        else if (arg == "--no-output")
            options.noOutput = true;
        else if (is("-q", "--quiet"))
            options.quiet = true;
        else if (is("-r", "--resolution"))
        {
            const std::string text = value();
            int used = 0;
            if (std::sscanf(text.c_str(), "%dx%d%n", &options.resolution[0], &options.resolution[1], &used) != 2 ||
                size_t(used) != text.size() || options.resolution[0] < 1 || options.resolution[1] < 1)
                fail("a resolution is WIDTHxHEIGHT, not " + text);
        }
        else if (is("-f", "--frames"))
            for (const std::string& part : TfStringSplit(value(), ","))
            {
                const UsdUtilsTimeCodeRange range = UsdUtilsTimeCodeRange::CreateFromFrameSpec(part);
                if (!range.IsValid())
                    fail("not frames: " + part);
                for (const UsdTimeCode& time : range)
                    options.frames.push_back(time.GetValue());
            }
        else if (arg == "--set")
        {
            const std::string text = value();
            const size_t equals = text.find('=');
            if (equals == std::string::npos || equals == 0)
                fail("--set takes NAME=VALUE, not " + text);
            const std::string name = text.substr(0, equals);
            options.set.emplace_back(name.find(':') == std::string::npos ? "ucr:" + name : name, text.substr(equals + 1));
        }
        else if (arg.size() > 1 && arg[0] == '-')
            fail("there is no option " + arg);
        else if (options.stage.empty())
            options.stage = arg;
        else
            fail("one stage at a time: " + arg);
    }
    if (options.stage.empty())
        fail("which stage? (ucr --help)");
    if (options.allPasses && !options.passes.empty())
        fail("--pass or --all-passes, not both");
    return options;
}

// The plugin of this build or install, unless PXR_PLUGINPATH_NAME has one already.
void findPlugin(const char* program)
{
    PlugRegistry& registry = PlugRegistry::GetInstance();
    if (registry.GetPluginWithName("hdUcr"))
        return;
    const std::filesystem::path own(TfRealPath(ArchGetExecutablePath()));
    registry.RegisterPlugins((own.parent_path().parent_path() / "plugin" / "usd").string() + "/");
    if (!registry.GetPluginWithName("hdUcr"))
        fail(std::string("the hdUcr plugin is not in ../plugin/usd of ") + program + "; PXR_PLUGINPATH_NAME says where it is");
}

bool isHalf(const std::string& type)
{
    return type.rfind("half", 0) == 0 || (type.size() > 1 && type.back() == 'h');
}

// The Hydra AOV a render var asks for.
std::string sourceAov(const std::string& name, const TfToken& type)
{
    const auto prefixed = [&name](const char* prefix) { return name.rfind(prefix, 0) == 0 ? name : prefix + name; };
    if (type == UsdRenderTokens->lpe)
        return prefixed("lpe:");
    if (type == UsdRenderTokens->primvar)
        return prefixed("primvars:");
    // RenderMan's names for the image.
    return name == "Ci" || name == "rgba" || name == "beauty" ? "color" : name;
}

// Adds a layer for an AOV; "cryptoObject" stands for all of its ranks.
void addLayer(std::vector<Layer>* layers, std::string name, const std::string& aov, const std::string& dataType)
{
    for (uint32_t k = 0; k < UCR_CRYPTO_LAYERS; ++k)
    {
        const std::string crypto = ucr::cryptoLayerName(k);
        if (aov != crypto && ucr::parseAovName(aov).kind != ucr::AovName::Kind::Crypto)
            continue;
        if (aov.rfind(crypto, 0) != 0)
            continue;
        if (std::any_of(layers->begin(), layers->end(), [&](const Layer& l) { return l.name == crypto; }))
            return;
        Layer layer{crypto, {}, 4, false, true};
        for (uint32_t level = 0; level < ucr::kCryptoLevels; ++level)
            layer.aovs.push_back(TfStringPrintf("%s%02u", crypto.c_str(), level));
        layers->push_back(std::move(layer));
        return;
    }
    const ucr::AovName parsed = ucr::parseAovName(aov);
    if (parsed.kind == ucr::AovName::Kind::None)
    {
        std::fprintf(stderr, "ucr: there is no AOV %s; %s is left out\n", aov.c_str(), name.c_str());
        return;
    }
    Layer layer{std::move(name), {aov}, parsed.components, false, false};
    const bool light = parsed.kind == ucr::AovName::Kind::Color || parsed.type == UCR_AOV_LPE;
    if (dataType.empty())
        layer.half = light;
    else
    {
        layer.half = isHalf(dataType);
        // The channels the var's type has, where the AOV has more.
        const TfType type = SdfSchema::GetInstance().FindType(TfToken(dataType)).GetType();
        const SdfTupleDimensions shape = SdfSchema::GetInstance().FindType(TfToken(dataType)).GetDimensions();
        if (type && shape.size <= 1)
            layer.components = std::min(layer.components, shape.size == 1 ? int(shape.d[0]) : 1);
    }
    const std::string base = layer.name;
    for (int i = 2; std::any_of(layers->begin(), layers->end(), [&](const Layer& l) { return l.name == layer.name; }); ++i)
        layer.name = base + std::to_string(i);
    layers->push_back(std::move(layer));
}

CameraUtilConformWindowPolicy windowPolicy(const TfToken& policy)
{
    if (policy == UsdRenderTokens->cropAperture)
        return CameraUtilCrop;
    if (policy == UsdRenderTokens->adjustApertureWidth)
        return CameraUtilMatchVertically;
    if (policy == UsdRenderTokens->adjustApertureHeight)
        return CameraUtilMatchHorizontally;
    if (policy == UsdRenderTokens->adjustPixelAspectRatio)
        return CameraUtilDontConform;
    return CameraUtilFit;
}

SdfPath firstCamera(const UsdStageRefPtr& stage)
{
    for (const UsdPrim& prim : stage->Traverse())
        if (prim.IsA<UsdGeomCamera>())
            return prim.GetPath();
    return {};
}

// The file of a frame: #### is replaced, and added where there is none and several frames.
std::string filePath(const std::string& pattern, double frame, bool several)
{
    std::string path = pattern;
    size_t from = path.rfind('#');
    if (from == std::string::npos)
    {
        if (!several)
            return path;
        const size_t slash = path.find_last_of("/\\");
        const size_t name = slash == std::string::npos ? 0 : slash + 1;
        const size_t dot = path.rfind('.');
        from = dot == std::string::npos || dot <= name ? path.size() : dot;
        path.insert(from, ".####");
        from += 4;
    }
    size_t to = from + 1;
    while (from > 0 && path[from - 1] == '#')
        --from;
    const double whole = std::floor(frame);
    std::string number = TfStringPrintf("%0*d", int(to - from), int(whole));
    if (frame != whole)
        number += TfStringPrintf("_%03d", int(std::lround((frame - whole) * 1000.0)));
    return path.replace(from, to - from, number);
}

// The file of a render pass, with its frame still to be put in: <pass> is replaced. Where there is
// none each pass still gets its own file, as usdcc names them: _<pass> goes before the frame.
std::string passFile(std::string pattern, const std::string& pass)
{
    const std::string token = "<pass>";
    if (!pass.empty() && pattern.find(token) == std::string::npos)
    {
        const size_t slash = pattern.find_last_of("/\\");
        const size_t name = slash == std::string::npos ? 0 : slash + 1;
        size_t at = pattern.rfind('#');
        if (at != std::string::npos && at >= name)
        {
            while (at > name && pattern[at - 1] == '#')
                --at;
            if (at == name)
                pattern.insert(at, token + ".");
            else
                pattern.insert(std::string("._-").find(pattern[at - 1]) == std::string::npos ? at : at - 1, "_" + token);
        }
        else
        {
            const size_t dot = pattern.rfind('.');
            pattern.insert(dot == std::string::npos || dot <= name ? pattern.size() : dot, "_" + token);
        }
    }
    return TfStringReplace(pattern, token, pass);
}

RenderPass readRenderPass(const UsdPrim& prim)
{
    const UsdRenderPass from(prim);
    RenderPass pass;
    pass.path = prim.GetPath();
    TfToken type, renderer;
    from.GetPassTypeAttr().Get(&type);
    pass.type = type.GetString();
    if (prim.HasAPI<UsdHydraRenderPassAPI>())
        UsdHydraRenderPassAPI(prim).GetHydraRendererNameAttr().Get(&renderer);
    pass.renderer = renderer.GetString();
    SdfAssetPath file;
    from.GetFileNameAttr().Get(&file);
    pass.file = file.GetAssetPath();
    VtArray<std::string> command;
    from.GetCommandAttr().Get(&command);
    pass.command.assign(command.begin(), command.end());
    SdfPathVector sources;
    from.GetRenderSourceRel().GetForwardedTargets(&sources);
    if (!sources.empty())
        pass.settings = sources.front();
    from.GetInputPassesRel().GetForwardedTargets(&pass.inputs);
    return pass;
}

// All of the stage's, those that others take in before them.
std::vector<RenderPass> readRenderPasses(const UsdStageRefPtr& stage)
{
    std::vector<RenderPass> found, ordered;
    for (const UsdPrim& prim : stage->Traverse())
        if (prim.IsA<UsdRenderPass>())
            found.push_back(readRenderPass(prim));
    std::map<SdfPath, int> state;  // 1: its inputs are being looked at, 2: done
    const std::function<void(const RenderPass&)> visit = [&](const RenderPass& pass) {
        if (state[pass.path] == 2)
            return;
        if (state[pass.path] == 1)
            fail("the render pass " + pass.path.GetString() + " is among its own inputPasses");
        state[pass.path] = 1;
        for (const SdfPath& input : pass.inputs)
            for (const RenderPass& other : found)
                if (other.path == input)
                    visit(other);
        state[pass.path] = 2;
        ordered.push_back(pass);
    };
    for (const RenderPass& pass : found)
        visit(pass);
    return ordered;
}

bool isOurs(const std::string& renderer)
{
    return renderer.empty() || renderer == "HdUcrRendererPlugin" || renderer == "usdcc Render";
}

// The ones to render; none without the options, for the stage as it is.
std::vector<RenderPass> chosenPasses(const UsdStageRefPtr& stage, const Options& options)
{
    std::vector<RenderPass> passes;
    for (const SdfPath& path : options.passes)
    {
        const UsdPrim prim = stage->GetPrimAtPath(path);
        if (!prim || !prim.IsA<UsdRenderPass>())
            fail("there is no RenderPass prim " + path.GetString());
        if (!prim.IsActive())
            fail("the render pass " + path.GetString() + " is not active");
        passes.push_back(readRenderPass(prim));
        if (!passes.back().file.empty())
            fail("the render pass " + path.GetString() + " is another program's: it has the fileName " +
                 passes.back().file);
    }
    if (options.allPasses)
    {
        for (RenderPass& pass : readRenderPasses(stage))
            if (!pass.file.empty())
                std::fprintf(stderr, "ucr: %s is another program's (it has a fileName) and is left out\n",
                             pass.path.GetText());
            else if (!isOurs(pass.renderer))
                std::fprintf(stderr, "ucr: %s is for %s and is left out; --pass renders it\n", pass.path.GetText(),
                             pass.renderer.c_str());
            else
                passes.push_back(std::move(pass));
        if (passes.empty())
            fail("--all-passes: the stage has no RenderPass prim to render");
    }
    return passes;
}

// Whether a pass prunes a prim, itself or with something above it.
bool prunes(const UsdStageRefPtr& stage, const SdfPath& pass, const SdfPath& path)
{
    const UsdCollectionAPI prune(stage->GetPrimAtPath(pass), TfToken("prune"));
    if (!prune)
        return false;
    const UsdCollectionMembershipQuery query = prune.ComputeMembershipQuery();
    for (SdfPath at = path; at.IsPrimPath(); at = at.GetParentPath())
        if (query.IsPathIncluded(at))
            return true;
    return false;
}

// What UsdRenderComputeSpec makes of the settings for a product that adds nothing. Without settings,
// their defaults.
UsdRenderSpec::Product withoutProducts(const UsdRenderSettings& settings)
{
    UsdRenderSpec::Product product{};
    product.resolution = GfVec2i(1920, 1080);
    product.pixelAspectRatio = 1.0f;
    product.dataWindowNDC = GfRange2f(GfVec2f(0.0f), GfVec2f(1.0f));
    if (!settings)
        return product;
    SdfPathVector cameras;
    settings.GetCameraRel().GetForwardedTargets(&cameras);
    product.cameraPath = cameras.empty() ? SdfPath() : cameras.front();
    settings.GetResolutionAttr().Get(&product.resolution);
    settings.GetPixelAspectRatioAttr().Get(&product.pixelAspectRatio);
    settings.GetAspectRatioConformPolicyAttr().Get(&product.aspectRatioConformPolicy);
    GfVec4f window(0.0f, 0.0f, 1.0f, 1.0f);
    settings.GetDataWindowNDCAttr().Get(&window);
    product.dataWindowNDC = GfRange2f(GfVec2f(window[0], window[1]), GfVec2f(window[2], window[3]));
    settings.GetDisableMotionBlurAttr().Get(&product.disableMotionBlur);
    settings.GetDisableDepthOfFieldAttr().Get(&product.disableDepthOfField);
    // The one policy that is about the pixels; the others are the window's (windowPolicy).
    GfVec2f aperture(0.0f);
    if (const UsdGeomCamera camera{settings.GetPrim().GetStage()->GetPrimAtPath(product.cameraPath)})
    {
        camera.GetHorizontalApertureAttr().Get(&aperture[0]);
        camera.GetVerticalApertureAttr().Get(&aperture[1]);
    }
    if (product.aspectRatioConformPolicy == UsdRenderTokens->adjustPixelAspectRatio && aperture[0] > 0.0f &&
        aperture[1] > 0.0f && product.resolution[0] > 0 && product.resolution[1] > 0)
        product.pixelAspectRatio =
            aperture[0] / aperture[1] * float(product.resolution[1]) / float(product.resolution[0]);
    return product;
}

std::vector<Pass> readPasses(const UsdStageRefPtr& stage, const Options& options, const SdfPath& settingsPath,
                             const SdfPath& renderPass, TfTokenVector* purposes)
{
    std::string output = options.output;
    if (output.empty())
        output = std::filesystem::path(options.stage).stem().string() + ".exr";
    std::vector<Pass> passes;
    const auto add = [&](Pass pass, Product product) {
        if (!options.camera.IsEmpty())
            pass.camera = options.camera;
        if (pass.camera.IsEmpty())
            pass.camera = firstCamera(stage);
        if (!UsdGeomCamera(stage->GetPrimAtPath(pass.camera)))
            fail(pass.camera.IsEmpty() ? "the stage has no camera" : "there is no camera " + pass.camera.GetString());
        if (!renderPass.IsEmpty() && prunes(stage, renderPass, pass.camera))
            fail("the render pass " + renderPass.GetString() + " prunes the camera " + pass.camera.GetString());
        if (options.resolution[0] > 0)
            pass.resolution = options.resolution;
        if (pass.resolution[0] < 1 || pass.resolution[1] < 1)
            pass.resolution = GfVec2i(1920, 1080);
        for (const std::string& aov : options.aovs)
            addLayer(&product.layers, ucr::parseAovName(aov).kind == ucr::AovName::Kind::Channel &&
                                              ucr::parseAovName(aov).type == UCR_AOV_LPE
                                          ? aov.substr(4)
                                          : aov,
                     aov, "");
        if (product.layers.empty())
            return;
        auto same = std::find_if(passes.begin(), passes.end(), [&](const Pass& other) { return other.sees(pass); });
        if (same == passes.end())
            same = passes.insert(passes.end(), std::move(pass));
        same->products.push_back(std::move(product));
    };

    const UsdRenderSettings settings(stage->GetPrimAtPath(settingsPath));
    UsdRenderSpec spec;
    if (settings)
    {
        spec = UsdRenderComputeSpec(settings, {TfToken("ucr")});
        purposes->assign(spec.includedPurposes.begin(), spec.includedPurposes.end());
    }
    if (spec.products.empty())
        // One product, the image, as the settings say.
        spec.products.push_back(withoutProducts(settings));
    std::set<std::string> files;
    for (const UsdRenderSpec::Product& from : spec.products)
    {
        Pass pass;
        pass.camera = from.cameraPath;
        pass.resolution = from.resolution;
        pass.pixelAspect = from.pixelAspectRatio;
        pass.policy = windowPolicy(from.aspectRatioConformPolicy);
        pass.dataWindowNDC = from.dataWindowNDC;
        pass.motionBlur = !from.disableMotionBlur;
        pass.depthOfField = !from.disableDepthOfField;
        Product product;
        product.path = from.name.GetString();
        if (product.path.empty() || (!options.output.empty() && spec.products.size() == 1))
            product.path = output;
        if (std::filesystem::path(product.path).extension() != ".exr")
            product.path += ".exr";
        product.path = passFile(product.path, renderPass.IsEmpty() ? std::string() : renderPass.GetName());
        if (from.type == "deepRaster")
            std::fprintf(stderr, "ucr: %s is a deepRaster product; there are no deep images, it is written flat\n",
                         from.renderProductPath.GetText());
        for (const auto& [name, value] : from.namespacedSettings)
            // The command line's go over these.
            if (std::none_of(options.set.begin(), options.set.end(), [&](const auto& set) { return set.first == name; }))
                pass.settings[name] = value;
        if (!files.insert(product.path).second)
            fail("two products write " + product.path);
        for (const size_t index : from.renderVarIndices)
        {
            const UsdRenderSpec::RenderVar& var = spec.renderVars[index];
            const std::string name = var.renderVarPath.GetName();
            addLayer(&product.layers, name, sourceAov(var.sourceName.empty() ? name : var.sourceName, var.sourceType),
                     var.dataType.GetString());
        }
        if (from.renderVarIndices.empty())
            addLayer(&product.layers, "color", "color", "");
        add(std::move(pass), std::move(product));
    }
    return passes;
}

// A buffer's pixels as floats, the top row first.
struct Image
{
    int width = 0, height = 0;
    size_t components = 0;
    std::vector<float> data;
};

Image readBuffer(HdRenderBuffer* buffer, const std::string& name)
{
    Image image;
    if (!buffer)
        fail("the renderer has no buffer for " + name);
    buffer->Resolve();
    const HdFormat format = buffer->GetFormat(), component = HdGetComponentFormat(format);
    image.width = int(buffer->GetWidth());
    image.height = int(buffer->GetHeight());
    image.components = HdGetComponentCount(format);
    image.data.resize(size_t(image.width) * size_t(image.height) * image.components);
    const void* data = buffer->Map();
    const size_t row = size_t(image.width) * image.components;
    for (int y = 0; data && y < image.height; ++y)
    {
        float* to = image.data.data() + size_t(y) * row;
        const size_t from = size_t(image.height - 1 - y) * row;
        for (size_t i = 0; i < row; ++i)
            if (component == HdFormatFloat32)
                to[i] = static_cast<const float*>(data)[from + i];
            else if (component == HdFormatFloat16)
                to[i] = float(static_cast<const GfHalf*>(data)[from + i]);
            else if (component == HdFormatInt32)
                to[i] = float(static_cast<const int32_t*>(data)[from + i]);
    }
    buffer->Unmap();
    if (!data)
        fail("cannot read " + name);
    return image;
}

class Renderer
{
public:
    Renderer(UsdStageRefPtr stage, const Options& options, const SdfPath& settings, const SdfPath& renderPass,
             TfTokenVector purposes, bench::Report* report)
        : _stage(std::move(stage)), _options(options), _settings(settings), _purposes(std::move(purposes)),
          _report(report)
    {
        UsdImagingGLEngine::Parameters parameters;
        parameters.rendererPluginId = TfToken("HdUcrRendererPlugin");
        parameters.gpuEnabled = false;  // no GL or Hgi: the delegate has its own device
        _engine = std::make_unique<UsdImagingGLEngine>(parameters);
        if (_engine->GetCurrentRendererId() != parameters.rendererPluginId)
            fail("the render delegate does not start");
        _engine->SetEnablePresentation(false);
        _engine->SetRendererSetting(HdRenderSettingsTokens->enableInteractive, VtValue(false));
        _engine->SetRendererSetting(TfToken("ucr:frameBudgetMs"), VtValue(200));
        _engine->SetRendererSetting(HdRenderSettingsTokens->domeLightCameraVisibility, VtValue(!options.hideDome));
        // A plate is for a viewport: what is behind a final frame is put there when it is composited. The
        // stage's settings and --set may say otherwise.
        _engine->SetRendererSetting(TfToken("ucr:backPlates"), VtValue(options.backPlates));
        if (!settings.IsEmpty())
            _engine->SetActiveRenderSettingsPrimPath(settings);
        if (!renderPass.IsEmpty())
            _engine->SetActiveRenderPassPrimPath(renderPass);
        // What the products of the last render pass had.
        _stage->GetSessionLayer()->Clear();
        applySettings();
    }

    // Finds the settings that only some products have, for what the others render with.
    void prepare(const std::vector<Pass>& passes)
    {
        const std::map<std::string, VtValue> known = knownSettings();
        const UsdPrim prim = _settings.IsEmpty() ? UsdPrim() : _stage->GetPrimAtPath(_settings);
        for (const Pass& pass : passes)
            for (const auto& [name, value] : pass.settings)
            {
                if (_base.count(name))
                    continue;
                if (!known.count(name))
                {
                    std::fprintf(stderr, "ucr: there is no setting %s; the product's is ignored\n", name.c_str());
                    continue;
                }
                VtValue usual;
                const UsdAttribute authored = prim ? prim.GetAttribute(TfToken(name)) : UsdAttribute();
                if (!authored || !authored.Get(&usual))
                    usual = _engine->GetRendererSetting(TfToken(name));
                _base[name] = usual.IsEmpty() ? known.at(name) : usual;
            }
    }

    void render(const Pass& pass, double frame, bool timed, bool several)
    {
        // Data window, as RenderMan and the product's schema round it; y down.
        const GfVec2f low = pass.dataWindowNDC.GetMin(), high = pass.dataWindowNDC.GetMax();
        const float w = float(pass.resolution[0]), h = float(pass.resolution[1]);
        const int x0 = int(std::ceil(w * low[0] - 0.5f)), x1 = int(std::ceil(w * high[0] - 0.5f));
        const int y0 = int(std::ceil(h * (1.0f - high[1]) - 0.5f)), y1 = int(std::ceil(h * (1.0f - low[1]) - 0.5f));
        if (x1 <= x0 || y1 <= y0)
            fail("a product's data window is empty");
        const GfVec2i size(x1 - x0, y1 - y0);

        for (const auto& [name, usual] : _base)
        {
            const auto own = pass.settings.find(name);
            const VtValue cast = own == pass.settings.end() ? usual : VtValue::CastToTypeOf(own->second, usual);
            if (cast.IsEmpty())
                fail(name + " of a product has the wrong type, " + own->second.GetTypeName());
            set(name, cast);
        }

        std::vector<std::string> aovs;
        for (const Product& product : pass.products)
            for (const Layer& layer : product.layers)
                for (const std::string& aov : layer.aovs)
                    if (std::find(aovs.begin(), aovs.end(), aov) == aovs.end())
                        aovs.push_back(aov);
        // The engine takes colour first; it is rendered anyway.
        aovs.erase(std::remove(aovs.begin(), aovs.end(), "color"), aovs.end());
        aovs.insert(aovs.begin(), "color");
        _engine->SetRendererAovs(TfToTokenVector(aovs));
        _engine->SetCameraPath(pass.camera);
        _engine->SetRendererSetting(HdRenderSettingsPrimTokens->disableMotionBlur, VtValue(!pass.motionBlur));
        _engine->SetRendererSetting(HdRenderSettingsPrimTokens->disableDepthOfField, VtValue(!pass.depthOfField));
        _engine->SetOverrideWindowPolicy(pass.policy);
        // Only the data window has pixels: the whole image's window lies around it.
        _engine->SetRenderBufferSize(size);
        _engine->SetFraming(CameraUtilFraming(GfRange2f(GfVec2f(float(-x0), float(-y0)), GfVec2f(w - float(x0), h - float(y0))),
                                              GfRect2i(GfVec2i(0, 0), size[0], size[1]), pass.pixelAspect));

        UsdImagingGLRenderParams params;
        params.frame = timed ? UsdTimeCode(frame) : UsdTimeCode::Default();
        params.enableLighting = true;
        params.enableSceneLights = true;
        params.enableSceneMaterials = true;
        params.colorCorrectionMode = HdxColorCorrectionTokens->disabled;
        params.clearColor = GfVec4f(0.0f);
        params.highlight = false;
        params.complexity = 1.0f + 0.1f * float(_options.refine);  // the engine's steps of a level
        const auto shown = [this](const TfToken& purpose) {
            return std::find(_purposes.begin(), _purposes.end(), purpose) != _purposes.end();
        };
        params.showGuides = shown(UsdGeomTokens->guide);
        params.showProxy = shown(UsdGeomTokens->proxy);
        params.showRender = _purposes.empty() || shown(UsdGeomTokens->render);

        const auto start = std::chrono::steady_clock::now();
        // For a benchmark: every call of the engine, the first of which also reads the stage into
        // Hydra, builds the scene and uploads it.
        std::string calls = "[";
        double firstCallMs = 0.0, sceneUpdateMs = 0.0, deviceUpdateMs = 0.0;
        do
        {
            const auto callStart = std::chrono::steady_clock::now();
            _engine->Render(_stage->GetPseudoRoot(), params);
            if (_report->on())
            {
                const double ms = bench::msSince(callStart);
                const VtDictionary stats = _engine->GetRenderStats();
                if (calls.size() == 1)
                {
                    firstCallMs = ms;
                    sceneUpdateMs = VtDictionaryGet<double>(stats, "sceneUpdateMs", VtDefault = 0.0);
                    deviceUpdateMs = VtDictionaryGet<double>(stats, "deviceUpdateMs", VtDefault = 0.0);
                }
                calls += TfStringPrintf("%s[%.3f,%d]", calls.size() > 1 ? "," : "", ms,
                                        VtDictionaryGet<int>(stats, "samples", VtDefault = 0));
            }
            progress(timed, frame);
        } while (!_engine->IsConverged());
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        const auto readStart = std::chrono::steady_clock::now();
        std::map<std::string, Image> images;
        for (const std::string& aov : aovs)
            images[aov] = readBuffer(_engine->GetAovRenderBuffer(TfToken(aov)), aov);
        const double readbackMs = bench::msSince(readStart);
        const auto writeStart = std::chrono::steady_clock::now();
        if (!_options.noOutput)
            for (const Product& product : pass.products)
                write(pass, product, images, filePath(product.path, frame, several), x0, y0, seconds);
        if (!_report->on())
            return;

        const VtDictionary stats = _engine->GetRenderStats();
        bench::Object render;
        render.add("camera", pass.camera.GetString());
        render.add("frame", frame);
        render.raw("resolution", TfStringPrintf("[%d,%d]", size[0], size[1]));
        render.add("backend", VtDictionaryGet<std::string>(stats, "backend", VtDefault = std::string()));
        render.add("samples", int64_t(VtDictionaryGet<int>(stats, "samples", VtDefault = 0)));
        render.add("pixels", VtDictionaryGet<int64_t>(stats, "pixels", VtDefault = int64_t(0)));
        render.add("activePixels", VtDictionaryGet<int64_t>(stats, "activePixels", VtDefault = int64_t(0)));
        render.add("geometryBytes", VtDictionaryGet<int64_t>(stats, "geometryBytes", VtDefault = int64_t(0)));
        render.add("aovs", int64_t(aovs.size()));
        // The first call's share that is not samples: Hydra's sync, then the scene and the device.
        render.add("firstCallMs", firstCallMs);
        render.add("sceneUpdateMs", sceneUpdateMs);
        render.add("deviceUpdateMs", deviceUpdateMs);
        render.add("renderMs", seconds * 1000.0);
        render.add("samplingMs", 1000.0 * VtDictionaryGet<double>(stats, "totalClockTime", VtDefault = 0.0));
        render.add("denoiseMs", VtDictionaryGet<double>(stats, "denoiseMs", VtDefault = 0.0));
        render.add("readbackMs", readbackMs);
        render.add("writeMs", bench::msSince(writeStart));
        render.raw("calls", calls + "]");
        const auto measured = stats.find("bench");
        render.raw("bench", measured == stats.end() ? "null" : bench::json(measured->second));
        _report->renders.push_back(render.done());
    }

private:
    std::map<std::string, VtValue> knownSettings() const
    {
        std::map<std::string, VtValue> known;
        for (const UsdImagingGLRendererSetting& setting : _engine->GetRendererSettingsList())
            known[setting.key.GetString()] = setting.defValue;
        return known;
    }

    // Settings from the command line, and products' own, go over the prim's, on the session layer, as its values
    // are what the renderer follows; without a prim the renderer takes them itself.
    void set(const std::string& name, const VtValue& value)
    {
        _engine->SetRendererSetting(TfToken(name), value);
        if (const UsdPrim prim = _settings.IsEmpty() ? UsdPrim() : _stage->GetPrimAtPath(_settings))
        {
            const UsdEditContext session(_stage, _stage->GetSessionLayer());
            prim.CreateAttribute(TfToken(name), SdfSchema::GetInstance().FindType(value)).Set(value);
        }
    }

    void applySettings()
    {
        const std::map<std::string, VtValue> known = knownSettings();
        for (const auto& [name, text] : _options.set)
        {
            const auto found = known.find(name);
            if (found == known.end())
                fail("there is no setting " + name);
            const VtValue& like = found->second;
            VtValue value;
            char* end = nullptr;
            if (like.IsHolding<bool>())
            {
                if (text != "0" && text != "1" && text != "true" && text != "false")
                    fail(name + " is true or false, not " + text);
                value = VtValue(text == "1" || text == "true");
            }
            else if (like.IsHolding<int>())
                value = VtValue(int(std::strtol(text.c_str(), &end, 10)));
            else if (like.IsHolding<float>())
                value = VtValue(std::strtof(text.c_str(), &end));
            else
                value = VtValue(text);
            if (end && (*end != '\0' || end == text.c_str()))
                fail(name + " is a number, not " + text);
            set(name, value);
        }
    }

    void progress(bool timed, double frame)
    {
#ifdef _WIN32
        static const bool terminal = _isatty(_fileno(stderr)) != 0;
#else
        static const bool terminal = isatty(fileno(stderr)) != 0;
#endif
        if (_options.quiet || !terminal)
            return;
        const VtDictionary stats = _engine->GetRenderStats();
        const std::string text = VtDictionaryGet<std::string>(stats, "progressText", VtDefault = std::string());
        const double percent = VtDictionaryGet<double>(stats, "percentDone", VtDefault = 0.0);
        std::fprintf(stderr, "\r%s%3.0f%%  %s samples ", timed ? TfStringPrintf("frame %g  ", frame).c_str() : "", percent,
                     text.c_str());
        if (_engine->IsConverged())
            std::fprintf(stderr, "\r\033[K");
        std::fflush(stderr);
    }

    void write(const Pass& pass, const Product& product, const std::map<std::string, Image>& images,
               const std::string& path, int x, int y, double seconds)
    {
        const VtDictionary stats = _engine->GetRenderStats();
        std::map<std::string, std::string> crypto;
        if (const VtValue* found = TfMapLookupPtr(stats, "aovMetadata"); found && found->IsHolding<VtDictionary>())
            for (const auto& [name, value] : found->UncheckedGet<VtDictionary>())
                crypto[name] = value.Get<std::string>();

        ucr::ExrImage exr;
        exr.width = images.begin()->second.width;
        exr.height = images.begin()->second.height;
        exr.displayWidth = pass.resolution[0];
        exr.displayHeight = pass.resolution[1];
        exr.x = x;
        exr.y = y;
        exr.pixelAspect = pass.pixelAspect;
        exr.metadata["software"] = "usdcc Render";
        exr.metadata["ucr:samples"] = std::to_string(VtDictionaryGet<int>(stats, "samples", VtDefault = 0));
        exr.metadata["ucr:seconds"] = TfStringPrintf("%.3f", seconds);
        exr.metadata["ucr:camera"] = pass.camera.GetString();
        for (const Layer& layer : product.layers)
        {
            ucr::ExrPart part;
            part.name = layer.name;
            for (const std::string& aov : layer.aovs)
            {
                const Image& image = images.at(aov);
                const int count = std::min(layer.components, int(image.components));
                // The image has the plain channels every reader shows first.
                const std::string prefix = layer.crypto ? aov + "." : aov == "color" ? "" : layer.name + ".";
                for (int c = 0; c < count; ++c)
                    part.channels.push_back({prefix + (count == 1 ? "Y" : std::string(1, "RGBA"[c])),
                                             image.data.data() + c, image.components, layer.half});
            }
            if (layer.crypto)
                for (const auto& [name, value] : crypto)
                    if (value == layer.name && TfStringEndsWith(name, "/name"))
                    {
                        const std::string prefix = name.substr(0, name.size() - 4);
                        for (const auto& [key, text] : crypto)
                            if (TfStringStartsWith(key, prefix))
                            {
                                part.metadata[key] = text;
                                // Some readers look at the first part alone.
                                exr.metadata[key] = text;
                            }
                    }
            exr.parts.push_back(std::move(part));
        }
        const std::filesystem::path folder = std::filesystem::path(path).parent_path();
        std::error_code ignored;
        if (!folder.empty())
            std::filesystem::create_directories(folder, ignored);
        std::string error;
        if (!ucr::writeExr(path, exr, &error))
            fail("cannot write " + path + ": " + error);
        if (!_options.quiet)
            std::printf("%s  %dx%d, %zu parts, %s samples, %.2f s\n", path.c_str(), exr.width, exr.height,
                        exr.parts.size(), exr.metadata["ucr:samples"].c_str(), seconds);
        std::fflush(stdout);
    }

    UsdStageRefPtr _stage;
    const Options& _options;
    const SdfPath _settings;
    TfTokenVector _purposes;
    bench::Report* _report;
    std::map<std::string, VtValue> _base;
    std::unique_ptr<UsdImagingGLEngine> _engine;
};

int run(int argc, char** argv)
{
    bench::Report report;
    const Options options = parse(argc, argv);
    // The renderer reads these when it first renders (src/hydra/renderPass.cpp).
    report.path = options.bench;
    if (const int profile = std::max(options.profile, report.on() ? 1 : 0))
        bench::setEnv("UCR_PROFILE", std::to_string(profile));
    if (!options.ablate.empty())
        bench::setEnv("UCR_BENCH_ABLATE", std::to_string(bench::parseAblate(options.ablate)));
    if (!options.features.empty())
    {
        uint32_t on = 0, off = 0;
        bench::parseFeatures(options.features, on, off);
        bench::setEnv("UCR_BENCH_FEATURES_ON", std::to_string(on));
        bench::setEnv("UCR_BENCH_FEATURES_OFF", std::to_string(off));
    }
    if (options.countPaths)
        bench::setEnv("UCR_BENCH_COUNT", "1");
    if (!options.gpuTrace.empty())
    {
        bench::setEnv("UCR_GPU_TRACE", options.gpuTrace);
        bench::setEnv("MTL_CAPTURE_ENABLED", "1");  // Metal looks when its first device is made
        if (options.gpuTraceSample >= 0)
            bench::setEnv("UCR_GPU_TRACE_SAMPLE", std::to_string(options.gpuTraceSample));
    }
    {
        bench::Object said;
        said.add("ablate", options.ablate);
        said.add("features", options.features);
        said.add("profile", int64_t(std::max(options.profile, report.on() ? 1 : 0)));
        said.add("countPaths", int64_t(options.countPaths));
        bench::Object set;
        for (const auto& [name, text] : options.set)
            set.add(name, text);
        said.raw("set", set.done());
        report.options = said.done();
        report.stage = options.stage;
    }
    findPlugin(argv[0]);
    const auto openStart = std::chrono::steady_clock::now();
    const UsdStageRefPtr stage = UsdStage::Open(options.stage);
    if (!stage)
        fail("cannot open " + options.stage);
    report.openStageMs = bench::msSince(openStart);

    if (!options.settings.IsEmpty() && !UsdRenderSettings(stage->GetPrimAtPath(options.settings)))
        fail("there is no RenderSettings prim " + options.settings.GetString());
    SdfPath stageSettings;
    if (const UsdRenderSettings own = UsdRenderSettings::GetStageRenderSettings(stage))
        stageSettings = own.GetPath();

    const auto passesStart = std::chrono::steady_clock::now();
    // One job for each render pass, or one without. All are read before the first is rendered.
    struct Job
    {
        SdfPath renderPass, settings;
        TfTokenVector purposes;
        std::vector<Pass> passes;
    };
    std::vector<RenderPass> renderPasses = chosenPasses(stage, options);
    if (renderPasses.empty())
        renderPasses.emplace_back();
    std::vector<Job> jobs;
    std::set<std::string> files;
    for (const RenderPass& renderPass : renderPasses)
    {
        Job job;
        job.renderPass = renderPass.path;
        if (!renderPass.settings.IsEmpty() && !UsdRenderSettings(stage->GetPrimAtPath(renderPass.settings)))
            fail("the renderSource of " + renderPass.path.GetString() + " is not a RenderSettings prim: " +
                 renderPass.settings.GetString());
        job.settings = !options.settings.IsEmpty()     ? options.settings
                       : !renderPass.settings.IsEmpty() ? renderPass.settings
                                                        : stageSettings;
        job.passes = readPasses(stage, options, job.settings, job.renderPass, &job.purposes);
        if (job.passes.empty())
            fail("none of the products has an AOV to render");
        for (const Pass& pass : job.passes)
            for (const Product& product : pass.products)
                if (!files.insert(product.path).second)
                    fail("two render passes write " + product.path);
        jobs.push_back(std::move(job));
    }
    report.readPassesMs = bench::msSince(passesStart);
    if (options.list)
    {
        for (const Job& job : jobs)
        {
            if (!job.renderPass.IsEmpty())
                std::printf("pass %s\n", job.renderPass.GetText());
            for (const Pass& pass : job.passes)
                for (const Product& product : pass.products)
                {
                    std::printf("%s  %s  %dx%d\n", product.path.c_str(), pass.camera.GetText(), pass.resolution[0],
                                pass.resolution[1]);
                    for (const Layer& layer : product.layers)
                        std::printf("  %s: %s\n", layer.name.c_str(), TfStringJoin(layer.aovs, " ").c_str());
                }
        }
        if (options.passes.empty() && !options.allPasses)
            for (const RenderPass& pass : readRenderPasses(stage))
            {
                std::printf("pass %s\n", pass.path.GetText());
                const auto line = [](const char* what, const std::string& value) {
                    if (!value.empty())
                        std::printf("  %s: %s\n", what, value.c_str());
                };
                std::vector<std::string> inputs;
                for (const SdfPath& input : pass.inputs)
                    inputs.push_back(input.GetString());
                line("type", pass.type);
                line("settings", pass.settings.GetString());
                line("renderer", pass.renderer);
                line("inputs", TfStringJoin(inputs, " "));
                line("file", pass.file);
                line("command", TfStringJoin(pass.command, " "));
            }
        return 0;
    }

    std::vector<double> frames = options.frames;
    // Without frames, the stage's first, if it has any; else what it is without time.
    const bool timed = !frames.empty() || stage->HasAuthoredTimeCodeRange();
    if (frames.empty())
        frames.push_back(timed ? stage->GetStartTimeCode() : 0.0);
    for (const Job& job : jobs)
    {
        // Each render pass has an engine of its own; the report has the sum.
        const auto engineStart = std::chrono::steady_clock::now();
        Renderer renderer(stage, options, job.settings, job.renderPass, job.purposes, &report);
        renderer.prepare(job.passes);
        report.engineMs += bench::msSince(engineStart);
        for (const double frame : frames)
            for (const Pass& pass : job.passes)
                renderer.render(pass, frame, timed, frames.size() > 1);
    }
    report.write();
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    // UsdSkelImaging takes the authored normals of a skinned mesh away and skins them only where this
    // is set, which it is not by default: a polygon mesh then shades flat. It reads it once, so it is
    // said first of all. A value the user set stays (ArchSetEnv's own switch for that sets nothing
    // on Windows).
    if (!ArchHasEnv("USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS"))
        ArchSetEnv("USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS", "1", true);
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "ucr: %s\n", error.what());
        return 1;
    }
}
