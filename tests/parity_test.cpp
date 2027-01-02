// Parity between two backends: the same scenes and features rendered with the same random numbers
// on a backend under test and on a reference, compared pixel by pixel and tile by tile.
//
//   parity_test [--test metal|optix|golden] [--ref cpu] [--goldens DIR] [--converged] [scenes]
//
// --test golden compares the reference with the images in DIR (tests/golden), rendered by the CPU
// on another machine: that links the CPU of one platform with the CPU of another. With
// UCR_WRITE_GOLDENS=1 in the environment it writes the reference's images there instead.
// --converged compares each test scene at many samples against the reference's own noise.
//
// The cases:
//  1. The test scenes (same seed: pixel agreement + image mean).
//  2. All AOVs (color, depth, normal, albedo, primId, instanceId, elementId, diffuse, specular,
//     custom LPE, Cryptomatte).
//  3. What each backend does its own way: curves and points, motion blur, depth of field,
//     textures + address modes + ACEScg working color space, fireflyReweight, adaptive sampling
//     (noiseThreshold + sampleCount), OpenVDB volumes (when built with OpenVDB), hair, mipmaps,
//     and the hazards of hardware traversal: an empty scene, rays that start inside spheres and
//     curves, the joints and ends of straight curves, deforming and moving curves and points.
//  4. Paired-tile statistical equivalence (tile-mean RMS + Welch/paired z-score) for stochastic
//     / high-variance paths alongside tight per-pixel checks for deterministic paths.
#include "viewport.h"

#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfInputFile.h>
#include <OpenEXR/ImfOutputFile.h>
#include <OpenEXR/ImfStringAttribute.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/points.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#ifdef UCR_HAS_OPENVDB
#include <openvdb/openvdb.h>
#include <pxr/usd/usdVol/openVDBAsset.h>
#include <pxr/usd/usdVol/volume.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include "platform.h"
#include <vector>

namespace {

struct Options
{
    std::string test = "metal";  // a backend, or "golden"
    std::string ref = "cpu";
    std::string goldens;         // the folder of the golden images
    bool writeGoldens = false;   // UCR_WRITE_GOLDENS: the reference's images go there
    bool converged = false;
    std::string report;          // UCR_PARITY_REPORT: a folder for images and a page of the checks
};
Options gOptions;

bool fromGoldens()
{
    return gOptions.test == "golden";
}

std::vector<std::string> gTempFiles;

std::string tempPath(const std::string& name)
{
    const std::string p =
        (std::filesystem::temp_directory_path() / ("ucr_cpu_parity_" + std::to_string(ucrProcessId()) + "_" + name)).string();
    gTempFiles.push_back(p);
    return p;
}

void cleanupTempFiles()
{
    for (const std::string& p : gTempFiles)
        std::filesystem::remove(p);
}

struct Stats
{
    double relMean = 0.0;      // |meanA - meanB| / max(|meanA|, |meanB|, 1e-6)
    double apart = 0.0;        // share of pixels differing by > 5%
    double tileRelRms = 0.0;   // RMS of 16x16 tile-mean diffs relative to mean signal
    double pairedZ = 0.0;      // |mean(d_t)| / SE(d_t) across active 16x16 tiles
    double absMeanDiff = 0.0;  // |meanA - meanB|
    double meanA = 0.0;
    double meanB = 0.0;
};

Stats compareColor(const Image& a, const Image& b, int channels = 3)
{
    Stats s;
    const size_t pixels = a.size() / 4;
    double sumA = 0.0, sumB = 0.0;
    size_t off = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        bool apart = false;
        for (int c = 0; c < channels; ++c)
        {
            const double x = a[p * 4 + size_t(c)], y = b[p * 4 + size_t(c)];
            sumA += x;
            sumB += y;
            apart = apart || !(std::abs(x - y) <= 0.05 * std::max({std::abs(x), std::abs(y), 0.02}));
        }
        off += apart ? 1 : 0;
    }
    const double denom = double(pixels) * double(channels);
    s.meanA = sumA / denom;
    s.meanB = sumB / denom;
    s.absMeanDiff = std::abs(s.meanA - s.meanB);
    s.relMean = s.absMeanDiff / std::max({std::abs(s.meanA), std::abs(s.meanB), 1e-6});
    s.apart = double(off) / double(pixels);

    // 16x16 tile statistical analysis (paired tile mean differences across the frame).
    constexpr int kTile = 16;
    const int tilesX = kSize / kTile, tilesY = kSize / kTile;
    std::vector<double> diffs;
    diffs.reserve(size_t(tilesX * tilesY));
    double tileSq = 0.0;
    for (int ty = 0; ty < tilesY; ++ty)
        for (int tx = 0; tx < tilesX; ++tx)
        {
            double ta = 0.0, tb = 0.0;
            for (int y = ty * kTile; y < (ty + 1) * kTile; ++y)
                for (int x = tx * kTile; x < (tx + 1) * kTile; ++x)
                {
                    const size_t p = size_t(y * kSize + x);
                    for (int c = 0; c < channels; ++c)
                    {
                        ta += a[p * 4 + size_t(c)];
                        tb += b[p * 4 + size_t(c)];
                    }
                }
            const double n = double(kTile * kTile * channels);
            const double d = (ta - tb) / n;
            diffs.push_back(d);
            tileSq += d * d;
        }
    const double tileRms = std::sqrt(tileSq / double(diffs.size()));
    const double signal = std::max({std::abs(s.meanA), std::abs(s.meanB), 0.05});
    s.tileRelRms = tileRms / signal;

    double dMean = 0.0;
    for (double d : diffs)
        dMean += d;
    dMean /= double(diffs.size());
    double var = 0.0;
    for (double d : diffs)
        var += (d - dMean) * (d - dMean);
    var /= std::max(1.0, double(diffs.size() - 1));
    const double se = std::sqrt(var / double(diffs.size()));
    s.pairedZ = se > 1e-9 ? std::abs(dMean) / se : 0.0;
    return s;
}

void checkStatParity(const std::string& label, const Image& test, const Image& ref,
                     double maxRelMean, double maxTileRelRms, double maxPairedZ = 4.0)
{
    const Stats s = compareColor(test, ref, 3);
    char text[220];
    std::snprintf(text, sizeof(text),
                  "%s: relMean=%.2f%% tileRelRms=%.2f%% pairedZ=%.2f apart=%.2f%%",
                  label.c_str(), s.relMean * 100.0, s.tileRelRms * 100.0, s.pairedZ, s.apart * 100.0);
    // If the absolute difference is below 1e-3, tiny zero-variance SE should not trip pairedZ.
    const bool zOk = s.absMeanDiff < 1e-3 || s.pairedZ < maxPairedZ;
    check(s.relMean < maxRelMean && s.tileRelRms < maxTileRelRms && zOk, text);
}

void checkIdParity(const std::string& label, const Image& test, const Image& ref, double maxMismatch = 0.005)
{
    const size_t pixels = test.size() / 4;
    size_t diff = 0;
    for (size_t p = 0; p < pixels; ++p)
        if (std::lround(test[p * 4]) != std::lround(ref[p * 4]))
            ++diff;
    const double ratio = double(diff) / double(pixels);
    char text[160];
    std::snprintf(text, sizeof(text), "%s: %.3f%% id pixels differ", label.c_str(), ratio * 100.0);
    check(ratio < maxMismatch, text);
}

void checkDepthParity(const std::string& label, const Image& test, const Image& ref)
{
    const size_t pixels = test.size() / 4;
    double absSum = 0.0;
    size_t distant = 0;
    for (size_t p = 0; p < pixels; ++p)
    {
        const double d = std::abs(double(test[p * 4]) - double(ref[p * 4]));
        absSum += d;
        if (d > 1e-2)
            ++distant;
    }
    const double meanAbs = absSum / double(pixels);
    const double farRatio = double(distant) / double(pixels);
    char text[160];
    std::snprintf(text, sizeof(text), "%s: meanAbs=%.5f, %.3f%% > 0.01", label.c_str(), meanAbs, farRatio * 100.0);
    check(meanAbs < 2e-3 && farRatio < 0.01, text);
}

void checkCryptoParity(const std::string& label, const Image& test, const Image& ref)
{
    const size_t pixels = test.size() / 4;
    size_t covered = 0, idMismatch = 0;
    double covSumM = 0.0, covSumC = 0.0;
    for (size_t p = 0; p < pixels; ++p)
    {
        const float covM = test[p * 4 + 1], covC = ref[p * 4 + 1];
        covSumM += covM;
        covSumC += covC;
        if (covM > 0.5f && covC > 0.5f)
        {
            ++covered;
            uint32_t idM = 0, idC = 0;
            std::memcpy(&idM, &test[p * 4 + 0], 4);
            std::memcpy(&idC, &ref[p * 4 + 0], 4);
            if (idM != idC)
                ++idMismatch;
        }
    }
    const double mismatch = covered > 0 ? double(idMismatch) / double(covered) : 1.0;
    const double covRel = std::abs(covSumM - covSumC) / std::max({covSumM, covSumC, 1e-6});
    char text[180];
    std::snprintf(text, sizeof(text), "%s: %.3f%% rank0 id mismatch (covered=%zu), covRel=%.3f%%",
                  label.c_str(), mismatch * 100.0, covered, covRel * 100.0);
    check(covered > 100 && mismatch < 0.01 && covRel < 0.01, text);
}

using RenderSetup = std::function<void(Viewport&)>;
using StageBuilder = std::function<UsdStageRefPtr()>;
using Images = std::map<std::string, Image>;

// AOVs whose values are exact: ids, depth, positions, sample counts. The others are kept as halfs,
// which round far less than the tests allow.
bool keepsFloats(const std::string& aov)
{
    return aov == "depth" || aov == "primId" || aov == "instanceId" || aov == "elementId" || aov == "Peye" ||
           aov == "sampleCount" || aov.rfind("crypto", 0) == 0;
}

std::string goldenPath(const std::string& name)
{
    return gOptions.goldens + "/" + name + ".exr";
}

void writeGolden(const std::string& name, const Images& images)
{
    const std::string path = goldenPath(name);
    try
    {
        Imf::Header header(kSize, kSize);
        // Noise packs no smaller with PIZ, which was tried.
        header.compression() = Imf::ZIP_COMPRESSION;
        header.insert("ucr:backend", Imf::StringAttribute(gOptions.ref));
        header.insert("ucr:platform", Imf::StringAttribute(ucrPlatformName()));
        Imf::FrameBuffer buffer;
        // Halfs where the tests allow for their rounding: what is exact (ids, depth) stays float.
        std::map<std::string, std::vector<Imath::half>> halfs;
        static const char* const kChannels[] = {"R", "G", "B", "A"};
        for (const auto& [aov, image] : images)
            for (int c = 0; c < 4; ++c)
            {
                // Channels the AOV does not have are 0 and stay out of the file; R is always in it.
                bool used = c == 0;
                for (size_t i = size_t(c); !used && i < image.size(); i += 4)
                    used = image[i] != 0.0f;
                if (!used)
                    continue;
                const std::string channel = aov + "." + kChannels[c];
                if (keepsFloats(aov))
                {
                    header.channels().insert(channel, Imf::Channel(Imf::FLOAT));
                    buffer.insert(channel, Imf::Slice(Imf::FLOAT, const_cast<char*>(reinterpret_cast<const char*>(
                                                                      image.data() + c)),
                                                      4 * sizeof(float), 4 * sizeof(float) * kSize));
                    continue;
                }
                std::vector<Imath::half>& h = halfs[channel];
                h.resize(size_t(kSize) * kSize);
                for (size_t p = 0; p < h.size(); ++p)
                    h[p] = Imath::half(image[p * 4 + size_t(c)]);
                header.channels().insert(channel, Imf::Channel(Imf::HALF));
                buffer.insert(channel, Imf::Slice(Imf::HALF, reinterpret_cast<char*>(h.data()), sizeof(Imath::half),
                                                  sizeof(Imath::half) * kSize));
            }
        Imf::OutputFile file(path.c_str(), header);
        file.setFrameBuffer(buffer);
        file.writePixels(kSize);
        check(true, "wrote " + path);
    }
    catch (const std::exception& e)
    {
        check(false, "wrote " + path + ": " + e.what());
    }
}

// The golden images of a case, with the AOVs of the reference's.
Images readGolden(const std::string& name, const Images& like)
{
    Images images;
    const std::string path = goldenPath(name);
    if (!std::filesystem::exists(path))
    {
        check(false, "a golden image for " + name + " (" + path + "; UCR_WRITE_GOLDENS=1 makes one)");
        return like;
    }
    try
    {
        Imf::InputFile file(path.c_str());
        const Imath::Box2i window = file.header().dataWindow();
        if (window.max.x - window.min.x + 1 != kSize || window.max.y - window.min.y + 1 != kSize)
        {
            check(false, path + " is " + std::to_string(kSize) + " pixels square");
            return like;
        }
        Imf::FrameBuffer buffer;
        static const char* const kChannels[] = {"R", "G", "B", "A"};
        for (const auto& [aov, image] : like)
        {
            Image& out = images[aov];
            out.assign(image.size(), 0.0f);
            if (!file.header().channels().findChannel(aov + ".R"))
                check(false, path + " has " + aov);
            // A channel that is not in the file was 0 (writeGolden), and Imf leaves it so.
            for (int c = 0; c < 4; ++c)
            {
                const std::string channel = aov + "." + kChannels[c];
                buffer.insert(channel, Imf::Slice(Imf::FLOAT, reinterpret_cast<char*>(out.data() + c),
                                                  4 * sizeof(float), 4 * sizeof(float) * kSize));
            }
        }
        file.setFrameBuffer(buffer);
        file.readPixels(window.min.y, window.max.y);
    }
    catch (const std::exception& e)
    {
        check(false, path + " reads: " + e.what());
        return like;
    }
    return images;
}

// The report: each case's colour on both sides and their difference, and its checks.
struct ReportCase
{
    std::string name;
    double seconds[2];
    size_t firstCheck;  // in checks
};
std::vector<ReportCase> gReport;

void writePng(const std::string& path, const Image& image, float scale, bool difference, const Image* other = nullptr)
{
    std::vector<uint8_t> data(size_t(kSize) * kSize * 4);
    for (size_t p = 0; p < size_t(kSize) * kSize; ++p)
    {
        for (int c = 0; c < 3; ++c)
        {
            float v = image[p * 4 + size_t(c)];
            if (difference)
                v = std::fabs(v - (*other)[p * 4 + size_t(c)]);
            v = std::max(0.0f, v * scale);
            // sRGB
            v = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
            data[p * 4 + size_t(c)] = uint8_t(std::lround(std::min(v, 1.0f) * 255.0f));
        }
        data[p * 4 + 3] = 255;
    }
    HioImage::StorageSpec spec;
    spec.width = kSize;
    spec.height = kSize;
    spec.format = HioFormatUNorm8Vec4;
    spec.flipped = false;
    spec.data = data.data();
    HioImageSharedPtr out = HioImage::OpenForWriting(path);
    if (!out || !out->Write(spec))
        std::printf("note: could not write %s\n", path.c_str());
}

void reportCase(const std::string& name, const Images& test, const Images& ref, const double seconds[2])
{
    if (gOptions.report.empty())
        return;
    gReport.push_back({name, {seconds[0], seconds[1]}, checks.size()});
    const auto color = [](const Images& images) -> const Image* {
        const auto it = images.find("color");
        return it == images.end() ? nullptr : &it->second;
    };
    const Image* a = color(test);
    const Image* b = color(ref);
    if (!a || !b)
        return;
    const std::string base = gOptions.report + "/" + name;
    writePng(base + ".test.png", *a, 1.0f, false);
    writePng(base + ".ref.png", *b, 1.0f, false);
    writePng(base + ".diff.png", *a, 8.0f, true, b);
}

std::string escapeHtml(const std::string& text)
{
    std::string out;
    for (const char c : text)
        out += c == '<' ? std::string("&lt;") : c == '>' ? std::string("&gt;") : c == '&' ? std::string("&amp;") : std::string(1, c);
    return out;
}

void writeReport()
{
    if (gOptions.report.empty())
        return;
    const std::string test = fromGoldens() ? "golden" : gOptions.test;
    std::FILE* f = std::fopen((gOptions.report + "/index.html").c_str(), "w");
    if (!f)
        return;
    std::fprintf(f,
                 "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>%s against %s</title><style>"
                 "body{font:14px system-ui,sans-serif;margin:24px;color:#222}h1{font-size:20px}"
                 "h2{font-size:15px;margin:28px 0 6px}img{width:240px;image-rendering:pixelated;margin-right:8px}"
                 ".fail{color:#b00020;font-weight:600}.ok{color:#555}figure{display:inline-block;margin:0}"
                 "figcaption{font-size:12px;color:#666}pre{margin:6px 0;white-space:pre-wrap}</style></head><body>\n",
                 test.c_str(), gOptions.ref.c_str());
    std::fprintf(f, "<h1>%s against %s: %d of %zu checks failed</h1><p>%s</p>\n", test.c_str(), gOptions.ref.c_str(),
                 failures, checks.size(), escapeHtml(ucrPlatformName()).c_str());
    for (size_t i = 0; i < gReport.size(); ++i)
    {
        const ReportCase& c = gReport[i];
        const size_t end = i + 1 < gReport.size() ? gReport[i + 1].firstCheck : checks.size();
        bool failed = false;
        for (size_t k = c.firstCheck; k < end; ++k)
            failed = failed || !checks[k].first;
        std::fprintf(f, "<h2 class=\"%s\">%s</h2>\n", failed ? "fail" : "ok", c.name.c_str());
        std::fprintf(f,
                     "<figure><img src=\"%s.test.png\"><figcaption>%s, %.2f s</figcaption></figure>"
                     "<figure><img src=\"%s.ref.png\"><figcaption>%s, %.2f s</figcaption></figure>"
                     "<figure><img src=\"%s.diff.png\"><figcaption>difference x8</figcaption></figure>\n<pre>",
                     c.name.c_str(), test.c_str(), c.seconds[0], c.name.c_str(), gOptions.ref.c_str(), c.seconds[1],
                     c.name.c_str());
        for (size_t k = c.firstCheck; k < end; ++k)
            std::fprintf(f, "<span class=\"%s\">%s %s</span>\n", checks[k].first ? "ok" : "fail",
                         checks[k].first ? "ok  " : "FAIL", escapeHtml(checks[k].second).c_str());
        std::fprintf(f, "</pre>\n");
    }
    std::fprintf(f, "</body></html>\n");
    std::fclose(f);
    std::printf("report: %s/index.html\n", gOptions.report.c_str());
}

// A case rendered on the backend under test and on the reference: {test, reference}. From the
// golden images in place of the backend under test with --test golden.
std::pair<Images, Images> renderPair(const std::string& name, const StageBuilder& makeStage, const GfVec3d& eye,
                                     int samples, const TfTokenVector& extraAovs = {}, const RenderSetup& setup = {},
                                     UsdTimeCode time = UsdTimeCode::Default())
{
    Images out[2];
    double seconds[2] = {0.0, 0.0};
    for (int i = fromGoldens() ? 1 : 0; i < 2; ++i)
    {
        UsdStageRefPtr stage = makeStage();
        Viewport view(stage, eye, samples, extraAovs);
        view.set("ucr:backend", VtValue(i == 0 ? gOptions.test : gOptions.ref));
        if (setup)
            setup(view);
        const auto start = std::chrono::steady_clock::now();
        out[i] = view.at(0, time);
        seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    if (fromGoldens())
    {
        if (gOptions.writeGoldens)
        {
            writeGolden(name, out[1]);
            out[0] = out[1];
        }
        else
            out[0] = readGolden(name, out[1]);
        std::printf("%s: %s %.2f s\n", name.c_str(), gOptions.ref.c_str(), seconds[1]);
    }
    else
        std::printf("%s: %s %.2f s, %s %.2f s\n", name.c_str(), gOptions.test.c_str(), seconds[0],
                    gOptions.ref.c_str(), seconds[1]);
    reportCase(name, out[0], out[1], seconds);
    return {std::move(out[0]), std::move(out[1])};
}

StageBuilder openScene(const std::string& file)
{
    return [file] {
        UsdStageRefPtr stage = UsdStage::Open(file);
        stage->SetEditTarget(stage->GetSessionLayer());
        return stage;
    };
}

// ================================================================================================
// 1. Existing USD scene parity (with paired-tile stats on path guiding)
// ================================================================================================
void testSceneParity(const std::string& scenes)
{
    struct Case
    {
        const char* name;
        const char* file;
        GfVec3d eye;
        bool guiding;
    };
    const Case cases[] = {
        {"features", "m1_features.usda", {3, 2.5, 5}, false},
        {"materials", "m2_materials.usda", {0, 4, 12}, false},
        {"patterns", "m2_patterns.usda", {0, 4, 12}, false},
        {"lights", "m3_lights.usda", {0, 4, 12}, false},
        {"products", "m5_products.usda", {3, 2.5, 5}, false},
        {"closures", "m6_closures.usda", {0, 4, 12}, false},
        {"lights_and_glass", "m7_lights_and_glass.usda", {0, 4, 12}, false},
        {"guided", "guiding_room.usda", {1.5, 1, 1.5}, true},
    };
    for (const Case& c : cases)
    {
        const bool guiding = c.guiding;
        auto [test, ref] = renderPair(std::string("scene_") + c.name, openScene(scenes + "/" + c.file), c.eye, 32,
                                      {}, [guiding](Viewport& v) { v.set("ucr:pathGuiding", VtValue(guiding)); });
        const Images images[2] = {std::move(test), std::move(ref)};
        const std::string name = c.name;
        double light = 0.0;
        for (const float v : images[0].at("color"))
            light += v;
        check(light > 0.0, name + ": there is something to see");
        for (const auto& [aov, image] : images[0])
        {
            const Stats d = compareColor(image, images[1].at(aov));
            char text[200];
            std::snprintf(text, sizeof(text),
                          "%s, %s: relMean=%.2f%% apart=%.2f%% tileRelRms=%.2f%%",
                          c.name, aov.c_str(), d.relMean * 100.0, d.apart * 100.0, d.tileRelRms * 100.0);
            if (c.guiding && aov == "color")
                check(d.relMean < 0.03 && d.tileRelRms < 0.12, text);
            // The goldens may come from another platform, where the scene itself can be a rounding
            // apart (OpenUSD tessellates Sphere prims with that platform's libm), so a few paths
            // go other ways. With fewer samples (products asks for 16) each weighs more and more
            // pixels are apart, while the image is the same: the mean and the tiles say so.
            else if (fromGoldens() && aov == "color")
                check(d.relMean < 0.01 && d.tileRelRms < 0.02, text);
            else
                check(d.relMean < 0.01 && d.apart < 0.03, text);
        }
    }
}

// ================================================================================================
// 2. Full AOV parity: depth, normal, albedo, primId, instanceId, elementId, diffuse, specular,
//    custom LPE, Cryptomatte
// ================================================================================================
void testAllAovsParity(const std::string& scenes)
{
    const TfTokenVector extraAovs = {
        HdAovTokens->depth,
        HdAovTokens->primId,
        HdAovTokens->instanceId,
        TfToken("albedo"),
        TfToken("diffuseAlbedo"),
        TfToken("specularAlbedo"),
        TfToken("roughness"),
        TfToken("lpe:C<RD>L"),
        TfToken("lpe:C<RS>L"),
        TfToken("cryptoObject00"),
    };
    auto [test, ref] = renderPair("aovs", openScene(scenes + "/m5_products.usda"), GfVec3d(3, 2.5, 5), 32, extraAovs);

    checkStatParity("aovs/color", test["color"], ref["color"], 0.01, 0.03);
    checkDepthParity("aovs/depth", test["depth"], ref["depth"]);
    checkIdParity("aovs/primId", test["primId"], ref["primId"]);
    checkIdParity("aovs/instanceId", test["instanceId"], ref["instanceId"]);
    checkIdParity("aovs/elementId", test["elementId"], ref["elementId"]);
    checkStatParity("aovs/normal", test["normal"], ref["normal"], 0.015, 0.03);
    checkStatParity("aovs/albedo", test["albedo"], ref["albedo"], 0.01, 0.03);
    checkStatParity("aovs/diffuseAlbedo", test["diffuseAlbedo"], ref["diffuseAlbedo"], 0.01, 0.03);
    checkStatParity("aovs/specularAlbedo", test["specularAlbedo"], ref["specularAlbedo"], 0.01, 0.03);
    checkStatParity("aovs/roughness", test["roughness"], ref["roughness"], 0.01, 0.03);
    checkStatParity("aovs/lpe_C<RD>L", test["lpe:C<RD>L"], ref["lpe:C<RD>L"], 0.015, 0.04);
    checkStatParity("aovs/lpe_C<RS>L", test["lpe:C<RS>L"], ref["lpe:C<RS>L"], 0.03, 0.08);
    checkCryptoParity("aovs/cryptoObject00", test["cryptoObject00"], ref["cryptoObject00"]);
}

// A render pass: camera-hidden and matte prims, hidden ones and a predicate, with their AOVs. Not
// against the goldens, which have no such image.
void testRenderPassParity(const std::string& scenes)
{
    if (fromGoldens())
        return;
    const auto makeStage = [&] {
        UsdStageRefPtr stage = UsdStage::Open(scenes + "/render_passes.usda");
        stage->SetEditTarget(stage->GetSessionLayer());
        const UsdPrim pass = stage->GetPrimAtPath(SdfPath("/Render/hero"));
        UsdCollectionAPI(pass, TfToken("cameraVisibility")).CreateExcludesRel().SetTargets({SdfPath("/World/Set/Block")});
        return stage;
    };
    auto [test, ref] = renderPair("render_pass", makeStage, GfVec3d(1, 2, 5), 32,
                                  {HdAovTokens->depth, HdAovTokens->primId, TfToken("albedo"), TfToken("cryptoObject00")},
                                  [](Viewport& v) { v.pass(SdfPath("/Render/hero")); });
    checkStatParity("render_pass/color", test["color"], ref["color"], 0.01, 0.03);
    checkDepthParity("render_pass/depth", test["depth"], ref["depth"]);
    checkIdParity("render_pass/primId", test["primId"], ref["primId"]);
    checkStatParity("render_pass/normal", test["normal"], ref["normal"], 0.015, 0.03);
    checkStatParity("render_pass/albedo", test["albedo"], ref["albedo"], 0.01, 0.03);
    checkCryptoParity("render_pass/cryptoObject00", test["cryptoObject00"], ref["cryptoObject00"]);
    // The floor is matte: what it covers has no alpha and no entry in Cryptomatte, but a depth.
    size_t held = 0, wrong = 0;
    for (size_t i = 0; i < test["color"].size(); i += 4)
        if (test["color"][i + 3] == 0.0f && test["depth"][i] < 1.0f)
        {
            ++held;
            wrong += test["cryptoObject00"][i + 1] != 0.0f || test["albedo"][i] != 0.0f || test["color"][i] != 0.0f;
        }
    check(held > 500 && wrong == 0, "render_pass: matte prims have a depth, and are in no colour or Cryptomatte");
}

// ================================================================================================
// 3. Curves & points parity (Embree curves/spheres vs Metal HWRT curves/spheres)
// ================================================================================================
void testCurvesAndPointsParity()
{
    auto makeStage = [] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.4f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(2.5f);
        UsdGeomXformCommonAPI(sun).SetRotate(GfVec3f(-35.0f, 25.0f, 0.0f));

        // Cubic Bezier curve with varying width.
        UsdGeomBasisCurves c = UsdGeomBasisCurves::Define(stage, SdfPath("/Curve"));
        c.CreateTypeAttr().Set(UsdGeomTokens->cubic);
        c.CreateBasisAttr().Set(UsdGeomTokens->bezier);
        c.CreateWrapAttr().Set(UsdGeomTokens->nonperiodic);
        c.CreatePointsAttr().Set(VtVec3fArray{{-1.2f, -0.8f, 0.0f}, {-0.4f, 0.9f, 0.4f},
                                              {0.5f, -0.7f, -0.3f}, {1.2f, 0.6f, 0.1f}});
        c.CreateCurveVertexCountsAttr().Set(VtIntArray{4});
        c.CreateWidthsAttr().Set(VtFloatArray{0.18f, 0.28f, 0.22f, 0.14f});
        c.SetWidthsInterpolation(UsdGeomTokens->vertex);
        c.CreateDisplayColorAttr().Set(VtVec3fArray{{0.8f, 0.3f, 0.2f}});

        // Spheres via UsdGeomPoints.
        UsdGeomPoints pts = UsdGeomPoints::Define(stage, SdfPath("/Points"));
        pts.CreatePointsAttr().Set(VtVec3fArray{{-0.8f, 0.6f, 0.2f}, {0.8f, -0.5f, 0.2f}, {0.0f, 0.0f, -0.5f}});
        pts.CreateWidthsAttr().Set(VtFloatArray{0.45f, 0.55f, 0.6f});
        pts.CreateDisplayColorAttr().Set(VtVec3fArray{{0.2f, 0.7f, 0.4f}});
        return stage;
    };

    auto [test, ref] = renderPair("curves_points", makeStage, GfVec3d(0, 0, 6), 32, {HdAovTokens->depth, HdAovTokens->primId});
    checkStatParity("curves_points/color", test["color"], ref["color"], 0.015, 0.04);
    checkDepthParity("curves_points/depth", test["depth"], ref["depth"]);
    checkIdParity("curves_points/primId", test["primId"], ref["primId"], 0.01);
}

// ================================================================================================
// 4. Motion blur parity (Embree motion segments vs Metal primitive/instance motion)
// ================================================================================================
void testMotionBlurParity()
{
    auto makeStage = [] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        stage->SetTimeCodesPerSecond(24);
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.6f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(2.0f);

        UsdGeomCamera cam = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
        cam.CreateShutterOpenAttr().Set(-0.25);
        cam.CreateShutterCloseAttr().Set(0.5);

        UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
        quad.CreatePointsAttr().Set(VtVec3fArray{{-0.7f, -0.7f, 0}, {0.7f, -0.7f, 0}, {0.7f, 0.7f, 0}, {-0.7f, 0.7f, 0}});
        quad.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
        quad.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        quad.CreateDisplayColorAttr().Set(VtVec3fArray{{0.85f, 0.4f, 0.15f}});
        UsdGeomXformOp op = quad.AddTranslateOp();
        op.Set(GfVec3d(-0.8, 0.0, 0.0), 0.0);
        op.Set(GfVec3d(0.8, 0.2, 0.0), 2.0);
        return stage;
    };

    auto [test, ref] = renderPair("motion_blur", makeStage, GfVec3d(0, 0, 7), 64, {}, {}, UsdTimeCode(1.0));
    checkStatParity("motion_blur/color", test["color"], ref["color"], 0.02, 0.05);
}

// ================================================================================================
// 5. Depth of field parity (thin-lens aperture sampling)
// ================================================================================================
void testDofParity()
{
    auto makeStage = [] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.8f);

        UsdGeomCamera cam = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
        cam.CreateFocalLengthAttr().Set(50.0f);
        cam.CreateFStopAttr().Set(1.8f);
        cam.CreateFocusDistanceAttr().Set(5.0f);

        auto addCard = [&](const char* path, float z, float x, const GfVec3f& col) {
            UsdGeomMesh m = UsdGeomMesh::Define(stage, SdfPath(path));
            const float s = 0.45f;
            m.CreatePointsAttr().Set(VtVec3fArray{{x - s, -s, z}, {x + s, -s, z}, {x + s, s, z}, {x - s, s, z}});
            m.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
            m.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
            m.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
            m.CreateDisplayColorAttr().Set(VtVec3fArray{col});
        };
        // Camera at z=7 -> focus plane at z=2; near card at z=4 is strongly defocused.
        addCard("/InFocus", 2.0f, -0.55f, GfVec3f(0.2f, 0.7f, 0.9f));
        addCard("/OutOfFocus", 4.0f, 0.45f, GfVec3f(0.9f, 0.25f, 0.2f));
        return stage;
    };

    auto [test, ref] = renderPair("dof", makeStage, GfVec3d(0, 0, 7), 64);
    checkStatParity("dof/color", test["color"], ref["color"], 0.02, 0.05);
}

// ================================================================================================
// 6. Textures, address modes & ACEScg working color space parity (CpuTextures vs Metal texture2d)
// ================================================================================================
void testTextureAndAcesParity()
{
    const std::string png = tempPath("checker.png");
    {
        const std::vector<uint8_t> data = {
            240, 30,  20,  255,   20,  220, 40,  255,   30,  60,  235, 255,   230, 210, 30,  255,
            50,  180, 210, 255,   200, 40,  180, 255,   90,  90,  90,  255,   250, 120, 40,  255,
            10,  200, 140, 255,   180, 160, 220, 255,   220, 80,  80,  255,   60,  230, 190, 255,
            150, 50,  240, 255,   245, 245, 245, 255,   25,  110, 55,  255,   190, 130, 20,  255,
        };
        HioImage::StorageSpec spec;
        spec.width = 4;
        spec.height = 4;
        spec.format = HioFormatUNorm8Vec4;
        spec.data = const_cast<uint8_t*>(data.data());
        HioImageSharedPtr img = HioImage::OpenForWriting(png);
        check(img && img->Write(spec), "wrote texture parity png");
    }

    auto makeStage = [&] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
        quad.CreatePointsAttr().Set(VtVec3fArray{{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}});
        quad.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
        quad.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        UsdGeomPrimvarsAPI(quad)
            .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
            .Set(VtVec2fArray{{-0.6f, -0.4f}, {1.8f, -0.4f}, {1.8f, 1.7f}, {-0.6f, 1.7f}});

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
        UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
        surf.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
        surf.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
        surf.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(0.0f);
        surf.CreateInput(TfToken("emission_luminance"), SdfValueTypeNames->Float).Set(1.0f);

        UsdShadeShader tex = UsdShadeShader::Define(stage, SdfPath("/Mat/Tex"));
        tex.CreateIdAttr().Set(TfToken("ND_image_color3"));
        UsdShadeInput fIn = tex.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
        fIn.Set(SdfAssetPath(png));
        fIn.GetAttr().SetColorSpace(TfToken("srgb_texture"));
        tex.CreateInput(TfToken("uaddressmode"), SdfValueTypeNames->String).Set(std::string("mirror"));
        tex.CreateInput(TfToken("vaddressmode"), SdfValueTypeNames->String).Set(std::string("periodic"));

        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(tex.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(quad.GetPrim()).Bind(mat);
        return stage;
    };

    auto [test, ref] = renderPair("texture_acescg", makeStage, GfVec3d(0, 0, 5), 4, {}, [](Viewport& v) {
        v.set("ucr:renderingColorSpace", VtValue(std::string("lin_ap1_scene")));
    });
    const Stats s = compareColor(test["color"], ref["color"]);
    char text[180];
    std::snprintf(text, sizeof(text), "texture_acescg/color: relMean=%.3f%% apart=%.3f%% tileRelRms=%.3f%%",
                  s.relMean * 100.0, s.apart * 100.0, s.tileRelRms * 100.0);
    check(s.relMean < 0.005 && s.apart < 0.01 && s.tileRelRms < 0.01, text);
}

// ================================================================================================
// 7. Firefly re-weighting & adaptive sampling parity
// ================================================================================================
void testFireflyAndAdaptiveParity(const std::string& scenes)
{
    // 7a. fireflyReweight = true on m3_lights.usda
    {
        auto [test, ref] = renderPair(
            "firefly_reweight", openScene(scenes + "/m3_lights.usda"), GfVec3d(0, 4, 12), 32, {}, [](Viewport& v) { v.set("ucr:fireflyReweight", VtValue(true)); });
        checkStatParity("firefly_reweight/color", test["color"], ref["color"], 0.025, 0.08);
    }

    // 7b. Adaptive sampling (noiseThreshold = 0.15, minSamples = 16, maxSamples = 64)
    {
        auto [test, ref] = renderPair(
            "adaptive", openScene(scenes + "/m1_features.usda"), GfVec3d(3, 2.5, 5), 64, {TfToken("sampleCount")}, [](Viewport& v) {
                v.set("ucr:noiseThreshold", VtValue(0.15f));
                v.set("ucr:minSamples", VtValue(16));
            });
        checkStatParity("adaptive/color", test["color"], ref["color"], 0.02, 0.05);

        // Verify both backends actually stopped early and took comparable average sample counts.
        double meanM = 0.0, meanC = 0.0;
        const size_t pixels = test["sampleCount"].size() / 4;
        for (size_t p = 0; p < pixels; ++p)
        {
            meanM += test["sampleCount"][p * 4];
            meanC += ref["sampleCount"][p * 4];
        }
        meanM /= double(pixels);
        meanC /= double(pixels);
        const double relSpp = std::abs(meanM - meanC) / std::max({meanM, meanC, 1.0});
        char text[160];
        std::snprintf(text, sizeof(text), "adaptive/sampleCount: %s=%.1f %s=%.1f (rel=%.2f%%)",
                      gOptions.test.c_str(), meanM, gOptions.ref.c_str(), meanC, relSpp * 100.0);
        check(meanM < 63.5 && meanC < 63.5 && relSpp < 0.05, text);
    }
}

// ================================================================================================
// 8. Volumes parity (OpenVDB heterogeneous scattering + absorption + emission)
// ================================================================================================
#ifdef UCR_HAS_OPENVDB
void testVolumeParity()
{
    openvdb::initialize();
    const std::string vdbPath = tempPath("cube.vdb");
    {
        auto density = openvdb::FloatGrid::create(0.0f);
        density->setName("density");
        auto xform = openvdb::math::Transform::createLinearTransform(0.125);
        xform->postTranslate(openvdb::Vec3d(0.0625));
        density->setTransform(xform);
        density->fill(openvdb::CoordBBox(openvdb::Coord(-8), openvdb::Coord(7)), 1.2f);

        auto glow = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
        glow->setName("glow");
        glow->setTransform(xform->copy());
        glow->fill(openvdb::CoordBBox(openvdb::Coord(-4), openvdb::Coord(3)), openvdb::Vec3s(0.6f, 0.25f, 0.1f));

        openvdb::io::File file(vdbPath);
        file.write(openvdb::GridPtrVec{density, glow});
        file.close();
    }

    auto makeStage = [&] {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(0.2f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(3.0f);
        UsdGeomXformCommonAPI(sun).SetRotate(GfVec3f(-30.0f, 40.0f, 0.0f));

        UsdVolVolume vol = UsdVolVolume::Define(stage, SdfPath("/Vol"));
        for (const char* name : {"density", "glow"})
        {
            UsdVolOpenVDBAsset a = UsdVolOpenVDBAsset::Define(stage, SdfPath(std::string("/Vol/") + name));
            a.CreateFilePathAttr().Set(SdfAssetPath(vdbPath));
            a.CreateFieldNameAttr().Set(TfToken(name));
            vol.CreateFieldRelationship(TfToken(name), a.GetPath());
        }

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/VolMat"));
        UsdShadeShader rd = UsdShadeShader::Define(stage, SdfPath("/VolMat/Density"));
        rd.CreateIdAttr().Set(TfToken("ND_geompropvalue_float"));
        rd.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("density"));

        UsdShadeShader rg = UsdShadeShader::Define(stage, SdfPath("/VolMat/Glow"));
        rg.CreateIdAttr().Set(TfToken("ND_geompropvalue_color3"));
        rg.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("glow"));

        UsdShadeShader scat = UsdShadeShader::Define(stage, SdfPath("/VolMat/Scat"));
        scat.CreateIdAttr().Set(TfToken("ND_multiply_vector3FA"));
        scat.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.7f, 0.5f, 0.4f));
        scat.CreateInput(TfToken("in2"), SdfValueTypeNames->Float)
            .ConnectToSource(rd.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));

        UsdShadeShader absN = UsdShadeShader::Define(stage, SdfPath("/VolMat/Abs"));
        absN.CreateIdAttr().Set(TfToken("ND_multiply_vector3FA"));
        absN.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.2f, 0.35f, 0.5f));
        absN.CreateInput(TfToken("in2"), SdfValueTypeNames->Float)
            .ConnectToSource(rd.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));

        UsdShadeShader vdf = UsdShadeShader::Define(stage, SdfPath("/VolMat/Vdf"));
        vdf.CreateIdAttr().Set(TfToken("ND_anisotropic_vdf"));
        vdf.CreateInput(TfToken("scattering"), SdfValueTypeNames->Vector3f)
            .ConnectToSource(scat.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
        vdf.CreateInput(TfToken("absorption"), SdfValueTypeNames->Vector3f)
            .ConnectToSource(absN.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
        vdf.CreateInput(TfToken("anisotropy"), SdfValueTypeNames->Float).Set(0.3f);

        UsdShadeShader edf = UsdShadeShader::Define(stage, SdfPath("/VolMat/Edf"));
        edf.CreateIdAttr().Set(TfToken("ND_uniform_edf"));
        edf.CreateInput(TfToken("color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(rg.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));

        UsdShadeShader vs = UsdShadeShader::Define(stage, SdfPath("/VolMat/Volume"));
        vs.CreateIdAttr().Set(TfToken("ND_volume"));
        vs.CreateInput(TfToken("vdf"), SdfValueTypeNames->Token)
            .ConnectToSource(vdf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        vs.CreateInput(TfToken("edf"), SdfValueTypeNames->Token)
            .ConnectToSource(edf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));

        mat.CreateVolumeOutput().ConnectToSource(vs.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(vol.GetPrim()).Bind(mat);
        return stage;
    };

    auto [test, ref] = renderPair("volume", makeStage, GfVec3d(0, 0, 5), 48);
    checkStatParity("volume/color", test["color"], ref["color"], 0.025, 0.06);
}
#endif

// ================================================================================================
// 9. Chiang hair BSDF curves + trilinear mipmap parity (Metal vs CPU)
// ================================================================================================
void testChiangHairAndMipParity()
{
    // 9a. Chiang hair BSDF on curved hair strands with strong backlighting (TT glow) + key light.
    {
        auto makeStage = [] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
            dome.CreateIntensityAttr().Set(0.25f);
            UsdLuxDistantLight back = UsdLuxDistantLight::Define(stage, SdfPath("/BackLight"));
            back.CreateIntensityAttr().Set(4.0f);
            back.CreateColorAttr().Set(GfVec3f(1.0f, 0.9f, 0.75f));
            // Points from -z toward +z (behind the strands, lighting through TT).
            UsdGeomXformCommonAPI(back).SetRotate(GfVec3f(15.0f, 180.0f, 0.0f));
            UsdLuxDistantLight key = UsdLuxDistantLight::Define(stage, SdfPath("/KeyLight"));
            key.CreateIntensityAttr().Set(2.0f);
            UsdGeomXformCommonAPI(key).SetRotate(GfVec3f(-25.0f, 35.0f, 0.0f));

            UsdGeomBasisCurves hair = UsdGeomBasisCurves::Define(stage, SdfPath("/Hair"));
            hair.CreateTypeAttr().Set(UsdGeomTokens->cubic);
            hair.CreateBasisAttr().Set(UsdGeomTokens->bezier);
            VtIntArray counts;
            VtVec3fArray pts;
            VtFloatArray widths;
            for (int i = -4; i <= 4; ++i)
            {
                const float x = float(i) * 0.22f;
                const float z = float((i & 1) ? 0.08f : -0.08f);
                counts.push_back(4);
                pts.push_back(GfVec3f(x, -1.5f, z));
                pts.push_back(GfVec3f(x + 0.12f, -0.5f, z + 0.1f));
                pts.push_back(GfVec3f(x - 0.12f, 0.5f, z - 0.1f));
                pts.push_back(GfVec3f(x, 1.5f, z));
                for (int k = 0; k < 4; ++k)
                    widths.push_back(0.16f);
            }
            hair.CreateCurveVertexCountsAttr().Set(counts);
            hair.CreatePointsAttr().Set(pts);
            hair.CreateWidthsAttr().Set(widths);

            UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/HairMat"));
            UsdShadeShader mel = UsdShadeShader::Define(stage, SdfPath("/HairMat/Melanin"));
            mel.CreateIdAttr().Set(TfToken("ND_deon_hair_absorption_from_melanin"));
            mel.CreateInput(TfToken("melanin_concentration"), SdfValueTypeNames->Float).Set(0.45f);
            mel.CreateInput(TfToken("melanin_redness"), SdfValueTypeNames->Float).Set(0.55f);

            UsdShadeShader rough = UsdShadeShader::Define(stage, SdfPath("/HairMat/Rough"));
            rough.CreateIdAttr().Set(TfToken("ND_chiang_hair_roughness"));
            rough.CreateInput(TfToken("longitudinal"), SdfValueTypeNames->Float).Set(0.28f);
            rough.CreateInput(TfToken("azimuthal"), SdfValueTypeNames->Float).Set(0.35f);

            UsdShadeShader bsdf = UsdShadeShader::Define(stage, SdfPath("/HairMat/Chiang"));
            bsdf.CreateIdAttr().Set(TfToken("ND_chiang_hair_bsdf"));
            bsdf.CreateInput(TfToken("ior"), SdfValueTypeNames->Float).Set(1.55f);
            bsdf.CreateInput(TfToken("cuticle_angle"), SdfValueTypeNames->Float).Set(0.515f);
            bsdf.CreateInput(TfToken("absorption_coefficient"), SdfValueTypeNames->Vector3f)
                .ConnectToSource(mel.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
            bsdf.CreateInput(TfToken("roughness_R"), SdfValueTypeNames->Float2)
                .ConnectToSource(rough.CreateOutput(TfToken("roughness_R"), SdfValueTypeNames->Float2));
            bsdf.CreateInput(TfToken("roughness_TT"), SdfValueTypeNames->Float2)
                .ConnectToSource(rough.CreateOutput(TfToken("roughness_TT"), SdfValueTypeNames->Float2));
            bsdf.CreateInput(TfToken("roughness_TRT"), SdfValueTypeNames->Float2)
                .ConnectToSource(rough.CreateOutput(TfToken("roughness_TRT"), SdfValueTypeNames->Float2));

            UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/HairMat/Surface"));
            surf.CreateIdAttr().Set(TfToken("ND_surface"));
            surf.CreateInput(TfToken("bsdf"), SdfValueTypeNames->Token)
                .ConnectToSource(bsdf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
            mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
            UsdShadeMaterialBindingAPI::Apply(hair.GetPrim()).Bind(mat);
            return stage;
        };
        auto [test, ref] = renderPair("chiang_hair", makeStage, GfVec3d(0, 0, 4), 48);
        checkStatParity("chiang_hair/color", test["color"], ref["color"], 0.025, 0.06);
    }

    // 9b. Mipmapped tilted plane parity (Metal hardware trilinear vs CPU software trilinear).
    {
        const std::string png = tempPath("mip_tilted.png");
        {
            std::vector<uint8_t> data(16 * 16 * 4);
            for (int y = 0; y < 16; ++y)
                for (int x = 0; x < 16; ++x)
                {
                    const bool odd = ((x + y) & 1) != 0;
                    const size_t i = size_t(y * 16 + x) * 4;
                    data[i + 0] = odd ? 240 : 20;
                    data[i + 1] = odd ? 180 : 60;
                    data[i + 2] = odd ? 40 : 220;
                    data[i + 3] = 255;
                }
            HioImage::StorageSpec spec;
            spec.width = 16;
            spec.height = 16;
            spec.format = HioFormatUNorm8Vec4;
            spec.data = data.data();
            HioImageSharedPtr img = HioImage::OpenForWriting(png);
            check(img && img->Write(spec), "wrote mipmap parity png");
        }
        auto makeStage = [&] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            UsdGeomMesh floor = UsdGeomMesh::Define(stage, SdfPath("/Floor"));
            floor.CreatePointsAttr().Set(VtVec3fArray{{-6, -1.2f, 2}, {6, -1.2f, 2}, {6, -1.2f, -14}, {-6, -1.2f, -14}});
            floor.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
            floor.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
            floor.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
            UsdGeomPrimvarsAPI(floor)
                .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
                .Set(VtVec2fArray{{0, 0}, {1, 0}, {1, 1}, {0, 1}});

            UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
            UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
            surf.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
            surf.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
            surf.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(0.0f);
            surf.CreateInput(TfToken("emission_luminance"), SdfValueTypeNames->Float).Set(1.0f);

            UsdShadeShader tile = UsdShadeShader::Define(stage, SdfPath("/Mat/Tile"));
            tile.CreateIdAttr().Set(TfToken("ND_tiledimage_color3"));
            UsdShadeInput fIn = tile.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
            fIn.Set(SdfAssetPath(png));
            fIn.GetAttr().SetColorSpace(TfToken("srgb_texture"));
            tile.CreateInput(TfToken("uvtiling"), SdfValueTypeNames->Float2).Set(GfVec2f(16.0f, 16.0f));
            surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
                .ConnectToSource(tile.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
            mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
            UsdShadeMaterialBindingAPI::Apply(floor.GetPrim()).Bind(mat);
            return stage;
        };
        auto [test, ref] = renderPair("mipmap_tilted", makeStage, GfVec3d(0, 1.0, 5), 4);
        const Stats s = compareColor(test["color"], ref["color"]);
        char text[180];
        std::snprintf(text, sizeof(text), "mipmap_tilted/color: relMean=%.3f%% apart=%.3f%% tileRelRms=%.3f%%",
                      s.relMean * 100.0, s.apart * 100.0, s.tileRelRms * 100.0);
        check(s.relMean < 0.005 && s.apart < 0.01 && s.tileRelRms < 0.01, text);
    }
}

// ================================================================================================
// 10. Hazards of hardware traversal: where Embree, Metal and OptiX could part ways
// ================================================================================================
UsdShadeMaterial glassMaterial(const UsdStageRefPtr& stage)
{
    UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Glass"));
    UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Glass/Surf"));
    surf.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
    surf.CreateInput(TfToken("transmission_weight"), SdfValueTypeNames->Float).Set(1.0f);
    surf.CreateInput(TfToken("specular_roughness"), SdfValueTypeNames->Float).Set(0.05f);
    surf.CreateInput(TfToken("specular_ior"), SdfValueTypeNames->Float).Set(1.5f);
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
    return mat;
}

// A lit backdrop of coloured cards, for what refracts or passes through to show.
void addBackdrop(const UsdStageRefPtr& stage, float z)
{
    UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
    dome.CreateIntensityAttr().Set(0.5f);
    UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
    sun.CreateIntensityAttr().Set(2.0f);
    UsdGeomXformCommonAPI(sun).SetRotate(GfVec3f(-30.0f, 20.0f, 0.0f));
    const GfVec3f colors[] = {{0.9f, 0.2f, 0.1f}, {0.1f, 0.7f, 0.2f}, {0.1f, 0.3f, 0.9f}, {0.9f, 0.8f, 0.1f}};
    for (int i = 0; i < 4; ++i)
    {
        UsdGeomMesh m = UsdGeomMesh::Define(stage, SdfPath("/Card" + std::to_string(i)));
        const float x0 = -4.0f + 2.0f * float(i), x1 = x0 + 2.0f;
        m.CreatePointsAttr().Set(VtVec3fArray{{x0, -3, z}, {x1, -3, z}, {x1, 3, z}, {x0, 3, z}});
        m.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
        m.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        m.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        m.CreateDisplayColorAttr().Set(VtVec3fArray{colors[i]});
    }
}

void testHazards()
{
    const TfTokenVector ids = {HdAovTokens->depth, HdAovTokens->primId};

    // 10a. Nothing to hit: OptiX has no acceleration structure at all then.
    {
        auto [test, ref] = renderPair("empty", [] { return UsdStage::CreateInMemory(); }, GfVec3d(0, 0, 5), 4, ids);
        checkStatParity("empty/color", test["color"], ref["color"], 0.01, 0.03);
        checkIdParity("empty/primId", test["primId"], ref["primId"]);
    }

    // 10b. Glass points and a thick glass curve: refracted rays start inside spheres and tubes,
    // where OptiX's built-in primitives could report the far side differently from Embree's.
    {
        auto makeStage = [] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            addBackdrop(stage, -2.0f);
            UsdShadeMaterial glass = glassMaterial(stage);
            UsdGeomPoints pts = UsdGeomPoints::Define(stage, SdfPath("/Points"));
            pts.CreatePointsAttr().Set(VtVec3fArray{{-1.2f, 0.6f, 0.5f}, {1.1f, 0.7f, 0.3f}, {0.0f, -0.2f, 1.0f}});
            pts.CreateWidthsAttr().Set(VtFloatArray{1.0f, 1.3f, 1.1f});
            UsdShadeMaterialBindingAPI::Apply(pts.GetPrim()).Bind(glass);
            UsdGeomBasisCurves tube = UsdGeomBasisCurves::Define(stage, SdfPath("/Tube"));
            tube.CreateTypeAttr().Set(UsdGeomTokens->cubic);
            tube.CreateBasisAttr().Set(UsdGeomTokens->bezier);
            tube.CreatePointsAttr().Set(VtVec3fArray{{-2.0f, -1.3f, 0.2f}, {-0.7f, -0.4f, 1.2f},
                                                     {0.7f, -2.0f, 0.6f}, {2.0f, -1.1f, 0.2f}});
            tube.CreateCurveVertexCountsAttr().Set(VtIntArray{4});
            tube.CreateWidthsAttr().Set(VtFloatArray{0.7f});
            tube.SetWidthsInterpolation(UsdGeomTokens->constant);
            UsdShadeMaterialBindingAPI::Apply(tube.GetPrim()).Bind(glass);
            return stage;
        };
        auto [test, ref] = renderPair("glass_points_curves", makeStage, GfVec3d(0, 0, 6), 64, ids);
        checkStatParity("glass_points_curves/color", test["color"], ref["color"], 0.02, 0.05);
        checkDepthParity("glass_points_curves/depth", test["depth"], ref["depth"]);
        checkIdParity("glass_points_curves/primId", test["primId"], ref["primId"], 0.01);
    }

    // 10c. The camera inside a glass point: every camera ray starts inside the sphere.
    {
        auto makeStage = [] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            addBackdrop(stage, -3.0f);
            UsdGeomPoints pts = UsdGeomPoints::Define(stage, SdfPath("/Bubble"));
            pts.CreatePointsAttr().Set(VtVec3fArray{{0.0f, 0.0f, 0.0f}});
            pts.CreateWidthsAttr().Set(VtFloatArray{4.0f});
            UsdShadeMaterialBindingAPI::Apply(pts.GetPrim()).Bind(glassMaterial(stage));
            return stage;
        };
        auto [test, ref] = renderPair("inside_point", makeStage, GfVec3d(0, 0, 1), 64, ids);
        checkStatParity("inside_point/color", test["color"], ref["color"], 0.02, 0.05);
        checkDepthParity("inside_point/depth", test["depth"], ref["depth"]);
    }

    // 10d. Straight curves: the joints between segments and the ends of strands, which each
    // backend closes its own way (Embree's closed cones, Metal's and OptiX's segments).
    {
        auto makeStage = [] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            addBackdrop(stage, -2.0f);
            UsdGeomBasisCurves zig = UsdGeomBasisCurves::Define(stage, SdfPath("/Zigzag"));
            zig.CreateTypeAttr().Set(UsdGeomTokens->linear);
            zig.CreatePointsAttr().Set(VtVec3fArray{{-2.2f, -1.0f, 0.0f}, {-1.2f, 1.0f, 0.4f}, {-0.2f, -1.0f, 0.0f},
                                                    {0.8f, 1.0f, -0.4f}, {1.8f, -0.6f, 0.3f},
                                                    {-2.0f, -2.0f, 0.5f}, {2.0f, -1.6f, -0.5f}});
            zig.CreateCurveVertexCountsAttr().Set(VtIntArray{5, 2});
            zig.CreateWidthsAttr().Set(VtFloatArray{0.25f, 0.45f, 0.3f, 0.5f, 0.2f, 0.6f, 0.3f});
            zig.SetWidthsInterpolation(UsdGeomTokens->vertex);
            zig.CreateDisplayColorAttr().Set(VtVec3fArray{{0.85f, 0.85f, 0.8f}});
            return stage;
        };
        auto [test, ref] = renderPair("straight_curves", makeStage, GfVec3d(0.5, 0.8, 5), 32, ids);
        checkStatParity("straight_curves/color", test["color"], ref["color"], 0.015, 0.04);
        checkDepthParity("straight_curves/depth", test["depth"], ref["depth"]);
        checkIdParity("straight_curves/primId", test["primId"], ref["primId"], 0.01);
    }

    // 10e. Deforming and moving geometry of every kind: a mesh, points and curves whose points
    // have time samples, as motion keys in each backend's acceleration structures.
    {
        auto makeStage = [] {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            stage->SetTimeCodesPerSecond(24);
            addBackdrop(stage, -2.0f);
            UsdGeomCamera cam = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
            cam.CreateShutterOpenAttr().Set(-0.5);
            cam.CreateShutterCloseAttr().Set(0.5);
            UsdGeomMesh quad = UsdGeomMesh::Define(stage, SdfPath("/Flag"));
            quad.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
            quad.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
            quad.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
            quad.CreateDisplayColorAttr().Set(VtVec3fArray{{0.9f, 0.5f, 0.2f}});
            UsdAttribute qp = quad.CreatePointsAttr();
            qp.Set(VtVec3fArray{{-2.0f, 0.5f, 0}, {-1.0f, 0.5f, 0}, {-1.0f, 1.5f, 0}, {-2.0f, 1.5f, 0}}, 0.0);
            qp.Set(VtVec3fArray{{-2.0f, 0.5f, 0}, {-0.6f, 0.3f, 0.5f}, {-0.6f, 1.9f, 0.5f}, {-2.0f, 1.5f, 0}}, 2.0);
            UsdGeomPoints pts = UsdGeomPoints::Define(stage, SdfPath("/Balls"));
            pts.CreateWidthsAttr().Set(VtFloatArray{0.5f, 0.6f});
            pts.CreateDisplayColorAttr().Set(VtVec3fArray{{0.2f, 0.6f, 0.9f}});
            UsdAttribute pp = pts.CreatePointsAttr();
            pp.Set(VtVec3fArray{{0.2f, 1.0f, 0}, {1.4f, 0.8f, 0}}, 0.0);
            pp.Set(VtVec3fArray{{0.8f, 1.2f, 0}, {1.4f, 0.0f, 0.4f}}, 2.0);
            UsdGeomBasisCurves hair = UsdGeomBasisCurves::Define(stage, SdfPath("/Strands"));
            hair.CreateTypeAttr().Set(UsdGeomTokens->linear);
            hair.CreateCurveVertexCountsAttr().Set(VtIntArray{3, 3});
            hair.CreateWidthsAttr().Set(VtFloatArray{0.15f});
            hair.SetWidthsInterpolation(UsdGeomTokens->constant);
            hair.CreateDisplayColorAttr().Set(VtVec3fArray{{0.3f, 0.9f, 0.3f}});
            UsdAttribute hp = hair.CreatePointsAttr();
            hp.Set(VtVec3fArray{{-1.5f, -1.5f, 0}, {-1.2f, -0.8f, 0}, {-1.5f, -0.1f, 0},
                                {0.5f, -1.5f, 0}, {0.8f, -0.8f, 0}, {0.5f, -0.1f, 0}}, 0.0);
            hp.Set(VtVec3fArray{{-1.5f, -1.5f, 0}, {-0.8f, -0.9f, 0.3f}, {-0.6f, -0.3f, 0.3f},
                                {0.5f, -1.5f, 0}, {1.2f, -0.9f, 0.3f}, {1.4f, -0.3f, 0.3f}}, 2.0);
            return stage;
        };
        auto [test, ref] = renderPair("deforming", makeStage, GfVec3d(0, 0, 6), 64, {}, {}, UsdTimeCode(1.0));
        checkStatParity("deforming/color", test["color"], ref["color"], 0.02, 0.05);
    }
}

// ================================================================================================
// 11. Converged: the images must agree in what they converge to, not only sample by sample. Paths
//     part ways when rounding sends a ray another way (Metal's fast math, the guiding's training
//     order), and from there on the same random numbers no longer mean the same path. So the
//     backend under test renders with another seed than the reference, and its difference from it
//     must be no larger than the reference's own difference from itself with that other seed: a
//     bias shows as a larger one. Over 8x8 tile means, so that a few fireflies do not decide it.
// ================================================================================================
Image tileMeans(const Image& image)
{
    constexpr int kTile = 8, kTiles = kSize / kTile;
    Image out(size_t(kTiles * kTiles * 4), 0.0f);
    for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x)
            for (int c = 0; c < 3; ++c)
                out[size_t(((y / kTile) * kTiles + x / kTile) * 4 + c)] +=
                    image[size_t((y * kSize + x) * 4 + c)] / float(kTile * kTile);
    return out;
}

double relMse(const Image& a, const Image& b)
{
    double sum = 0.0;
    const size_t pixels = a.size() / 4;
    for (size_t p = 0; p < pixels; ++p)
        for (int c = 0; c < 3; ++c)
        {
            const double x = a[p * 4 + size_t(c)], r = b[p * 4 + size_t(c)];
            sum += (x - r) * (x - r) / (r * r + 0.01);
        }
    return sum / double(pixels * 3);
}

void testConverged(const std::string& scenes, int samples)
{
    struct Case
    {
        const char* name;
        const char* file;
        GfVec3d eye;
        bool guiding;
    };
    const Case cases[] = {
        {"features", "m1_features.usda", {3, 2.5, 5}, false},
        {"materials", "m2_materials.usda", {0, 4, 12}, false},
        {"lights", "m3_lights.usda", {0, 4, 12}, false},
        {"products", "m5_products.usda", {3, 2.5, 5}, false},
        {"closures", "m6_closures.usda", {0, 4, 12}, false},
        {"lights_and_glass", "m7_lights_and_glass.usda", {0, 4, 12}, false},
        {"guided", "guiding_room.usda", {1.5, 1, 1.5}, true},
    };
    for (const Case& c : cases)
    {
        auto render = [&](const std::string& backend, int seed) {
            UsdStageRefPtr stage = openScene(scenes + "/" + c.file)();
            Viewport view(stage, c.eye, samples, {});
            view.set("ucr:backend", VtValue(backend));
            view.set("ucr:pathGuiding", VtValue(c.guiding));
            view.set("ucr:seed", VtValue(seed));
            return view.at(0)["color"];
        };
        const auto start = std::chrono::steady_clock::now();
        const Image ref = tileMeans(render(gOptions.ref, 0));
        const Image other = tileMeans(render(gOptions.ref, 1));
        const Image test = tileMeans(render(gOptions.test, 1));
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double difference = relMse(test, ref), noise = relMse(other, ref), same = relMse(test, other);
        char text[260];
        std::snprintf(text, sizeof(text),
                      "converged %s, %d samples, tile relMSE to %s seed 0: %s seed 1 %.3g, %s seed 1 %.3g "
                      "(ratio %.2f; same seed %.2g, %.0f s)",
                      c.name, samples, gOptions.ref.c_str(), gOptions.test.c_str(), difference, gOptions.ref.c_str(),
                      noise, noise > 0.0 ? difference / noise : 0.0, same, seconds);
        check(difference <= 1.5 * noise + 1e-8, text);
    }
}

}  // namespace

// ================================================================================================
// Interactive frames: what each backend traces for its denoiser (kernel/integrator/interactive.h),
// before it is denoised, is the CPU's. Two frames with the camera moved between them, so that
// motion and the light samples reused from the frame before are compared too.
// ================================================================================================
Images capturedFrame(Viewport& view, const std::string& label)
{
    const VtDictionary stats = view.stats();
    const VtFloatArray floats =
        VtDictionaryGet<VtFloatArray>(stats, "interactiveCapture", VtDefault = VtFloatArray());
    const int width = VtDictionaryGet<int>(stats, "interactiveCaptureWidth", VtDefault = 0);
    const int height = VtDictionaryGet<int>(stats, "interactiveCaptureHeight", VtDefault = 0);
    const bool whole = width == kSize && height == kSize && floats.size() == size_t(kSize * kSize) * 22u;
    check(whole, label + ": the backend kept the frame at " + std::to_string(kSize) + "x" + std::to_string(kSize) +
                     " (it kept " + std::to_string(width) + "x" + std::to_string(height) + ")");
    if (!whole)
        return {};
    // Channels of the capture (UcrInteractiveCapture), up to four an image.
    const std::pair<const char*, std::pair<int, int>> layout[] = {
        {"color", {0, 4}},   {"depth", {4, 1}},      {"motion", {5, 2}},     {"normal", {7, 3}},
        {"diffuse", {10, 3}}, {"specular", {13, 3}}, {"roughness", {16, 1}}, {"hitDistance", {17, 1}},
        {"noiseFree", {18, 1}}, {"primId", {19, 1}}, {"instanceId", {20, 1}}, {"elementId", {21, 1}},
    };
    Images images;
    for (const auto& [name, at] : layout)
    {
        Image image(size_t(kSize * kSize) * 4, 0.0f);
        for (size_t p = 0; p < size_t(kSize * kSize); ++p)
            for (int c = 0; c < at.second; ++c)
                image[p * 4 + size_t(c)] = floats[p * 22u + size_t(at.first + c)];
        images[name] = std::move(image);
    }
    return images;
}

// The share of pixels where a guide is further apart than tolerance in any channel.
void checkGuideParity(const std::string& label, const Image& test, const Image& ref, double tolerance,
                      double maxApart = 0.01)
{
    size_t apart = 0;
    double sum = 0.0;
    const size_t pixels = test.size() / 4;
    for (size_t p = 0; p < pixels; ++p)
    {
        double most = 0.0;
        for (size_t c = 0; c < 4; ++c)
            most = std::max(most, std::abs(double(test[p * 4 + c]) - double(ref[p * 4 + c])));
        sum += most;
        apart += most > tolerance ? 1 : 0;
    }
    char text[200];
    std::snprintf(text, sizeof(text), "%s: meanAbs=%.5f, %.3f%% > %g", label.c_str(), sum / double(pixels),
                  100.0 * double(apart) / double(pixels), tolerance);
    check(double(apart) / double(pixels) < maxApart, text);
}

void testInteractiveParity(const std::string& scenes)
{
    struct Case
    {
        const char* name;
        const char* file;
        GfVec3d eye;
        GfVec3d moved;
    };
    const Case cases[] = {
        {"features", "m1_features.usda", {3, 2.5, 5}, {3.3, 2.4, 4.8}},
        {"materials", "m2_materials.usda", {0, 4, 12}, {0.6, 4, 11.9}},
        {"lights", "m3_lights.usda", {0, 4, 12}, {0.6, 4, 11.9}},
    };
    for (const Case& c : cases)
    {
        Images frames[2][2];  // backend, frame
        double seconds[2] = {0.0, 0.0};
        for (int i = 0; i < 2; ++i)
        {
            UsdStageRefPtr stage = openScene(scenes + "/" + c.file)();
            Viewport view(stage, c.eye, 1, {});
            const std::string backend = i == 0 ? gOptions.test : gOptions.ref;
            view.set("ucr:backend", VtValue(backend));
            view.set("ucr:interactiveCapture", VtValue(true));
            view.set("ucr:interactivePixelSize", VtValue(1));
            const auto start = std::chrono::steady_clock::now();
            view.at(0);
            frames[i][0] = capturedFrame(view, std::string("interactive_") + c.name + " on " + backend);
            view.look(c.moved);
            view.at(0);
            frames[i][1] = capturedFrame(view, std::string("interactive_") + c.name + " moved, on " + backend);
            seconds[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        std::printf("interactive_%s: %s %.2f s, %s %.2f s\n", c.name, gOptions.test.c_str(), seconds[0],
                    gOptions.ref.c_str(), seconds[1]);
        for (int f = 0; f < 2; ++f)
        {
            const Images& test = frames[0][f];
            const Images& ref = frames[1][f];
            if (test.empty() || ref.empty())
                continue;
            const std::string name = std::string("interactive_") + c.name + (f ? "_moved" : "");
            reportCase(name, test, ref, seconds);
            // Something to compare: light, and after the camera moved, motion.
            double light = 0.0, motion = 0.0;
            for (size_t p = 0; p < size_t(kSize * kSize); ++p)
            {
                light += ref.at("color")[p * 4] + ref.at("color")[p * 4 + 1] + ref.at("color")[p * 4 + 2];
                motion += std::hypot(ref.at("motion")[p * 4], ref.at("motion")[p * 4 + 1]);
            }
            motion /= double(kSize * kSize);
            check(light > 0.0, name + ": there is something to see");
            if (f == 1)
                check(motion > 0.5, name + ": the camera moved by " + std::to_string(motion) + " pixels on average");
            const Stats d = compareColor(test.at("color"), ref.at("color"));
            char text[200];
            std::snprintf(text, sizeof(text), "%s/color: relMean=%.2f%% tileRelRms=%.2f%% apart=%.2f%%",
                          name.c_str(), d.relMean * 100.0, d.tileRelRms * 100.0, d.apart * 100.0);
            check(d.relMean < 0.01 && d.apart < 0.03, text);
            checkDepthParity(name + "/depth", test.at("depth"), ref.at("depth"));
            checkIdParity(name + "/primId", test.at("primId"), ref.at("primId"));
            checkIdParity(name + "/instanceId", test.at("instanceId"), ref.at("instanceId"));
            for (const char* guide : {"normal", "diffuse", "specular", "roughness", "noiseFree"})
                checkGuideParity(name + "/" + guide, test.at(guide), ref.at(guide), 0.01);
            checkGuideParity(name + "/motion", test.at("motion"), ref.at("motion"), 0.01);
            checkGuideParity(name + "/hitDistance", test.at("hitDistance"), ref.at("hitDistance"), 0.01, 0.02);
        }
    }
}

int main(int argc, char** argv)
{
    std::string scenes = "tests/scenes";
    int convergedSamples = 256;
    bool interactiveOnly = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--test" && hasValue)
            gOptions.test = argv[++i];
        else if (arg == "--ref" && hasValue)
            gOptions.ref = argv[++i];
        else if (arg == "--goldens" && hasValue)
            gOptions.goldens = argv[++i];
        else if (arg == "--converged")
            gOptions.converged = true;
        else if (arg == "--interactive")
            interactiveOnly = true;
        else if (arg == "--samples" && hasValue)
            convergedSamples = std::atoi(argv[++i]);
        else if (!arg.empty() && arg[0] != '-')
            scenes = arg;
        else
        {
            std::fprintf(stderr,
                         "usage: parity_test [--test metal|optix|golden] [--ref cpu] [--goldens DIR] "
                         "[--converged [--samples N] | --interactive] [scenes]\n");
            return 2;
        }
    }
    const char* write = std::getenv("UCR_WRITE_GOLDENS");
    gOptions.writeGoldens = write && std::string(write) == "1";
    if (fromGoldens() && gOptions.goldens.empty())
    {
        std::fprintf(stderr, "parity_test: --test golden needs --goldens DIR\n");
        return 2;
    }
    if (gOptions.writeGoldens)
        std::filesystem::create_directories(gOptions.goldens);
    if (const char* report = std::getenv("UCR_PARITY_REPORT"); report && *report)
    {
        gOptions.report = report;
        std::filesystem::create_directories(gOptions.report);
    }
    std::printf("parity: %s against %s (%s)\n", fromGoldens() ? ("goldens in " + gOptions.goldens).c_str()
                                                             : gOptions.test.c_str(),
                gOptions.ref.c_str(), ucrPlatformName().c_str());

    if (gOptions.converged)
    {
        if (fromGoldens())
        {
            std::fprintf(stderr, "parity_test: --converged renders both backends; it has no goldens\n");
            return 2;
        }
        testConverged(scenes, convergedSamples);
        return failures == 0 ? 0 : 1;
    }
    if (interactiveOnly)
    {
        if (!fromGoldens())
            testInteractiveParity(scenes);
        writeReport();
        return failures == 0 ? 0 : 1;
    }
    testSceneParity(scenes);
    testAllAovsParity(scenes);
    testRenderPassParity(scenes);
    testCurvesAndPointsParity();
    testMotionBlurParity();
    testDofParity();
    testTextureAndAcesParity();
    testFireflyAndAdaptiveParity(scenes);
#ifdef UCR_HAS_OPENVDB
    testVolumeParity();
#endif
    testChiangHairAndMipParity();
    testHazards();
    // The goldens are of the film alone.
    if (!fromGoldens())
        testInteractiveParity(scenes);
    writeReport();
    cleanupTempFiles();
    return failures == 0 ? 0 : 1;
}
