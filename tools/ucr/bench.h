// ucr --bench: what a render's time went to, as a JSON file for tools/bench (docs/BENCHMARKS.md).
// The renderer itself measures the samples (UCR_PROFILE and the other variables set here, read
// by src/hydra/renderPass.cpp); this adds what happens around them.
#pragma once

#include "kernel/material/material_types.h"
#include "kernel/util/bench.h"

#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bench {

PXR_NAMESPACE_USING_DIRECTIVE

using Clock = std::chrono::steady_clock;

inline double msSince(Clock::time_point from)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
}

struct AblateName
{
    const char* name;
    uint32_t bit;
};
inline const AblateName kAblations[] = {
    {"primaryOnly", UCR_ABLATE_PRIMARY_ONLY},       {"noMaterialCode", UCR_ABLATE_NO_MATERIAL_CODE},
    {"noTextures", UCR_ABLATE_NO_TEXTURES},         {"noNee", UCR_ABLATE_NO_NEE},
    {"noShadowRays", UCR_ABLATE_NO_SHADOW_RAYS},    {"lambert", UCR_ABLATE_LAMBERT},
    {"hashSampler", UCR_ABLATE_HASH_SAMPLER},
    {"twicePrepare", UCR_TWICE_PREPARE},            {"twiceEval", UCR_TWICE_EVAL},
    {"twicePdf", UCR_TWICE_PDF},                    {"twiceSample", UCR_TWICE_SAMPLE},
    {"twiceTrace", UCR_TWICE_TRACE},                {"twiceSurface", UCR_TWICE_SURFACE},
    {"idle", UCR_TWICE_IDLE},                       {"gatherSurvivors", UCR_BENCH_SURVIVORS},
};
inline const AblateName kMaterialFeatures[] = {
    {"coatFuzz", UCR_FEATURE_COAT_FUZZ},
    {"dispersion", UCR_FEATURE_DISPERSION},
    {"translucency", UCR_FEATURE_TRANSLUCENCY},
    {"metallic", UCR_FEATURE_METALLIC},
};

// "+coatFuzz,-metallic" as the UCR_FEATURE_* bits to compile the kernel with (on) and without (off).
inline void parseFeatures(const std::string& names, uint32_t& on, uint32_t& off)
{
    on = off = 0;
    for (const std::string& name : TfStringSplit(names, ","))
    {
        bool found = false;
        for (const AblateName& known : kMaterialFeatures)
            if (name.size() > 1 && (name[0] == '+' || name[0] == '-') && name.substr(1) == known.name)
            {
                (name[0] == '+' ? on : off) |= known.bit;
                found = true;
            }
        if (!found)
            throw std::runtime_error("--features takes coatFuzz, dispersion, translucency, metallic, each after + or -; not " +
                                     name);
    }
}

// "noNee,lambert" as UCR_ABLATE_* bits.
inline uint32_t parseAblate(const std::string& names)
{
    uint32_t bits = 0;
    for (const std::string& name : TfStringSplit(names, ","))
    {
        bool found = false;
        for (const AblateName& known : kAblations)
            if (name == known.name)
            {
                bits |= known.bit;
                found = true;
            }
        if (!found)
        {
            std::string all;
            for (const AblateName& known : kAblations)
                all += std::string(all.empty() ? "" : ", ") + known.name;
            throw std::runtime_error("--ablate takes " + all + "; not " + name);
        }
    }
    return bits;
}

inline void setEnv(const char* name, const std::string& value)
{
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

inline std::string quoted(const std::string& text)
{
    std::string out = "\"";
    for (const char c : text)
        if (c == '"' || c == '\\')
            out += std::string("\\") + c;
        else if (static_cast<unsigned char>(c) < 0x20)
            out += TfStringPrintf("\\u%04x", unsigned(c));
        else
            out += c;
    return out + "\"";
}

inline std::string number(double value)
{
    return std::isfinite(value) ? TfStringPrintf("%.6g", value) : "null";
}

template <typename T, typename Format>
std::string list(const VtArray<T>& values, Format format)
{
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i)
        out += (i ? "," : "") + format(values[i]);
    return out + "]";
}

// The values the render stats have.
inline std::string json(const VtValue& value)
{
    if (value.IsHolding<VtDictionary>())
    {
        std::string out = "{";
        for (const auto& [key, item] : value.UncheckedGet<VtDictionary>())
            out += std::string(out.size() > 1 ? "," : "") + quoted(key) + ":" + json(item);
        return out + "}";
    }
    if (value.IsHolding<VtDoubleArray>())
        return list(value.UncheckedGet<VtDoubleArray>(), [](double v) { return TfStringPrintf("%.4f", v); });
    if (value.IsHolding<VtInt64Array>())
        return list(value.UncheckedGet<VtInt64Array>(), [](int64_t v) { return std::to_string(v); });
    if (value.IsHolding<bool>())
        return value.UncheckedGet<bool>() ? "true" : "false";
    if (value.IsHolding<int>())
        return std::to_string(value.UncheckedGet<int>());
    if (value.IsHolding<int64_t>())
        return std::to_string(value.UncheckedGet<int64_t>());
    if (value.IsHolding<double>())
        return number(value.UncheckedGet<double>());
    if (value.IsHolding<float>())
        return number(value.UncheckedGet<float>());
    if (value.IsHolding<std::string>())
        return quoted(value.UncheckedGet<std::string>());
    return "null";
}

// A JSON object, a member at a time.
struct Object
{
    std::string text = "{";
    Object& raw(const std::string& key, const std::string& value)
    {
        text += std::string(text.size() > 1 ? "," : "") + quoted(key) + ":" + value;
        return *this;
    }
    Object& add(const std::string& key, double value) { return raw(key, number(value)); }
    Object& add(const std::string& key, int64_t value) { return raw(key, std::to_string(value)); }
    Object& add(const std::string& key, const std::string& value) { return raw(key, quoted(value)); }
    std::string done() const { return text + "}"; }
};

// The file of a process: what came before the first render, and every render.
struct Report
{
    std::string path;  // empty: no report
    Clock::time_point processStart = Clock::now();
    double openStageMs = 0.0, readPassesMs = 0.0, engineMs = 0.0;
    std::string stage, options;
    std::vector<std::string> renders;

    bool on() const { return !path.empty(); }

    void write() const
    {
        if (!on())
            return;
        Object root;
        root.add("schema", int64_t(1));
        root.add("stage", stage);
        root.raw("options", options);
        root.add("openStageMs", openStageMs);
        root.add("readPassesMs", readPassesMs);
        root.add("engineMs", engineMs);
        root.add("processMs", msSince(processStart));
        std::string all = "[";
        for (const std::string& render : renders)
            all += (all.size() > 1 ? ",\n" : "\n") + render;
        root.raw("renders", all + "\n]");
        FILE* file = std::fopen(path.c_str(), "w");
        if (!file)
            throw std::runtime_error("cannot write " + path);
        std::fputs((root.done() + "\n").c_str(), file);
        std::fclose(file);
    }
};

}  // namespace bench
