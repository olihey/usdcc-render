// The cases of the material oracle: for a MaterialX nodedef, well-conditioned input values and a
// network that leads one of its outputs to the surface's slots. Shared by the tests that run the
// material programs on a GPU beside the CPU (material_oracle_test.mm on Metal, cuda_parity_test.cpp
// on CUDA), so both check the same cases.
#pragma once

#include "kernel/material/material_eval.h"
#include "material/compiler.h"

#include <MaterialXCore/Document.h>

#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace mx = MaterialX;

struct Float4
{
    float x, y, z, w;
};

struct Resources final : ucr::MaterialResources
{
    uint32_t textureId(const std::string&, const std::string&) override { return 0; }
    uint32_t primvarId(const std::string& name) override
    {
        auto it = ids.find(name);
        if (it != ids.end())
            return it->second;
        const uint32_t id = uint32_t(ids.size());
        ids[name] = id;
        names.push_back(name);
        return id;
    }
    std::map<std::string, uint32_t> ids;
    std::vector<std::string> names;
};

inline int typeWidth(const std::string& type)
{
    if (type == "float" || type == "integer" || type == "boolean")
        return 1;
    if (type == "vector2")
        return 2;
    if (type == "vector3" || type == "color3")
        return 3;
    if (type == "vector4" || type == "color4")
        return 4;
    return 0;
}

inline std::string geomPropNodeDefForType(const std::string& type)
{
    if (type == "float" || type == "integer" || type == "boolean" || type == "vector2" ||
        type == "vector3" || type == "vector4" || type == "color3" || type == "color4")
        return "ND_geompropvalue_" + type;
    return "";
}

inline std::string formatFloat(float v)
{
    std::ostringstream oss;
    oss << std::setprecision(9) << v;
    return oss.str();
}

inline std::string formatValueString(const std::string& type, const std::vector<float>& vals)
{
    if (type == "boolean")
        return (!vals.empty() && vals[0] != 0.0f) ? "true" : "false";
    if (type == "integer")
        return std::to_string(vals.empty() ? 0 : int(std::lround(vals[0])));
    const int w = typeWidth(type);
    std::ostringstream oss;
    oss << std::setprecision(9);
    for (int k = 0; k < w; ++k)
    {
        if (k) oss << ", ";
        oss << (k < int(vals.size()) ? vals[k] : 0.0f);
    }
    return oss.str();
}

struct InputSpec
{
    std::string type;
    bool isString = false;
    bool isMatrix = false;
    std::vector<float> floats;
    std::string str;
};

// Choose deterministic, well-conditioned non-trivial values for a NodeDef's inputs so every
// node is exercised away from degenerate defaults (0, 1, lattice points).
inline std::map<std::string, InputSpec> chooseInputs(const mx::ConstNodeDefPtr& def)
{
    const std::string cat = def->getNodeString();
    std::map<std::string, InputSpec> out;

    // A non-axis-aligned orthonormal basis for normalmap / geometric inputs.
    const std::vector<float> kNormal = {0.26726124f, 0.53452248f, 0.80178373f};
    const std::vector<float> kTangent = {0.96362411f, -0.14824986f, -0.22237479f};
    const std::vector<float> kBitangent = {0.0f, 0.83205029f, -0.55470020f};

    int idx = 0;
    for (const mx::InputPtr& in : def->getActiveInputs())
    {
        const std::string name = in->getName();
        const std::string type = in->getType();
        InputSpec spec;
        spec.type = type;

        if (type == "string" || type == "filename")
        {
            spec.isString = true;
            spec.str = in->getValueString();
            out[name] = spec;
            continue;
        }
        if (type == "matrix33")
        {
            spec.isMatrix = true;
            spec.str = "1.2, 0.3, -0.1,  -0.2, 0.9, 0.4,  0.15, -0.25, 1.1";
            out[name] = spec;
            continue;
        }
        if (type == "matrix44")
        {
            spec.isMatrix = true;
            spec.str = "1.2, 0.3, -0.1, 0.0,  -0.2, 0.9, 0.4, 0.0,  0.15, -0.25, 1.1, 0.0,  0.5, -0.3, 0.2, 1.0";
            out[name] = spec;
            continue;
        }

        const int w = typeWidth(type);
        if (w == 0)
            continue;

        // Category & input-specific valid domains.
        auto fill = [&](std::initializer_list<float> vals) {
            spec.floats.assign(vals.begin(), vals.end());
            spec.floats.resize(size_t(w), spec.floats.empty() ? 0.0f : spec.floats.back());
        };

        if (name == "normal")
        {
            spec.floats = kNormal;
            spec.floats.resize(size_t(w), 0.0f);
        }
        else if (name == "tangent")
        {
            spec.floats = kTangent;
            spec.floats.resize(size_t(w), 0.0f);
        }
        else if (name == "bitangent")
        {
            spec.floats = kBitangent;
            spec.floats.resize(size_t(w), 0.0f);
        }
        else if (cat == "extract" && name == "index")
        {
            const mx::InputPtr src = def->getActiveInput("in");
            const int srcW = src ? std::max(1, typeWidth(src->getType())) : 1;
            fill({float(std::min(1, srcW - 1))});
        }
        else if (cat == "swizzle" && name == "channels")
        {
            continue;
        }
        else if (type == "boolean")
        {
            fill({(idx % 2 == 0) ? 1.0f : 0.0f});
        }
        else if (type == "integer")
        {
            if (name == "octaves")
                fill({3.0f});
            else if (name == "style")
                fill({0.0f});
            else if (name == "type")
                fill({1.0f});
            else if (name == "index")
                fill({0.0f});
            else if (name == "which")
                fill({1.0f});
            else if (cat == "divide" || cat == "modulo")
                fill({name == "in2" ? 3.0f : 7.0f});
            else
                fill({float(2 + (idx % 5))});
        }
        else if (cat == "asin" || cat == "acos")
        {
            fill({0.35f, -0.45f, 0.72f, -0.18f});
        }
        else if (cat == "tan")
        {
            fill({0.42f, -0.31f, 0.65f, 0.12f});
        }
        else if (cat == "sqrt" || cat == "ln" || cat == "power")
        {
            if (name == "in2")
                fill({1.7f, 0.6f, 2.3f, 1.2f});
            else
                fill({0.42f, 1.35f, 2.18f, 0.77f});
        }
        else if (cat == "exp")
        {
            fill({0.35f, -0.42f, 0.85f, 0.15f});
        }
        else if (cat == "blackbody")
        {
            fill({4200.0f});
        }
        else if (cat == "artistic_ior")
        {
            if (name == "reflectivity")
                fill({0.82f, 0.61f, 0.34f});
            else
                fill({0.91f, 0.75f, 0.48f});
        }
        else if (cat == "roughness_anisotropy")
        {
            if (name == "roughness") fill({0.35f});
            else fill({0.45f});
        }
        else if (cat == "roughness_dual")
        {
            fill({0.28f, 0.62f});
        }
        else if (cat == "normalmap")
        {
            if (name == "in") fill({0.62f, 0.38f, 0.88f});
            else if (name == "scale") fill({0.85f, 1.15f});
            else fill({0.5f});
        }
        else if (cat == "rotate2d")
        {
            if (name == "amount") fill({37.5f});
            else fill({0.43f, -0.71f});
        }
        else if (cat == "rotate3d")
        {
            if (name == "amount") fill({53.0f});
            else if (name == "axis") fill({0.3f, -0.7f, 0.5f});
            else fill({0.43f, -0.71f, 0.29f});
        }
        else if (cat == "hsvtorgb")
        {
            fill({0.37f, 0.72f, 0.85f, 0.64f});
        }
        else if (cat == "rgbtohsv" || cat == "hsvadjust")
        {
            if (name == "amount") fill({0.23f, 0.85f, 1.15f});
            else fill({0.78f, 0.31f, 0.54f, 0.64f});
        }
        else if (name == "low" || name == "inlow" || name == "outlow")
        {
            fill({0.15f, 0.20f, 0.10f, 0.05f});
        }
        else if (name == "high" || name == "inhigh" || name == "outhigh")
        {
            fill({0.85f, 0.90f, 0.80f, 0.95f});
        }
        else if (name == "center")
        {
            fill({0.45f});
        }
        else if (name == "mix" || name == "mask")
        {
            fill({0.37f, 0.61f, 0.49f, 0.73f});
        }
        else if (name == "jitter")
        {
            fill({0.75f});
        }
        else if (name == "lacunarity")
        {
            fill({2.1f});
        }
        else if (name == "diminish")
        {
            fill({0.55f});
        }
        else if (name == "amplitude")
        {
            fill({1.25f, 0.85f, 1.10f, 0.95f});
        }
        else if (name == "pivot")
        {
            fill({0.35f, 0.45f, 0.25f, 0.50f});
        }
        else if (name == "position")
        {
            fill({1.37f, -2.61f, 0.83f});
        }
        else if (name == "texcoord")
        {
            fill({0.37f, 0.63f});
        }
        else if (name == "lumacoeffs")
        {
            fill({0.2722287f, 0.6740818f, 0.0536895f});
        }
        else if (name == "gamma")
        {
            fill({1.6f, 0.85f, 2.2f, 1.0f});
        }
        else if (cat == "burn" || cat == "dodge" || cat == "overlay" || cat == "screen" ||
                 cat == "over" || cat == "in" || cat == "out" || cat == "mask" ||
                 cat == "matte" || cat == "disjointover" || cat == "premult" || cat == "unpremult")
        {
            if (name == "fg" || name == "in")
                fill({0.63f, 0.28f, 0.77f, 0.58f});
            else
                fill({0.34f, 0.71f, 0.42f, 0.81f});
        }
        else if (cat == "place2d" || cat == "UsdTransform2d")
        {
            if (name == "scale") fill({1.5f, 0.75f});
            else if (name == "rotate" || name == "rotation") fill({28.0f});
            else if (name == "offset" || name == "translation") fill({0.17f, -0.23f});
            else if (name == "pivot") fill({0.25f, 0.5f});
            else fill({0.37f, 0.63f});
        }
        else if (cat == "range" || cat == "remap" || cat == "contrast" || cat == "saturate" ||
                 cat == "smoothstep" || cat == "clamp" || cat == "colorcorrect")
        {
            if (name == "doclamp") fill({1.0f});
            else if (name == "amount") fill({1.35f, 0.75f, 1.15f, 1.0f});
            else if (name == "in") fill({0.53f, 0.29f, 0.71f, 0.62f});
            else fill({0.41f, 0.57f, 0.68f, 0.83f});
        }
        else if (cat == "checkerboard" || cat == "grid" || cat == "line" || cat == "circle" ||
                 cat == "cloverleaf" || cat == "hexagon" || cat == "ramplr" || cat == "ramptb" ||
                 cat == "ramp4" || cat == "splitlr" || cat == "splittb" || cat == "unifiednoise2d" ||
                 cat == "unifiednoise3d")
        {
            // Keep procedural inputs in clean [0, 1] / small positive ranges.
            const float base = 0.23f + 0.13f * float(idx % 5);
            fill({base, std::fmod(base + 0.31f, 0.95f) + 0.05f,
                  std::fmod(base + 0.57f, 0.95f) + 0.05f, 0.77f});
        }
        else
        {
            // General non-zero, varied values (avoid 0 for denominators).
            const float s = (idx % 2 == 0) ? 1.0f : -1.0f;
            const float a = 0.27f + 0.19f * float(idx % 4);
            const float b = 0.61f + 0.17f * float((idx + 1) % 4);
            const float c = 0.43f + 0.23f * float((idx + 2) % 4);
            const float d = 0.81f + 0.11f * float((idx + 3) % 4);
            if (type == "color3" || type == "color4")
                fill({a, b, c, d});
            else
                fill({s * a, b, -s * c, d});
        }
        out[name] = spec;
        ++idx;
    }
    return out;
}

// Build a NetworkDesc that probes all `width` components of nodeDef.output:
// components 0..min(width,3)-1 go into base_color (or specular_roughness if width == 1),
// component 3 (if width == 4) goes into specular_roughness via ND_extract_<type>.
inline ucr::NetworkDesc buildProbeNetwork(const std::string& nodeDef, const std::string& outputName,
                                   const std::string& outputType,
                                   const std::map<std::string, InputSpec>& inputs,
                                   bool unfoldViaPrimvars,
                                   std::map<std::string, Float4>* primvarValues)
{
    ucr::NetworkDesc net;
    ucr::NetworkNode& node = net.nodes["n"];
    node.nodeDef = nodeDef;

    int pvIdx = 0;
    for (const auto& [name, spec] : inputs)
    {
        if (spec.isString || spec.isMatrix)
        {
            ucr::ParamValue pv;
            pv.kind = ucr::ParamValue::Kind::String;
            pv.string = spec.str;
            node.inputs[name].value = pv;
            continue;
        }
        if (unfoldViaPrimvars)
        {
            // Some inputs MUST stay compile-time constants in MaterialX/our compiler
            // (e.g. extract.index, texcoord.index). Keep integer indices constant if needed.
            const std::string gpDef = geomPropNodeDefForType(spec.type);
            const bool forceConst = (name == "index");
            if (!gpDef.empty() && !forceConst)
            {
                const std::string gpName = "pv_" + std::to_string(pvIdx++);
                ucr::NetworkNode& gp = net.nodes[gpName];
                gp.nodeDef = gpDef;
                ucr::ParamValue gpStr;
                gpStr.kind = ucr::ParamValue::Kind::String;
                gpStr.string = gpName;
                gp.inputs["geomprop"].value = gpStr;
                node.inputs[name].upstreamNode = gpName;
                node.inputs[name].upstreamOutput = "out";
                Float4 f4 = {0, 0, 0, 0};
                if (spec.floats.size() > 0) f4.x = spec.floats[0];
                if (spec.floats.size() > 1) f4.y = spec.floats[1];
                if (spec.floats.size() > 2) f4.z = spec.floats[2];
                if (spec.floats.size() > 3) f4.w = spec.floats[3];
                if (primvarValues)
                    (*primvarValues)[gpName] = f4;
                continue;
            }
        }
        ucr::ParamValue pv;
        pv.kind = ucr::ParamValue::Kind::Floats;
        pv.floats = spec.floats;
        node.inputs[name].value = pv;
    }

    const int width = typeWidth(outputType);
    ucr::NetworkNode& surface = net.nodes["s"];
    surface.nodeDef = "ND_open_pbr_surface_surfaceshader";
    net.surfaceNode = "s";

    if (width == 1)
    {
        surface.inputs["specular_roughness"].upstreamNode = "n";
        surface.inputs["specular_roughness"].upstreamOutput = outputName;
    }
    else
    {
        surface.inputs["base_color"].upstreamNode = "n";
        surface.inputs["base_color"].upstreamOutput = outputName;
        if (width == 4)
        {
            ucr::NetworkNode& ex = net.nodes["ex3"];
            ex.nodeDef = outputType == "color4" ? "ND_extract_color4" : "ND_extract_vector4";
            ex.inputs["in"].upstreamNode = "n";
            ex.inputs["in"].upstreamOutput = outputName;
            ucr::ParamValue idxVal;
            idxVal.kind = ucr::ParamValue::Kind::Floats;
            idxVal.floats = {3.0f};
            ex.inputs["index"].value = idxVal;
            surface.inputs["specular_roughness"].upstreamNode = "ex3";
            surface.inputs["specular_roughness"].upstreamOutput = "out";
        }
    }
    return net;
}

inline void readProbeSlots(const float* slots, int width, float out[4])
{
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (width == 1)
    {
        out[0] = slots[UCR_SLOT_SPECULAR_ROUGHNESS];
    }
    else
    {
        for (int k = 0; k < width && k < 3; ++k)
            out[k] = slots[UCR_SLOT_BASE_COLOR + k];
        if (width == 4)
            out[3] = slots[UCR_SLOT_SPECULAR_ROUGHNESS];
    }
}
