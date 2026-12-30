// What of MaterialX the material compiler supports (docs/MATERIALX_COVERAGE_PLAN.md), so that no gap is
// silent:
// - every nodedef of the libraries compiles, shaders, closures, matrices and strings included;
// - every input of a shader or closure changes the material;
// - both sides of every pair of BSDFs count under add, layer and mix.
// What does not is on a list below with its reason. An entry that has come to work fails as well, so the
// lists only get shorter.
//
// Usage: material_coverage_test <MaterialX libraries folder>
#include "material/compiler.h"

#include <MaterialXCore/Document.h>
#include <MaterialXFormat/Util.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mx = MaterialX;

namespace {

// No USD material can hold these, or they are USD's own prims by the time the compiler is asked.
const std::map<std::string, std::string> kNotMaterials = {
    {"ND_point_light", "a light shader: USD's lights are UsdLux's"},
    {"ND_directional_light", "a light shader"},
    {"ND_spot_light", "a light shader"},
    {"ND_light", "a light shader"},
    {"ND_dot_lightshader", "a light shader"},
    {"ND_surfacematerial", "USD's Material prim"},
    {"ND_volumematerial", "USD's Material prim"},
    {"ND_osl_set_ci", "internal to MaterialX's OSL generator"},
};

// Nodedefs that do not compile yet.
const std::map<std::string, std::string> kKnownNodes = {
#include "material_coverage_nodes.inc"
};

// Inputs that change nothing.
const std::map<std::string, std::string> kKnownInputs = {
#include "material_coverage_inputs.inc"
};

// Sides of a pair that change nothing.
const std::set<std::string> kKnownPairs = {
#include "material_coverage_pairs.inc"
};

int failures = 0;

void fail(const std::string& what)
{
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

struct Resources final : ucr::MaterialResources
{
    uint32_t textureId(const std::string& path, const std::string&) override
    {
        const uint32_t id = uint32_t(textures.size());
        return textures.emplace(path, id).first->second;
    }
    uint32_t primvarId(const std::string& name) override
    {
        const uint32_t id = uint32_t(primvars.size());
        return primvars.emplace(name, id).first->second;
    }
    std::map<std::string, uint32_t> textures, primvars;
};

struct Outcome
{
    bool known = false;
    std::vector<std::string> warnings;
    std::string signature;  // everything the kernels get
    std::set<std::string> textures;
    bool works() const { return known && warnings.empty(); }
};

void append(std::string* s, const void* data, size_t size)
{
    s->append(static_cast<const char*>(data), size);
    s->append("|");
}

void appendMaterial(std::string* s, const ucr::CompiledMaterial& m)
{
    append(s, m.slots, sizeof(m.slots));
    append(s, m.code.data(), m.code.size() * sizeof(UcrInstr));
    append(s, m.constants.data(), m.constants.size() * sizeof(float));
    append(s, &m.flags, sizeof(m.flags));
    for (const ucr::CompiledMaterial& child : m.children)
        appendMaterial(s, child);
}

Outcome compile(const ucr::MaterialCompiler& compiler, const ucr::NetworkDesc& network)
{
    Outcome out;
    Resources resources;
    ucr::CompiledMaterial material;
    if (!network.displacementNode.empty())
        out.known = compiler.compileDisplacement(network, resources, &material);
    else if (!network.volumeNode.empty())
        out.known = compiler.compileVolume(network, resources, &material);
    else
        out.known = compiler.compile(network, resources, &material);
    out.warnings = material.warnings;
    appendMaterial(&out.signature, material);
    for (const auto& [path, id] : resources.textures)
    {
        out.textures.insert(path);
        out.signature += path + "#" + std::to_string(id);
    }
    for (const auto& [name, id] : resources.primvars)
        out.signature += name + "#" + std::to_string(id);
    return out;
}

ucr::ParamValue floats(std::vector<float> v)
{
    ucr::ParamValue p;
    p.kind = ucr::ParamValue::Kind::Floats;
    p.floats = std::move(v);
    return p;
}

ucr::ParamValue text(const std::string& s)
{
    ucr::ParamValue p;
    p.kind = ucr::ParamValue::Kind::String;
    p.string = s;
    return p;
}

int widthOf(const std::string& type)
{
    static const std::map<std::string, int> widths = {
        {"float", 1}, {"integer", 1}, {"boolean", 1}, {"vector2", 2}, {"vector3", 3}, {"color3", 3},
        {"vector4", 4}, {"color4", 4}, {"matrix33", 9}, {"matrix44", 16}};
    const auto found = widths.find(type);
    return found == widths.end() ? 0 : found->second;
}

bool isClosure(const std::string& type)
{
    return type == "BSDF" || type == "EDF" || type == "VDF" || type == "surfaceshader" ||
           type == "displacementshader" || type == "volumeshader";
}

std::string outputType(const mx::ConstNodeDefPtr& def)
{
    return def->getOutputs().empty() ? def->getType() : def->getOutputs()[0]->getType();
}

// Numbers that are none of the defaults, and different for each seed.
std::vector<float> lively(const std::string& type, int seed)
{
    const float base = 0.62f - 0.17f * float(seed);
    if (type == "integer" || type == "boolean")
        return {float(seed)};
    std::vector<float> v;
    const int n = widthOf(type);
    for (int k = 0; k < n; ++k)
        v.push_back(n > 4 ? (k % (n == 9 ? 4 : 5) == 0 ? 1.0f + base : 0.05f * float(k + 1)) : base - 0.09f * float(k));
    return v;
}

// A plain node of a type, for the inputs that take one.
void fill(ucr::NetworkDesc* net, const std::string& name, const std::string& type, int seed)
{
    ucr::NetworkNode& node = net->nodes[name];
    const float x = 0.3f + 0.2f * float(seed);
    if (type == "BSDF")
    {
        node.nodeDef = seed % 2 ? "ND_dielectric_bsdf" : "ND_sheen_bsdf";
        node.inputs["weight"].value = floats({x});
    }
    else if (type == "EDF")
    {
        node.nodeDef = "ND_uniform_edf";
        node.inputs["color"].value = floats({x, 0.5f * x, 0.1f});
    }
    else if (type == "VDF")
    {
        node.nodeDef = "ND_anisotropic_vdf";
        node.inputs["absorption"].value = floats({x, 0.5f * x, 0.1f});
        node.inputs["scattering"].value = floats({0.2f, x, 0.3f});
    }
    else if (type == "surfaceshader")
    {
        node.nodeDef = "ND_standard_surface_surfaceshader_100";
        node.inputs["base_color"].value = floats({x, 0.5f * x, 0.1f});
    }
    else if (type == "displacementshader")
    {
        node.nodeDef = "ND_displacement_float";
        node.inputs["displacement"].value = floats({x});
    }
    else if (type == "volumeshader")
    {
        node.nodeDef = "ND_volume";
        node.inputs["vdf"].upstreamNode = name + "_vdf";
        fill(net, name + "_vdf", "VDF", seed);
    }
}

// Something that varies over a surface, for a number, a vector or a colour.
void connectVarying(ucr::NetworkDesc* net, const std::string& node, const std::string& input, const std::string& type)
{
    const std::string name = node + "_" + input + "_varying";
    net->nodes[name].nodeDef = "ND_geompropvalue_" + type;
    net->nodes[name].inputs["geomprop"].value = text(input);
    ucr::NetworkInput& in = net->nodes[node].inputs[input];
    in = ucr::NetworkInput();
    in.upstreamNode = name;
    in.upstreamOutput = "out";
}

// Makes node's output the material: false where the test does not know how.
bool terminal(ucr::NetworkDesc* net, const std::string& node, const mx::ConstNodeDefPtr& def)
{
    const std::string type = outputType(def);
    const std::string output = def->getOutputs().empty() ? "out" : def->getOutputs()[0]->getName();
    const auto link = [&](ucr::NetworkInput* in, const std::string& from) {
        in->upstreamNode = from;
        in->upstreamOutput = from == node ? output : "out";
    };
    if (type == "surfaceshader" || type == "material")
        net->surfaceNode = node;
    else if (type == "BSDF" || type == "EDF")
    {
        net->surfaceNode = "surf";
        net->nodes["surf"].nodeDef = "ND_surface";
        link(&net->nodes["surf"].inputs[type == "BSDF" ? "bsdf" : "edf"], node);
    }
    else if (type == "VDF")
    {
        net->volumeNode = "vol";
        net->nodes["vol"].nodeDef = "ND_volume";
        link(&net->nodes["vol"].inputs["vdf"], node);
    }
    else if (type == "displacementshader")
        net->displacementNode = node;
    else if (type == "volumeshader")
        net->volumeNode = node;
    else if (type == "string" || type == "filename")
    {
        net->surfaceNode = "surf";
        net->nodes["surf"].nodeDef = "ND_open_pbr_surface_surfaceshader";
        link(&net->nodes["surf"].inputs["base_color"], "img");
        net->nodes["img"].nodeDef = "ND_image_color3";
        link(&net->nodes["img"].inputs["file"], node);
    }
    else if (type == "matrix33" || type == "matrix44")
    {
        net->surfaceNode = "surf";
        net->nodes["surf"].nodeDef = "ND_open_pbr_surface_surfaceshader";
        link(&net->nodes["surf"].inputs["base_color"], "v2c");
        net->nodes["v2c"].nodeDef = "ND_convert_vector3_color3";
        link(&net->nodes["v2c"].inputs["in"], "xform");
        net->nodes["xform"].nodeDef =
            type == "matrix33" ? "ND_transformmatrix_vector3" : "ND_transformmatrix_vector3M4";
        net->nodes["xform"].inputs["in"].value = floats({0.3f, 0.5f, 0.7f});
        link(&net->nodes["xform"].inputs["mat"], node);
    }
    else if (const int width = widthOf(type))
    {
        net->surfaceNode = "surf";
        net->nodes["surf"].nodeDef = "ND_open_pbr_surface_surfaceshader";
        link(&net->nodes["surf"].inputs[width == 1 ? "specular_roughness" : "base_color"], node);
    }
    else
        return false;
    return true;
}

// A network of one node, with something at each of its inputs that takes a closure.
ucr::NetworkDesc networkOf(const mx::ConstNodeDefPtr& def)
{
    ucr::NetworkDesc net;
    net.nodes["n"].nodeDef = def->getName();
    int seed = 0;
    for (const mx::InputPtr& input : def->getActiveInputs())
    {
        const std::string type = input->getType();
        if (!isClosure(type))
            continue;
        const std::string name = "in_" + input->getName();
        fill(&net, name, type, ++seed);
        net.nodes["n"].inputs[input->getName()].upstreamNode = name;
        net.nodes["n"].inputs[input->getName()].upstreamOutput = "out";
    }
    if (def->getName() == "ND_layer_vdf")  // a volume is seen through what lets light in
    {
        net.nodes["in_top"].nodeDef = "ND_dielectric_bsdf";
        net.nodes["in_top"].inputs["scatter_mode"].value = text("RT");
    }
    return net;
}

void nodeCoverage(const ucr::MaterialCompiler& compiler, const mx::DocumentPtr& library)
{
    size_t total = 0, supported = 0;
    std::set<std::string> seen;
    for (const mx::NodeDefPtr& def : library->getNodeDefs())
    {
        const std::string name = def->getName(), type = outputType(def);
        seen.insert(name);
        if (kNotMaterials.count(name))
            continue;
        ++total;
        std::string why;
        // Constant inputs, and for matrices, whose nodes fold, varying ones as well.
        bool ofMatrix = type == "matrix33" || type == "matrix44";
        for (const mx::InputPtr& input : def->getActiveInputs())
            ofMatrix = ofMatrix || input->getType() == "matrix33" || input->getType() == "matrix44";
        for (int varying = 0; varying <= (ofMatrix ? 1 : 0) && why.empty(); ++varying)
        {
            ucr::NetworkDesc net = networkOf(def);
            if (!terminal(&net, "n", def))
            {
                why = "no test for type " + type;
                break;
            }
            const bool isString = type == "string" || type == "filename";
            for (const mx::InputPtr& input : def->getActiveInputs())
            {
                const std::string it = input->getType();
                if (it == "string" || it == "filename")
                {
                    if (isString && input->getName() != "note")
                        net.nodes["n"].inputs[input->getName()].value = text("probe.exr");
                    if (type == "EDF" && it == "filename")
                        net.nodes["n"].inputs[input->getName()].value = text("probe.ies");
                }
                else if (type == "displacementshader" && widthOf(it) > 0)
                    net.nodes["n"].inputs[input->getName()].value = floats(lively(it, 1));
                else if (varying && (it == "matrix33" || it == "matrix44"))
                {
                    // A matrix that varies is made of columns that do.
                    const std::string m = "m_" + input->getName();
                    const std::string column = it == "matrix33" ? "vector3" : "vector4";
                    net.nodes[m].nodeDef = "ND_creatematrix_" + column + "_" + it;
                    connectVarying(&net, m, "in1", column);
                    net.nodes["n"].inputs[input->getName()].upstreamNode = m;
                    net.nodes["n"].inputs[input->getName()].upstreamOutput = "out";
                }
                else if (varying && widthOf(it) > 0 && it != "integer" && it != "boolean")
                    connectVarying(&net, "n", input->getName(), it);
            }
            const Outcome out = compile(compiler, net);
            if (!out.known)
                why = "not known";
            for (const std::string& w : out.warnings)
                why += " [" + w + "]";
            if (why.empty() && isString && !out.textures.count("probe.exr"))
                why = "the file is not read";
            if (!why.empty() && varying)
                why += " (varying)";
        }
        const auto listed = kKnownNodes.find(name);
        if (why.empty())
        {
            ++supported;
            if (listed != kKnownNodes.end())
                fail(name + " works: take it off the list");
        }
        else if (listed == kKnownNodes.end())
            fail(name + ": " + why);
    }
    for (const auto& list : {kNotMaterials, kKnownNodes})
        for (const auto& [name, reason] : list)
            if (!seen.count(name))
                fail(name + " is listed, but not in the libraries");
    std::printf("nodedefs: %zu of %zu compile\n", supported, total);
}

// Each input of a shader or closure must change what the kernels get, in one of several settings of the
// others: the defaults, all of them on, and each switch in each of its positions.
void inputCoverage(const ucr::MaterialCompiler& compiler, const mx::DocumentPtr& library)
{
    size_t total = 0, used = 0;
    for (const mx::NodeDefPtr& def : library->getNodeDefs())
    {
        const std::string name = def->getName();
        if (kNotMaterials.count(name) || kKnownNodes.count(name) ||
            !(isClosure(outputType(def)) || outputType(def) == "material"))
            continue;
        ucr::NetworkDesc plain = networkOf(def);
        terminal(&plain, "n", def);
        ucr::NetworkDesc full = plain;
        std::vector<std::pair<std::string, ucr::ParamValue>> switches;
        for (const mx::InputPtr& input : def->getActiveInputs())
        {
            const std::string type = input->getType(), in = input->getName();
            std::stringstream names(input->getAttribute("enum")), values(input->getAttribute("enumvalues"));
            std::string item;
            if (type == "boolean")
                switches.push_back({in, floats({1.0f})});
            else if (type == "integer")
                for (float k : {0.0f, 1.0f, 2.0f})
                    switches.push_back({in, floats({k})});
            else if (type == "string" || type == "filename")
            {
                while (std::getline(names, item, ','))
                    switches.push_back({in, text(mx::trimSpaces(item))});
                if (type == "filename")
                    switches.push_back({in, text("probe.ies")});
            }
            else if (widthOf(type) > 0 && !input->hasDefaultGeomPropString())
                full.nodes["n"].inputs[in].value = floats(lively(type, 0));
        }
        std::vector<ucr::NetworkDesc> settings = {plain, full};
        for (const auto& [in, value] : switches)
        {
            settings.push_back(full);
            settings.back().nodes["n"].inputs[in].value = value;
        }
        for (const mx::InputPtr& input : def->getActiveInputs())
        {
            const std::string type = input->getType(), in = input->getName();
            if (in == "note")
                continue;
            ++total;
            bool counts = false;
            for (const ucr::NetworkDesc& setting : settings)
            {
                const std::string before = compile(compiler, setting).signature;
                std::vector<ucr::NetworkDesc> changed;
                if (isClosure(type))
                {
                    changed.push_back(setting);
                    fill(&changed.back(), "in_" + in, type, 7);
                }
                else if (input->hasDefaultGeomPropString())
                {
                    changed.push_back(setting);
                    connectVarying(&changed.back(), "n", in, type);
                }
                else if (type == "string" || type == "filename" || type == "integer" || type == "boolean")
                {
                    for (const auto& [s, value] : switches)
                        if (s == in)
                        {
                            changed.push_back(setting);
                            changed.back().nodes["n"].inputs[in].value = value;
                        }
                }
                else
                {
                    for (int seed : {1, -2})
                    {
                        changed.push_back(setting);
                        changed.back().nodes["n"].inputs[in].value = floats(lively(type, seed));
                    }
                    if (type != "matrix33" && type != "matrix44")
                    {
                        changed.push_back(setting);
                        connectVarying(&changed.back(), "n", in, type);
                    }
                }
                for (const ucr::NetworkDesc& net : changed)
                    counts = counts || compile(compiler, net).signature != before;
                if (counts)
                    break;
            }
            const std::string key = name + "." + in;
            const bool listed = kKnownInputs.count(key) != 0;
            used += counts ? 1 : 0;
            if (counts && listed)
                fail(key + " counts: take it off the list");
            else if (!counts && !listed)
                fail(key + " changes nothing");
        }
    }
    std::printf("inputs: %zu of %zu count\n", used, total);
}

struct Lobe
{
    const char* name;
    const char* nodeDef;
    const char* mode;    // scatter_mode, or none
    const char* color;   // the input to change
    bool hides;          // lets nothing through to a base, whatever its weight
    std::vector<float> color0;
};

const std::vector<Lobe>& lobes()
{
    static const std::vector<Lobe> all = {
        {"oren_nayar", "ND_oren_nayar_diffuse_bsdf", nullptr, "color", true, {}},
        {"burley", "ND_burley_diffuse_bsdf", nullptr, "color", true, {}},
        {"translucent", "ND_translucent_bsdf", nullptr, "color", true, {}},
        {"dielectric_r", "ND_dielectric_bsdf", "R", "tint", false, {}},
        {"dielectric_t", "ND_dielectric_bsdf", "T", "tint", true, {}},
        {"dielectric_rt", "ND_dielectric_bsdf", "RT", "tint", true, {}},
        {"conductor", "ND_conductor_bsdf", nullptr, "ior", true, {}},
        {"schlick_metal", "ND_generalized_schlick_bsdf", "R", "color82", false, {0.9f, 0.7f, 0.3f}},
        {"schlick_plastic", "ND_generalized_schlick_bsdf", "R", "weight", false, {0.04f, 0.05f, 0.06f}},
        {"subsurface", "ND_subsurface_bsdf", nullptr, "color", true, {}},
        {"sheen", "ND_sheen_bsdf", nullptr, "color", false, {}},
        {"hair", "ND_chiang_hair_bsdf", nullptr, "tint_R", true, {}},
    };
    return all;
}

void pairCoverage(const ucr::MaterialCompiler& compiler)
{
    size_t total = 0, good = 0;
    const auto lobe = [](ucr::NetworkDesc* net, const char* node, const Lobe& l, bool changed) {
        ucr::NetworkNode& n = net->nodes[node];
        n.nodeDef = l.nodeDef;
        if (l.mode)
            n.inputs["scatter_mode"].value = text(l.mode);
        if (!l.color0.empty())
            n.inputs["color0"].value = floats(l.color0);
        const std::string color = l.color;
        n.inputs[color].value = color == "weight" ? floats({changed ? 0.2f : 0.7f})
                                                  : floats({changed ? 0.21f : 0.7f, 0.5f, changed ? 0.43f : 0.3f});
    };
    struct Op
    {
        const char *name, *nodeDef, *first, *second;
    };
    for (const Op& op : {Op{"add", "ND_add_bsdf", "in1", "in2"}, Op{"layer", "ND_layer_bsdf", "top", "base"},
                         Op{"mix", "ND_mix_bsdf", "fg", "bg"}})
        for (const Lobe& a : lobes())
            for (const Lobe& b : lobes())
            {
                const auto build = [&](bool changeA, bool changeB) {
                    ucr::NetworkDesc net;
                    net.surfaceNode = "surf";
                    net.nodes["surf"].nodeDef = "ND_surface";
                    net.nodes["surf"].inputs["bsdf"].upstreamNode = "op";
                    ucr::NetworkNode& n = net.nodes["op"];
                    n.nodeDef = op.nodeDef;
                    n.inputs[op.first].upstreamNode = "a";
                    n.inputs[op.second].upstreamNode = "b";
                    if (std::string(op.name) == "mix")
                        n.inputs["mix"].value = floats({0.4f});
                    lobe(&net, "a", a, changeA);
                    lobe(&net, "b", b, changeB);
                    return compile(compiler, net);
                };
                const Outcome base = build(false, false);
                const std::string pair = std::string(op.name) + "(" + a.name + ", " + b.name + ")";
                if (!base.works())
                {
                    fail(pair + " does not compile" + (base.warnings.empty() ? "" : ": " + base.warnings[0]));
                    continue;
                }
                const bool hidden = std::string(op.name) == "layer" && a.hides;
                for (int side = 0; side < 2; ++side)
                {
                    const bool counts = build(side == 0, side == 1).signature != base.signature;
                    const bool expected = side == 0 || !hidden;
                    const std::string key = pair + (side == 0 ? " first" : " second");
                    ++total;
                    good += counts == expected ? 1 : 0;
                    const bool listed = kKnownPairs.count(key) != 0;
                    if (counts == expected && listed)
                        fail(key + " is right: take it off the list");
                    else if (counts != expected && !listed)
                        fail(key + (expected ? " does not count" : " counts, but the top hides it"));
                }
            }
    std::printf("pairs: %zu of %zu sides are right\n", good, total);
}

// An emission that is not known does not cost a surface what it reflects.
void unknownEmission(const ucr::MaterialCompiler& compiler)
{
    ucr::NetworkDesc net;
    net.surfaceNode = "surf";
    net.nodes["surf"].nodeDef = "ND_surface";
    net.nodes["surf"].inputs["bsdf"].upstreamNode = "diffuse";
    net.nodes["surf"].inputs["edf"].upstreamNode = "edf";
    net.nodes["diffuse"].nodeDef = "ND_oren_nayar_diffuse_bsdf";
    net.nodes["edf"].nodeDef = "ND_no_such_edf";
    const Outcome out = compile(compiler, net);
    if (!out.known || out.warnings.empty())
        fail("a surface with an unknown EDF keeps its BSDF, with a warning");
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: material_coverage_test <MaterialX libraries folder>\n");
        return 2;
    }
    mx::DocumentPtr library = mx::createDocument();
    try
    {
        // All that Hydra's document has: what USD finds in the libraries folder.
        mx::loadLibraries({}, mx::FileSearchPath(argv[1]), library);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "cannot load the MaterialX libraries: %s\n", e.what());
        return 2;
    }
    if (library->getNodeDefs().empty())
    {
        std::fprintf(stderr, "no nodedefs under %s\n", argv[1]);
        return 2;
    }
    const ucr::MaterialCompiler compiler(library);
    nodeCoverage(compiler, library);
    inputCoverage(compiler, library);
    pairCoverage(compiler);
    unknownEmission(compiler);
    std::printf("%s\n", failures == 0 ? "material_coverage_test: ok" : "material_coverage_test: FAILED");
    return failures == 0 ? 0 : 1;
}
