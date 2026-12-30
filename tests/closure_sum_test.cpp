// What MaterialX defines of closures, held to numbers (docs/MATERIALX_COVERAGE_PLAN.md): a mix, a sum or a
// scaled BSDF reflects the mix, the sum or the scaled value of what its operands do, a layer is linear in
// both of its sides, and a mix of surface shaders is one of their light, opacity and emission. The compiler
// puts a tree of closures into as few OpenPBR surfaces as it can; whichever it takes, the light they scatter
// has to come to the same.
//
// Usage: closure_sum_test <MaterialX libraries folder>
#include "kernel/closure/bsdf.h"
#include "kernel/closure/chiang_hair.h"
#include "kernel/closure/openpbr.h"
#include "kernel/closure/wavelength.h"
#include "kernel/material/material_eval.h"
#include "material/compiler.h"

#include <MaterialXCore/Document.h>
#include <MaterialXFormat/Util.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace mx = MaterialX;

namespace {

int failures = 0, checks = 0;

struct Resources final : ucr::MaterialResources
{
    uint32_t textureId(const std::string&, const std::string&) override { return 0; }
    uint32_t primvarId(const std::string&) override { return 0; }
};

constexpr float kVarying = 0.3f;

// A surface that faces up, whose primvars are all kVarying.
struct Env
{
    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
    bool primvar(uint32_t, float* o)
    {
        o[0] = o[1] = o[2] = o[3] = kVarying;
        return true;
    }
    void position(uint32_t, float* o) { o[0] = o[1] = o[2] = o[3] = 0.0f; }
    void normal(uint32_t space, float* o)
    {
        o[0] = o[1] = o[3] = 0.0f;
        o[2] = space == UCR_SPACE_OBJECT && back ? -1.0f : 1.0f;
    }
    void tangent(uint32_t, float* o) { o[1] = o[2] = o[3] = 0.0f; o[0] = 1.0f; }
    void bitangent(uint32_t, float* o) { o[0] = o[2] = o[3] = 0.0f; o[1] = 1.0f; }
    void viewDirection(uint32_t, float* o)
    {
        o[1] = o[3] = 0.0f;
        o[0] = -std::sqrt(std::max(0.0f, 1.0f - cosine * cosine));
        o[2] = -cosine;
    }
    float time() { return 0.0f; }
    void transform(uint32_t, uint32_t, uint32_t, float*) {}
    bool back = false;
    float cosine = 0.8f;  // of the angle it is seen at
};

ucr::NetworkInput value(std::vector<float> v)
{
    ucr::NetworkInput in;
    in.value.kind = ucr::ParamValue::Kind::Floats;
    in.value.floats = std::move(v);
    return in;
}

ucr::NetworkInput text(const std::string& s)
{
    ucr::NetworkInput in;
    in.value.kind = ucr::ParamValue::Kind::String;
    in.value.string = s;
    return in;
}

ucr::NetworkInput link(const std::string& node)
{
    ucr::NetworkInput in;
    in.upstreamNode = node;
    in.upstreamOutput = "out";
    return in;
}

struct Lobe
{
    const char* name;
    ucr::NetworkNode node;
};

std::vector<Lobe> lobes()
{
    const auto rough = value({0.16f, 0.16f});
    return {
        {"diffuse", {"ND_oren_nayar_diffuse_bsdf", {{"weight", value({0.9f})}, {"color", value({0.7f, 0.4f, 0.2f})}}}},
        {"diffuse2", {"ND_oren_nayar_diffuse_bsdf", {{"color", value({0.1f, 0.3f, 0.6f})}}}},
        {"translucent", {"ND_translucent_bsdf", {{"color", value({0.3f, 0.8f, 0.3f})}}}},
        {"plastic", {"ND_dielectric_bsdf", {{"weight", value({0.8f})}, {"ior", value({1.6f})}, {"roughness", rough}}}},
        {"tinted", {"ND_dielectric_bsdf", {{"tint", value({0.9f, 0.6f, 0.4f})}, {"roughness", value({0.3f, 0.1f})}}}},
        {"refraction", {"ND_dielectric_bsdf", {{"scatter_mode", text("T")}, {"tint", value({0.6f, 0.9f, 0.7f})}, {"roughness", rough}}}},
        {"glass", {"ND_dielectric_bsdf", {{"scatter_mode", text("RT")}, {"weight", value({0.7f})}, {"roughness", rough}}}},
        {"copper", {"ND_conductor_bsdf", {{"ior", value({0.2f, 0.92f, 1.1f})}, {"extinction", value({3.9f, 2.4f, 2.1f})}, {"roughness", rough}}}},
        {"gold", {"ND_generalized_schlick_bsdf", {{"color0", value({0.9f, 0.7f, 0.3f})}, {"weight", value({0.8f})}, {"roughness", rough}}}},
        {"schlick", {"ND_generalized_schlick_bsdf", {{"color0", value({0.05f, 0.06f, 0.07f})}, {"roughness", rough}}}},
        {"subsurface", {"ND_subsurface_bsdf", {{"color", value({0.8f, 0.3f, 0.2f})}}}},
        {"sheen", {"ND_sheen_bsdf", {{"color", value({0.5f, 0.6f, 0.9f})}, {"roughness", value({0.4f})}}}},
        {"hair", {"ND_chiang_hair_bsdf", {{"absorption_coefficient", value({0.2f, 0.4f, 0.8f})}}}},
    };
}

struct Directions
{
    ucr_float3 wo, wi;
};

std::vector<Directions> directions()
{
    std::vector<Directions> out;
    const auto on = [](float z, float phi) {
        const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        return ucr_make_float3(r * std::cos(phi), r * std::sin(phi), z);
    };
    for (int i = 0; i < 6; ++i)
        for (int k = 0; k < 12; ++k)
            out.push_back({on(0.15f + 0.8f * float(i) / 5.0f, 0.7f * float(i)),
                           on(-0.95f + 1.9f * (float(k) + 0.5f) / 12.0f, 2.4f * float(k) + 0.3f)});
    return out;
}

ucr_float3 direction(const float* slots, int slot, ucr_float3 own)
{
    const ucr_float3 d = ucr_make_float3(slots[slot], slots[slot + 1], slots[slot + 2]);
    return dot(d, d) > 0.0f ? normalize(d) : own;
}

struct Light
{
    std::vector<ucr_float3> scattered;  // for each of the directions
    ucr_float3 emitted = ucr_make_float3(0.0f, 0.0f, 0.0f);
    float opacity = 0.0f;
    bool known = false;
};

void run(const ucr::CompiledMaterial& m, Env env, float* slots)
{
    std::copy(m.slots, m.slots + UCR_SLOT_STORAGE, slots);
    if (!m.code.empty())
        ucr_material_run(m.code.data(), uint32_t(m.code.size()), m.constants.data(), slots, env);
}

// Adds weight times what one surface scatters and emits, by its slots.
void add(const float* slots, uint32_t flags, float weight, const std::vector<Directions>& all, Light* light)
{
    const ucr_float3 n = direction(slots, UCR_SLOT_GEOMETRY_NORMAL, ucr_make_float3(0.0f, 0.0f, 1.0f));
    const ucr_float3 t = direction(slots, UCR_SLOT_GEOMETRY_TANGENT, ucr_make_float3(1.0f, 0.0f, 0.0f));
    const bool retro = (flags & UCR_MATERIAL_RETROREFLECTIVE) != 0u;
    light->emitted += ucr_make_float3(slots[UCR_SLOT_EMISSION_COLOR], slots[UCR_SLOT_EMISSION_COLOR + 1],
                                      slots[UCR_SLOT_EMISSION_COLOR + 2]) *
                      (slots[UCR_SLOT_EMISSION_LUMINANCE] * weight);
    for (size_t i = 0; i < all.size(); ++i)
    {
        const ucr_float3 wo = retro ? n * (2.0f * dot(n, all[i].wo)) - all[i].wo : all[i].wo;
        if ((flags & UCR_MATERIAL_HAIR) != 0u)
        {
            const UcrChiangHairPrepared hair = ucr_chiang_hair_prepare(slots, n, t, all[i].wo, 0.0f);
            light->scattered[i] += ucr_chiang_hair_eval(hair, all[i].wi) * weight;
            continue;
        }
        OpenPBR_ResolvedInputs in = ucr_resolve_openpbr(slots);
        in.geometry_basis = openpbr_make_basis(n, t, 1.0f);
        in.geometry_coat_basis =
            openpbr_make_basis(direction(slots, UCR_SLOT_GEOMETRY_COAT_NORMAL, n),
                               direction(slots, UCR_SLOT_GEOMETRY_COAT_TANGENT, t), 1.0f);
        const OpenPBR_PreparedBsdf bsdf = openpbr_prepare(in, ucr_make_float3(1.0f, 1.0f, 1.0f),
                                                          OpenPBR_BaseRgbWavelengths_nm, OpenPBR_VacuumIor, wo);
        light->scattered[i] += openpbr_get_sum_of_diffuse_specular(ucr_openpbr_eval(bsdf, all[i].wi)) * weight;
    }
}

Light lightOf(const ucr::MaterialCompiler& compiler, const ucr::NetworkDesc& network, bool back = false,
              size_t* parts = nullptr, const std::vector<Directions>* others = nullptr)
{
    static const std::vector<Directions> usual = directions();
    const std::vector<Directions>& all = others ? *others : usual;
    Light light;
    light.scattered.assign(all.size(), ucr_make_float3(0.0f, 0.0f, 0.0f));
    Resources resources;
    ucr::CompiledMaterial m;
    light.known = compiler.compile(network, resources, &m) && m.warnings.empty();
    Env env;
    env.back = back;
    if (others)
        env.cosine = others->front().wo.z;
    float slots[UCR_SLOT_STORAGE];
    run(m, env, slots);
    light.opacity = std::clamp(slots[UCR_SLOT_GEOMETRY_OPACITY], 0.0f, 1.0f);
    if (parts)
        *parts = std::max(m.children.size(), size_t(1));
    if ((m.flags & UCR_MATERIAL_COMPOSITE) == 0u)
        add(slots, m.flags, light.opacity, all, &light);
    for (size_t i = 0; i < m.children.size(); ++i)
    {
        float own[UCR_SLOT_STORAGE];
        run(m.children[i], env, own);
        add(own, m.children[i].flags, slots[UCR_COMPOSITE_SLOT_WEIGHTS + i], all, &light);
    }
    return light;
}

// A surface of a BSDF by itself, or of one node over nodes that are there already.
ucr::NetworkDesc surfaceOf(std::map<std::string, ucr::NetworkNode> nodes, const std::string& bsdf, float opacity = 1.0f,
                           bool thinWalled = true)
{
    ucr::NetworkDesc net;
    net.nodes = std::move(nodes);
    net.nodes["surface"] = {"ND_surface", {{"bsdf", link(bsdf)}, {"opacity", value({opacity})},
                                           {"thin_walled", value({thinWalled ? 1.0f : 0.0f})}}};
    net.surfaceNode = "surface";
    return net;
}

// What a surface reflects of light from everywhere, seen at an angle with a cosine of z.
ucr_float3 albedoOf(const ucr::MaterialCompiler& compiler, const ucr::NetworkDesc& network, float z)
{
    constexpr int kSide = 48;
    std::vector<Directions> all;
    for (int i = 0; i < kSide; ++i)
        for (int k = 0; k < kSide; ++k)
        {
            const float w = (float(i) + 0.5f) / kSide, r = std::sqrt(1.0f - w * w);
            const float phi = 6.2831853f * (float(k) + 0.5f) / kSide;
            all.push_back({ucr_make_float3(std::sqrt(1.0f - z * z), 0.0f, z),
                           ucr_make_float3(r * std::cos(phi), r * std::sin(phi), w)});
        }
    ucr_float3 sum = ucr_make_float3(0.0f, 0.0f, 0.0f);
    for (const ucr_float3& f : lightOf(compiler, network, false, nullptr, &all).scattered)
        sum += f;
    return sum * (6.2831853f / float(all.size()));
}

double worst = 0.0, worstLayer = 0.0;

// How far apart two sides may be, as a part of the largest value. OpenPBR's coat makes what is below it a
// little rougher by its weight, and its fuzz takes a mean of the light of all directions: in layers that end
// as a weight of either, a little of the other stays. A metal's reflection goes to white at grazing angles,
// which a coloured factor of it does not.
constexpr float kExact = 2e-3f, kLayer = 0.045f;

// And in albedo, for a metal below a layer. OpenPBR takes what the layer reflects from the base's light on its
// way in and on its way out, which makes the layer the same with view and light exchanged; MaterialX takes it
// once, by the view. A mirror-like base seen at a low angle is lit at that angle too and shows it most.
// A sheen's share of the light on its way in is made up for in the colour of what is below, which a metal that
// reflects nearly all there is has no room for.
constexpr float kMetalUnder = 0.125f, kMetalUnderSheen = 0.17f;

// Whether what is got is the sum of others with weights.
void compare(const std::string& what, const Light& got, const std::vector<std::pair<float, const Light*>>& sum,
             float slack = kExact)
{
    ++checks;
    double most = 0.0, scale = 0.0;
    size_t at = 0;
    const auto see = [&](ucr_float3 a, ucr_float3 b, size_t i) {
        for (int c = 0; c < 3; ++c)
        {
            const double apart = std::fabs(double(a[c]) - double(b[c]));
            if (!(apart <= most))
            {
                most = apart;
                at = i;
            }
            scale = std::max(scale, std::fabs(double(b[c])));
        }
    };
    bool known = got.known;
    for (size_t i = 0; i < got.scattered.size(); ++i)
    {
        ucr_float3 expected = ucr_make_float3(0.0f, 0.0f, 0.0f);
        for (const auto& [weight, light] : sum)
            expected += light->scattered[i] * weight;
        see(got.scattered[i], expected, i);
    }
    ucr_float3 glow = ucr_make_float3(0.0f, 0.0f, 0.0f);
    for (const auto& [weight, light] : sum)
    {
        glow += light->emitted * weight;
        known = known && light->known;
    }
    see(got.emitted, glow, got.scattered.size());
    const double relative = most / std::max(scale, 0.05);
    worst = std::max(worst, std::isfinite(relative) ? relative : HUGE_VAL);
    if (known && relative <= double(slack))
        return;
    ++failures;
    ucr_float3 expected = ucr_make_float3(0.0f, 0.0f, 0.0f);
    if (at < got.scattered.size())
        for (const auto& [weight, light] : sum)
            expected += light->scattered[at] * weight;
    else
        expected = glow;
    const ucr_float3 is = at < got.scattered.size() ? got.scattered[at] : got.emitted;
    std::printf("FAIL %s:%s %.2g of the largest value off: (%g %g %g), expected (%g %g %g), direction %zu\n", what.c_str(),
                known ? "" : " not translated,", relative, double(is[0]), double(is[1]), double(is[2]),
                double(expected[0]), double(expected[1]), double(expected[2]), at);
}

void near(const std::string& what, float got, float expected)
{
    ++checks;
    if (std::fabs(got - expected) <= 1e-4f)
        return;
    ++failures;
    std::printf("FAIL %s: %g, expected %g\n", what.c_str(), double(got), double(expected));
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: closure_sum_test <MaterialX libraries folder>\n");
        return 2;
    }
    mx::DocumentPtr library = mx::createDocument();
    mx::loadLibraries({}, mx::FileSearchPath(argv[1]), library);
    const ucr::MaterialCompiler compiler(library);
    const std::vector<Lobe> all = lobes();
    std::map<std::string, ucr::NetworkNode> nodes;
    std::map<std::string, Light> alone;
    for (const Lobe& l : all)
        nodes[l.name] = l.node;
    nodes["varying"] = {"ND_geompropvalue_float", {{"geomprop", text("m")}}};
    for (const Lobe& l : all)
        alone[l.name] = lightOf(compiler, surfaceOf(nodes, l.name));

    const auto with = [&](const std::string& name, const ucr::NetworkNode& node) {
        auto n = nodes;
        n[name] = node;
        return n;
    };
    for (const Lobe& a : all)
    {
        const std::string an = a.name;
        const Light& la = alone[an];
        // Scaled, as solids: a thin wall is tinted on both of its sides, more than once.
        const Light solid = lightOf(compiler, surfaceOf(nodes, an, 1.0f, false));
        Light third = solid;  // by a colour
        for (ucr_float3& f : third.scattered)
            f = f * ucr_make_float3(0.2f, 0.5f, 0.8f);
        const Light half = lightOf(compiler, surfaceOf(with("n", {"ND_multiply_bsdfF", {{"in1", link(an)}, {"in2", value({0.5f})}}}), "n", 1.0f, false));
        compare("0.5 * " + an, half, {{0.5f, &solid}});
        compare("colour * " + an,
                lightOf(compiler, surfaceOf(with("n", {"ND_multiply_bsdfC", {{"in1", link(an)}, {"in2", value({0.2f, 0.5f, 0.8f})}}}), "n", 1.0f, false)),
                {{1.0f, &third}}, an == "copper" || an == "gold" ? 0.05f : kExact);
        for (const Lobe& b : all)
        {
            const std::string bn = b.name, pair = "(" + an + ", " + bn + ")";
            const Light& lb = alone[bn];
            compare("mix" + pair,
                    lightOf(compiler, surfaceOf(with("n", {"ND_mix_bsdf", {{"fg", link(an)}, {"bg", link(bn)}, {"mix", value({0.3f})}}}), "n")),
                    {{0.3f, &la}, {0.7f, &lb}});
            compare("varying mix" + pair,
                    lightOf(compiler, surfaceOf(with("n", {"ND_mix_bsdf", {{"fg", link(an)}, {"bg", link(bn)}, {"mix", link("varying")}}}), "n")),
                    {{0.3f, &la}, {0.7f, &lb}});
            compare("add" + pair,
                    lightOf(compiler, surfaceOf(with("n", {"ND_add_bsdf", {{"in1", link(an)}, {"in2", link(bn)}}}), "n")),
                    {{1.0f, &la}, {1.0f, &lb}});

            // A layer with a mix on either side is the mix of the layers.
            for (const char* cName : {"plastic", "diffuse2", "copper"})
            {
                const std::string cn = cName;
                auto n = with("ab", {"ND_mix_bsdf", {{"fg", link(an)}, {"bg", link(bn)}, {"mix", value({0.3f})}}});
                n["over"] = {"ND_layer_bsdf", {{"top", link("ab")}, {"base", link(cn)}}};
                n["under"] = {"ND_layer_bsdf", {{"top", link(cn)}, {"base", link("ab")}}};
                n["ac"] = {"ND_layer_bsdf", {{"top", link(an)}, {"base", link(cn)}}};
                n["bc"] = {"ND_layer_bsdf", {{"top", link(bn)}, {"base", link(cn)}}};
                n["ca"] = {"ND_layer_bsdf", {{"top", link(cn)}, {"base", link(an)}}};
                n["cb"] = {"ND_layer_bsdf", {{"top", link(cn)}, {"base", link(bn)}}};
                const Light ac = lightOf(compiler, surfaceOf(n, "ac")), bc = lightOf(compiler, surfaceOf(n, "bc")),
                            ca = lightOf(compiler, surfaceOf(n, "ca")), cb = lightOf(compiler, surfaceOf(n, "cb"));
                compare("layer(mix" + pair + ", " + cn + ")", lightOf(compiler, surfaceOf(n, "over")), {{0.3f, &ac}, {0.7f, &bc}}, kLayer);
                compare("layer(" + cn + ", mix" + pair + ")", lightOf(compiler, surfaceOf(n, "under")), {{0.3f, &ca}, {0.7f, &cb}}, kLayer);
            }

            // And of surface shaders, with opacities and emission.
            auto n = nodes;
            n["glow"] = {"ND_uniform_edf", {{"color", value({0.5f, 0.2f, 0.1f})}}};
            n["sa"] = {"ND_surface", {{"bsdf", link(an)}, {"edf", link("glow")}, {"opacity", value({0.8f})}, {"thin_walled", value({1.0f})}}};
            n["sb"] = {"ND_surface", {{"bsdf", link(bn)}, {"opacity", value({0.4f})}, {"thin_walled", value({1.0f})}}};
            for (const bool varying : {false, true})
            {
                n["mix"] = {"ND_mix_surfaceshader", {{"fg", link("sa")}, {"bg", link("sb")}, {"mix", varying ? link("varying") : value({0.3f})}}};
                ucr::NetworkDesc sa, sb, mixed;
                sa.nodes = sb.nodes = mixed.nodes = n;
                sa.surfaceNode = "sa";
                sb.surfaceNode = "sb";
                mixed.surfaceNode = "mix";
                const Light x = lightOf(compiler, sa), y = lightOf(compiler, sb), z = lightOf(compiler, mixed);
                compare((varying ? "varying mix of surfaces" : "mix of surfaces") + pair, z, {{0.3f, &x}, {0.7f, &y}});
                near("opacity of the mix of surfaces" + pair, z.opacity, 0.52f);
            }
        }
    }

    // What a top without its full weight leaves of the base is all of it.
    for (const char* cat : {"ND_dielectric_bsdf", "ND_sheen_bsdf", "ND_generalized_schlick_bsdf"})
        for (const char* base : {"diffuse", "copper", "plastic", "subsurface"})
        {
            auto n = nodes;
            const auto rough = std::string(cat) == "ND_sheen_bsdf" ? value({0.4f}) : value({0.16f, 0.16f});
            n["whole"] = {cat, {{"roughness", rough}}};
            n["part"] = {cat, {{"roughness", rough}, {"weight", value({0.4f})}}};
            for (const char* top : {"whole", "part"})
                n[std::string(top) + "-over"] = {"ND_layer_bsdf", {{"top", link(top)}, {"base", link(base)}}};
            const Light whole = lightOf(compiler, surfaceOf(n, "whole-over"));
            compare(std::string("0.4 of ") + cat + " over " + base, lightOf(compiler, surfaceOf(n, "part-over")),
                    {{0.4f, &whole}, {0.6f, &alone[base]}}, 0.05f);
        }

    // A layer reflects what its top does, and what the top does not reflect of its base's light: by the
    // directional albedos, as MaterialX has it.
    for (const char* top : {"plastic", "tinted", "schlick", "sheen"})
        for (const char* base : {"diffuse", "copper", "gold", "plastic", "schlick"})
        {
            auto n = nodes;
            n[top].inputs.erase("tint");  // which is not in what gets through
            n[top].inputs["weight"] = n[base].inputs["weight"] = value({1.0f});
            n["layer"] = {"ND_layer_bsdf", {{"top", link(top)}, {"base", link(base)}}};
            const bool metal = std::string(base) == "copper" || std::string(base) == "gold";
            for (const float z : {0.25f, 0.6f, 0.95f})
            {
                const ucr_float3 over = albedoOf(compiler, surfaceOf(n, top), z), under = albedoOf(compiler, surfaceOf(n, base), z),
                                 both = albedoOf(compiler, surfaceOf(n, "layer"), z);
                for (int c = 0; c < 3; ++c)
                {
                    const float expected = over[c] + (1.0f - std::max({over.x, over.y, over.z})) * under[c];
                    ++checks;
                    worstLayer = std::max(worstLayer, std::fabs(double(both[c] - expected)));
                    if (std::fabs(both[c] - expected) <= (!metal ? 0.06f : std::string(top) == "sheen" ? kMetalUnderSheen : kMetalUnder))
                        continue;
                    ++failures;
                    std::printf("FAIL %s over %s, cosine %g, channel %d: albedo %.3f, expected %.3f of %.3f and %.3f\n", top, base,
                                double(z), c, double(both[c]), double(expected), double(over[c]), double(under[c]));
                }
            }
        }

    // MaterialX's diffuse and sheen lobes that OpenPBR has no formula for (pbrlib's mx_microfacet_diffuse.glsl
    // and mx_microfacet_sheen.glsl): over all angles, or for the sheen at each, as much light as theirs.
    {
        constexpr double pi = 3.14159265358979;
        const auto plain = [](double r, double v, double l, double lv, double) {
            const double s = lv - l * v, r2 = r * r;
            return (1.0 - 0.5 * r2 / (r2 + 0.33) + 0.45 * r2 / (r2 + 0.09) * (s > 0.0 ? s / std::max(l, v) : 0.0)) * l / pi;
        };
        const auto burley = [](double r, double v, double l, double, double h) {
            const double lh2 = (l + v) * (l + v) / (4.0 * h * h), f = 2.0 * r * lh2 - 0.5;
            return (1.0 + f * std::pow(1.0 - l, 5.0)) * (1.0 + f * std::pow(1.0 - v, 5.0)) * l / pi;
        };
        const auto charlie = [](double r, double v, double l, double, double h) {
            return (2.0 + 1.0 / r) * std::pow(std::max(1.0 - h * h, 0.0), 0.5 / r) / (2.0 * pi) / (4.0 * (l + v - l * v)) * l;
        };
        const auto theirs = [&](const auto& f, double r, double v) {
            constexpr int kSide = 200;
            double sum = 0.0;
            for (int i = 0; i < kSide; ++i)
                for (int k = 0; k < kSide; ++k)
                {
                    const double l = (i + 0.5) / kSide, phi = 2.0 * pi * (k + 0.5) / kSide;
                    const double lv = l * v + std::sqrt((1.0 - l * l) * (1.0 - v * v)) * std::cos(phi);
                    sum += f(r, v, l, lv, (l + v) / std::sqrt(2.0 + 2.0 * lv));
                }
            return sum * 2.0 * pi / (kSide * kSide);
        };
        const auto lobe = [](const char* def, float roughness, float grey) {
            std::map<std::string, ucr::NetworkNode> n;
            n["lobe"] = {def, {{"color", value({grey, grey, grey})}, {"roughness", value({roughness})}}};
            return surfaceOf(n, "lobe");
        };
        const auto within = [&](const std::string& what, double got, double expected, double slack) {
            ++checks;
            if (std::fabs(got - expected) <= slack)
                return;
            ++failures;
            std::printf("FAIL %s: albedo %.3f, MaterialX's %.3f\n", what.c_str(), got, expected);
        };
        for (const float r : {0.1f, 0.3f, 0.6f, 1.0f})
        {
            const std::string at = " of roughness " + std::to_string(r).substr(0, 3);
            double sum[4] = {}, weights = 0.0;
            for (const float z : {0.1f, 0.3f, 0.5f, 0.7f, 0.9f})
            {
                weights += z;
                sum[0] += z * double(albedoOf(compiler, lobe("ND_oren_nayar_diffuse_bsdf", r, 0.8f), z).x);
                sum[1] += z * 0.8 * theirs(plain, r, z);
                sum[2] += z * double(albedoOf(compiler, lobe("ND_burley_diffuse_bsdf", r, 0.8f), z).x);
                sum[3] += z * 0.8 * theirs(burley, r, z);
                if (r >= 0.3f && z >= 0.3f)
                    within("sheen" + at + ", cosine " + std::to_string(z).substr(0, 3),
                           double(albedoOf(compiler, lobe("ND_sheen_bsdf", r, 1.0f), z).x), theirs(charlie, r, z), 0.025);
            }
            within("Oren-Nayar without compensation" + at, sum[0] / weights, sum[1] / weights, 0.01);
            within("Burley" + at, sum[2] / weights, sum[3] / weights, 0.01);
        }
    }

    // Metals reflect by their Fresnel curve: what one does over what a white one does with the same facets.
    {
        const auto rough = value({0.09f, 0.09f});
        const auto curve = [&](const char* name, const ucr::NetworkNode& node, const std::function<float(float, int)>& expected,
                               float slack) {
            auto n = nodes;
            n["white"] = {"ND_generalized_schlick_bsdf", {{"color0", value({1.0f, 1.0f, 1.0f})}, {"roughness", rough}}};
            n["this"] = node;
            n["this"].inputs["roughness"] = rough;
            std::vector<Directions> mirrored;
            const std::vector<float> cosines = {0.9f, 0.7f, 0.5f, 0.3f, 1.0f / 7.0f};
            for (const float z : cosines)
            {
                const float x = std::sqrt(1.0f - z * z);
                mirrored.push_back({ucr_make_float3(x, 0.0f, z), ucr_make_float3(-x, 0.0f, z)});
            }
            const Light all = lightOf(compiler, surfaceOf(n, "white"), false, nullptr, &mirrored),
                        some = lightOf(compiler, surfaceOf(n, "this"), false, nullptr, &mirrored);
            for (size_t i = 0; i < cosines.size(); ++i)
                for (int c = 0; c < 3; ++c)
                {
                    ++checks;
                    const float got = some.scattered[i][c] / all.scattered[i][c], want = expected(cosines[i], c);
                    if (some.known && std::fabs(got - want) <= slack)
                        continue;
                    ++failures;
                    std::printf("FAIL Fresnel of %s at a cosine of %g: %.3f, expected %.3f\n", name, double(cosines[i]),
                                double(got), double(want));
                }
        };
        const float copperN[3] = {0.2f, 0.92f, 1.1f}, copperK[3] = {3.9f, 2.4f, 2.1f};
        const float ironN[3] = {2.9f, 2.95f, 2.6f}, ironK[3] = {3.1f, 2.9f, 2.8f};
        const auto conductor = [](const float* n, const float* k) {
            return [n, k](float cosine, int c) {
                const double n2 = double(n[c]) * n[c], k2 = double(k[c]) * k[c], c2 = double(cosine) * cosine, s2 = 1.0 - c2;
                const double t0 = n2 - k2 - s2, ab = std::sqrt(t0 * t0 + 4.0 * n2 * k2), a = std::sqrt(0.5 * (ab + t0));
                const double rs = (ab + c2 - 2.0 * a * cosine) / (ab + c2 + 2.0 * a * cosine);
                const double t3 = c2 * ab + s2 * s2, t4 = 2.0 * a * cosine * s2;
                return float(0.5 * rs * (1.0 + (t3 - t4) / (t3 + t4)));
            };
        };
        curve("copper", {"ND_conductor_bsdf", {{"ior", value({0.2f, 0.92f, 1.1f})}, {"extinction", value({3.9f, 2.4f, 2.1f})}}},
              conductor(copperN, copperK), 0.03f);
        curve("iron", {"ND_conductor_bsdf", {{"ior", value({2.9f, 2.95f, 2.6f})}, {"extinction", value({3.1f, 2.9f, 2.8f})}}},
              conductor(ironN, ironK), 0.03f);
        // OpenPBR's metal has an exponent of 5: another is right at both ends and off between.
        const auto schlick = [](float c0, float c82, float c90, float exponent) {
            return [=](float cosine, int) {
                const auto mix = [&](float x) { return c0 + (c90 - c0) * std::pow(x, exponent); };
                const float a = mix(6.0f / 7.0f) * (1.0f - c82) * 7.0f / std::pow(6.0f / 7.0f, 6.0f);
                return mix(1.0f - cosine) - a * cosine * std::pow(1.0f - cosine, 6.0f);
            };
        };
        const auto of = [&](float c0, float c82, float c90, float exponent) {
            return ucr::NetworkNode{"ND_generalized_schlick_bsdf",
                                    {{"color0", value({c0, c0, c0})}, {"color82", value({c82, c82, c82})},
                                     {"color90", value({c90, c90, c90})}, {"exponent", value({exponent})}}};
        };
        curve("Schlick with an edge", of(0.8f, 0.7f, 1.0f, 5.0f), schlick(0.8f, 0.7f, 1.0f, 5.0f), 0.01f);
        curve("Schlick to grey", of(0.2f, 1.0f, 0.5f, 5.0f), schlick(0.2f, 1.0f, 0.5f, 5.0f), 0.01f);
        curve("a steeper Schlick", of(0.6f, 1.0f, 1.0f, 8.0f), schlick(0.6f, 1.0f, 1.0f, 8.0f), 0.05f);
    }

    // A retroreflective lobe is brightest back where the light comes from.
    for (const char* cat : {"ND_dielectric_bsdf", "ND_conductor_bsdf", "ND_generalized_schlick_bsdf"})
        for (const bool over : {false, true})
        {
            auto n = nodes;
            n["back"] = {cat, {{"retroreflective", value({1.0f})}, {"roughness", value({0.04f, 0.04f})}}};
            n["over"] = {"ND_layer_bsdf", {{"top", link("back")}, {"base", link("diffuse")}}};
            const float x = std::sqrt(1.0f - 0.49f);
            const std::vector<Directions> pairs = {{ucr_make_float3(x, 0.0f, 0.7f), ucr_make_float3(x, 0.0f, 0.7f)},
                                                   {ucr_make_float3(x, 0.0f, 0.7f), ucr_make_float3(-x, 0.0f, 0.7f)}};
            const Light light = lightOf(compiler, surfaceOf(n, over ? "over" : "back"), false, nullptr, &pairs);
            ++checks;
            if (light.known && light.scattered[0].x > 0.5f && light.scattered[0].x > 1.5f * light.scattered[1].x)
                continue;
            ++failures;
            std::printf("FAIL retroreflective %s: %g back, %g mirrored\n", cat, double(light.scattered[0].x),
                        double(light.scattered[1].x));
        }

    // The two sides of a Lama surface.
    {
        ucr::NetworkDesc net;
        net.nodes = nodes;
        net.nodes["s"] = {"ND_lama_surface", {{"materialFront", link("diffuse")}, {"materialBack", link("copper")}}};
        net.surfaceNode = "s";
        compare("front of a Lama surface", lightOf(compiler, net), {{1.0f, &alone["diffuse"]}});
        compare("back of a Lama surface", lightOf(compiler, net, true), {{1.0f, &alone["copper"]}});
        net.nodes["s"].inputs.erase("materialBack");
        compare("back of a Lama surface of one material", lightOf(compiler, net, true), {{1.0f, &alone["diffuse"]}});
    }

    // Mixes OpenPBR has itself take one surface.
    const auto partsOf = [&](const char* a, const char* b) {
        size_t parts = 0;
        lightOf(compiler, surfaceOf(with("n", {"ND_mix_bsdf", {{"fg", link(a)}, {"bg", link(b)}, {"mix", link("varying")}}}), "n"), false, &parts);
        return parts;
    };
    for (const auto& [a, b] : std::vector<std::pair<const char*, const char*>>{{"diffuse", "diffuse2"}, {"diffuse", "subsurface"}, {"gold", "gold"}})
        near(std::string("surfaces of a mix of ") + a + " and " + b, float(partsOf(a, b)), 1.0f);
    near("surfaces of a mix of diffuse and copper", float(partsOf("diffuse", "copper")), 2.0f);

    std::printf("closure sums: %d checks, %d failed, off by %.2g at most, layers by an albedo of %.2g\n", checks, failures, worst,
                worstLayer);
    return failures == 0 ? 0 : 1;
}
