// Material compiler tests (docs/ARCHITECTURE.md §8):
// - coverage: every MaterialX stdlib nodedef with a value output is compiled on its own; the
//   ones the compiler cannot implement are listed by category.
// - values: networks with constant inputs fold to a constant on the host, through the same
//   interpreter the kernels run, and are compared with values worked out by hand.
//
// Usage: material_tests <MaterialX libraries folder> [--list]
#include "material/compiler.h"
#include "kernel/material/material_eval.h"

#include <MaterialXCore/Document.h>
#include <MaterialXFormat/Util.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace mx = MaterialX;

namespace {

struct Resources final : ucr::MaterialResources
{
    uint32_t textureId(const std::string&, const std::string&) override { return 0; }
    uint32_t primvarId(const std::string& name) override
    {
        auto found = ids.find(name);
        if (found != ids.end())
            return found->second;
        return ids[name] = uint32_t(ids.size());
    }
    std::map<std::string, uint32_t> ids;
};

int typeWidth(const std::string& type)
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

// The open_pbr_surface input that shows a node's value: a float in specular_roughness (which
// nothing clamps), anything wider in base_color.
struct Probe
{
    const char* input;
    int slot;
};

Probe probeFor(int width)
{
    return width == 1 ? Probe{"specular_roughness", UCR_SLOT_SPECULAR_ROUGHNESS}
                      : Probe{"base_color", UCR_SLOT_BASE_COLOR};
}

ucr::NetworkDesc probeNetwork(const std::string& nodeDef, const std::string& output, int width)
{
    ucr::NetworkDesc network;
    network.nodes["n"].nodeDef = nodeDef;
    ucr::NetworkNode& surface = network.nodes["s"];
    surface.nodeDef = "ND_open_pbr_surface_surfaceshader";
    ucr::NetworkInput& in = surface.inputs[probeFor(width).input];
    in.upstreamNode = "n";
    in.upstreamOutput = output;
    network.surfaceNode = "s";
    return network;
}

ucr::ParamValue floats(std::initializer_list<float> v)
{
    ucr::ParamValue p;
    p.kind = ucr::ParamValue::Kind::Floats;
    p.floats = v;
    return p;
}

int failures = 0;
int checks = 0;

// Compiles nodeDef with the given constant inputs and compares its folded output.
void expect(const ucr::MaterialCompiler& compiler, const std::string& nodeDef,
            const std::map<std::string, ucr::ParamValue>& inputs, std::vector<float> expected,
            float tolerance = 1e-4f)
{
    ++checks;
    const int width = int(expected.size());
    ucr::NetworkDesc network = probeNetwork(nodeDef, "out", width);
    for (const auto& [name, value] : inputs)
        network.nodes["n"].inputs[name].value = value;
    Resources resources;
    ucr::CompiledMaterial result;
    compiler.compile(network, resources, &result);
    const int slot = probeFor(width).slot;
    bool ok = result.code.empty() && result.warnings.empty();
    for (int k = 0; k < width && k < 3; ++k)
        ok = ok && std::fabs(result.slots[slot + k] - expected[k]) <= tolerance;
    if (ok)
        return;
    ++failures;
    std::printf("FAIL %s: got", nodeDef.c_str());
    for (int k = 0; k < width && k < 3; ++k)
        std::printf(" %g", result.slots[slot + k]);
    std::printf(", expected");
    for (int k = 0; k < width && k < 3; ++k)
        std::printf(" %g", expected[k]);
    if (!result.code.empty())
        std::printf(" (not folded: %zu instructions)", result.code.size());
    for (const std::string& w : result.warnings)
        std::printf(" [%s]", w.c_str());
    std::printf("\n");
}

// The surface translations: slots of a surface node with the given inputs.
void expectSurface(const ucr::MaterialCompiler& compiler, const std::string& nodeDef,
                   const std::map<std::string, ucr::ParamValue>& inputs,
                   const std::map<int, float>& expected)
{
    ++checks;
    ucr::NetworkDesc network;
    network.nodes["s"].nodeDef = nodeDef;
    for (const auto& [name, value] : inputs)
        network.nodes["s"].inputs[name].value = value;
    network.surfaceNode = "s";
    Resources resources;
    ucr::CompiledMaterial result;
    const bool known = compiler.compile(network, resources, &result);
    bool ok = known && result.code.empty() && result.warnings.empty();
    for (const auto& [slot, value] : expected)
        ok = ok && std::fabs(result.slots[slot] - value) <= 1e-3f;
    if (ok)
        return;
    ++failures;
    std::printf("FAIL %s:", nodeDef.c_str());
    for (const auto& [slot, value] : expected)
        std::printf(" slot %d = %g (expected %g)", slot, result.slots[slot], value);
    for (const std::string& w : result.warnings)
        std::printf(" [%s]", w.c_str());
    std::printf("\n");
}

void valueTests(const ucr::MaterialCompiler& c)
{
    const float pi = 3.14159265f;
    expect(c, "ND_add_float", {{"in1", floats({1})}, {"in2", floats({2})}}, {3});
    expect(c, "ND_subtract_vector3", {{"in1", floats({1, 2, 3})}, {"in2", floats({3, 2, 1})}}, {-2, 0, 2});
    expect(c, "ND_multiply_color3FA", {{"in1", floats({0.5f, 1, 2})}, {"in2", floats({2})}}, {1, 2, 4});
    expect(c, "ND_divide_float", {{"in1", floats({1})}, {"in2", floats({4})}}, {0.25f});
    expect(c, "ND_modulo_float", {{"in1", floats({-1})}, {"in2", floats({3})}}, {2});
    expect(c, "ND_power_float", {{"in1", floats({2})}, {"in2", floats({3})}}, {8});
    expect(c, "ND_invert_float", {{"in", floats({0.25f})}}, {0.75f});
    expect(c, "ND_absval_vector3", {{"in", floats({-1, 2, -3})}}, {1, 2, 3});
    expect(c, "ND_floor_float", {{"in", floats({-1.5f})}}, {-2});
    expect(c, "ND_ceil_float", {{"in", floats({1.25f})}}, {2});
    expect(c, "ND_round_float", {{"in", floats({2.5f})}}, {3});
    expect(c, "ND_sign_float", {{"in", floats({-4})}}, {-1});
    expect(c, "ND_sqrt_float", {{"in", floats({9})}}, {3});
    expect(c, "ND_exp_float", {{"in", floats({1})}}, {2.7182818f});
    expect(c, "ND_ln_float", {{"in", floats({1})}}, {0});
    expect(c, "ND_sin_float", {{"in", floats({pi / 2})}}, {1});
    expect(c, "ND_atan2_float", {{"iny", floats({1})}, {"inx", floats({1})}}, {pi / 4});
    expect(c, "ND_clamp_float", {{"in", floats({3})}, {"low", floats({0})}, {"high", floats({1})}}, {1});
    expect(c, "ND_min_float", {{"in1", floats({3})}, {"in2", floats({2})}}, {2});
    expect(c, "ND_max_vector3", {{"in1", floats({1, 5, 3})}, {"in2", floats({2, 2, 2})}}, {2, 5, 3});
    expect(c, "ND_remap_float",
           {{"in", floats({0.5f})}, {"inlow", floats({0})}, {"inhigh", floats({1})},
            {"outlow", floats({2})}, {"outhigh", floats({4})}},
           {3});
    expect(c, "ND_smoothstep_float", {{"in", floats({0.25f})}, {"low", floats({0})}, {"high", floats({1})}},
           {0.15625f});
    expect(c, "ND_mix_color3", {{"fg", floats({1, 0, 0})}, {"bg", floats({0, 0, 1})}, {"mix", floats({0.25f})}},
           {0.25f, 0, 0.75f});
    expect(c, "ND_ifgreater_float",
           {{"value1", floats({2})}, {"value2", floats({1})}, {"in1", floats({5})}, {"in2", floats({7})}}, {5});
    expect(c, "ND_ifequal_float",
           {{"value1", floats({2})}, {"value2", floats({1})}, {"in1", floats({5})}, {"in2", floats({7})}}, {7});
    expect(c, "ND_dotproduct_vector3", {{"in1", floats({1, 2, 3})}, {"in2", floats({4, 5, 6})}}, {32});
    expect(c, "ND_crossproduct_vector3", {{"in1", floats({1, 0, 0})}, {"in2", floats({0, 1, 0})}}, {0, 0, 1});
    expect(c, "ND_normalize_vector3", {{"in", floats({3, 0, 4})}}, {0.6f, 0, 0.8f});
    expect(c, "ND_magnitude_vector3", {{"in", floats({3, 0, 4})}}, {5});
    expect(c, "ND_combine3_color3", {{"in1", floats({0.1f})}, {"in2", floats({0.2f})}, {"in3", floats({0.3f})}},
           {0.1f, 0.2f, 0.3f});
    expect(c, "ND_extract_color3", {{"in", floats({0.1f, 0.2f, 0.3f})}, {"index", floats({1})}}, {0.2f});
    expect(c, "ND_hsvtorgb_color3", {{"in", floats({0, 1, 1})}}, {1, 0, 0});
    expect(c, "ND_hsvtorgb_color3", {{"in", floats({1.0f / 3.0f, 1, 1})}}, {0, 1, 0});
    expect(c, "ND_rgbtohsv_color3", {{"in", floats({0, 0, 1})}}, {2.0f / 3.0f, 1, 1});
    expect(c, "ND_luminance_color3", {{"in", floats({1, 0, 0})}}, {0.2722287f, 0.2722287f, 0.2722287f});
    expect(c, "ND_burn_float", {{"fg", floats({0.5f})}, {"bg", floats({0.5f})}}, {0});
    expect(c, "ND_screen_float", {{"fg", floats({0.5f})}, {"bg", floats({0.5f})}}, {0.75f});
    expect(c, "ND_convert_float_color3", {{"in", floats({0.5f})}}, {0.5f, 0.5f, 0.5f});
    // Node graphs of the standard library, expanded down to native operations.
    expect(c, "ND_contrast_float", {{"in", floats({0.75f})}, {"amount", floats({2})}, {"pivot", floats({0.5f})}},
           {1.0f});
    expect(c, "ND_hsvadjust_color3", {{"in", floats({1, 0, 0})}, {"amount", floats({0.5f, 1, 1})}}, {0, 1, 1});
    expect(c, "ND_saturate_color3", {{"in", floats({1, 0, 0})}, {"amount", floats({0})}},
           {0.2722287f, 0.2722287f, 0.2722287f});
    // safepower keeps the sign of the base: sign(in1) * pow(abs(in1), in2).
    expect(c, "ND_safepower_float", {{"in1", floats({-2})}, {"in2", floats({2})}}, {-4});
    expect(c, "ND_distance_vector3", {{"in1", floats({1, 1, 1})}, {"in2", floats({1, 4, 5})}}, {5});

    // Surfaces.
    expectSurface(c, "ND_UsdPreviewSurface_surfaceshader", {},
                  {{UCR_SLOT_BASE_COLOR, 0.18f}, {UCR_SLOT_SPECULAR_ROUGHNESS, 0.5f},
                   {UCR_SLOT_SPECULAR_IOR, 1.5f}, {UCR_SLOT_BASE_METALNESS, 0.0f},
                   {UCR_SLOT_GEOMETRY_OPACITY, 1.0f}});
    expectSurface(c, "ND_UsdPreviewSurface_surfaceshader",
                  {{"useSpecularWorkflow", floats({1})}, {"specularColor", floats({0.04f, 0.04f, 0.04f})}},
                  {{UCR_SLOT_SPECULAR_IOR, 1.5f}, {UCR_SLOT_SPECULAR_COLOR, 1.0f}});
    expectSurface(c, "ND_UsdPreviewSurface_surfaceshader",
                  {{"opacity", floats({0.4f})}, {"opacityThreshold", floats({0.5f})}},
                  {{UCR_SLOT_GEOMETRY_OPACITY, 0.0f}});
    expectSurface(c, "ND_open_pbr_surface_surfaceshader", {},
                  {{UCR_SLOT_BASE_COLOR, 0.8f}, {UCR_SLOT_SPECULAR_ROUGHNESS, 0.3f},
                   {UCR_SLOT_COAT_IOR, 1.6f}});
    expectSurface(c, "ND_standard_surface_surfaceshader",
                  {{"metalness", floats({1})}, {"coat", floats({0.5f})}},
                  {{UCR_SLOT_BASE_METALNESS, 1.0f}, {UCR_SLOT_COAT_WEIGHT, 0.0f}});  // coat tints the metal
    expectSurface(c, "ND_standard_surface_surfaceshader", {{"coat", floats({0.5f})}},
                  {{UCR_SLOT_COAT_WEIGHT, 0.5f}});
    expectSurface(c, "ND_gltf_pbr_surfaceshader",
                  {{"base_color", floats({0.8f, 0.2f, 0.1f})}, {"metallic", floats({0.0f})},
                   {"roughness", floats({0.4f})}, {"iridescence", floats({0.5f})},
                   {"iridescence_thickness", floats({300.0f})}, {"alpha", floats({0.3f})},
                   {"alpha_mode", floats({1.0f})}, {"alpha_cutoff", floats({0.5f})}},
                  {{UCR_SLOT_BASE_COLOR, 0.8f}, {UCR_SLOT_BASE_METALNESS, 0.0f},
                   {UCR_SLOT_SPECULAR_ROUGHNESS, 0.4f}, {UCR_SLOT_THIN_FILM_WEIGHT, 0.5f},
                   {UCR_SLOT_THIN_FILM_THICKNESS, 0.3f}, {UCR_SLOT_GEOMETRY_OPACITY, 0.0f}});
    expectSurface(c, "ND_surface_unlit",
                  {{"emission", floats({2.5f})}, {"emission_color", floats({0.2f, 0.4f, 0.8f})},
                   {"opacity", floats({0.75f})}},
                  {{UCR_SLOT_BASE_WEIGHT, 0.0f}, {UCR_SLOT_SPECULAR_WEIGHT, 0.0f},
                   {UCR_SLOT_EMISSION_LUMINANCE, 2.5f}, {UCR_SLOT_EMISSION_COLOR + 2, 0.8f},
                   {UCR_SLOT_GEOMETRY_OPACITY, 0.75f}});

    // Noise. Perlin noise is zero on the lattice; one octave of fractal noise is noise.
    expect(c, "ND_noise3d_float", {{"position", floats({2, -3, 5})}}, {0});
    expect(c, "ND_noise2d_vector3", {{"texcoord", floats({4, 7})}}, {0, 0, 0});
    expect(c, "ND_noise3d_float", {{"position", floats({0.5f, 0.5f, 0.5f})}, {"pivot", floats({0.5f})}, {"amplitude", floats({0})}},
           {0.5f});
    {
        ucr::NetworkDesc a = probeNetwork("ND_noise3d_float", "out", 1);
        a.nodes["n"].inputs["position"].value = floats({1.3f, 2.7f, -0.4f});
        ucr::NetworkDesc b = probeNetwork("ND_fractal3d_float", "out", 1);
        b.nodes["n"].inputs["position"].value = floats({1.3f, 2.7f, -0.4f});
        b.nodes["n"].inputs["octaves"].value = floats({1});
        Resources res;
        ucr::CompiledMaterial ra, rb;
        c.compile(a, res, &ra);
        c.compile(b, res, &rb);
        ++checks;
        const float na = ra.slots[UCR_SLOT_SPECULAR_ROUGHNESS], nb = rb.slots[UCR_SLOT_SPECULAR_ROUGHNESS];
        if (na != nb || na == 0.0f || std::fabs(na) > 1.0f)
        {
            ++failures;
            std::printf("FAIL noise3d %g vs fractal3d %g\n", na, nb);
        }
    }
    // A feature point sits in every cell: jitter 0 puts it at the centre.
    expect(c, "ND_worleynoise2d_float", {{"texcoord", floats({3.5f, 1.5f})}, {"jitter", floats({0})}}, {0});
    expect(c, "ND_worleynoise3d_float", {{"position", floats({3.5f, 1.5f, 2.0f})}, {"jitter", floats({0})}}, {0.5f});
    expect(c, "ND_cellnoise2d_float", {{"texcoord", floats({3.2f, 1.7f})}}, {0}, 2.0f);  // in range

    // Geometry and colour.
    expect(c, "ND_rotate3d_vector3", {{"in", floats({1, 0, 0})}, {"amount", floats({90})}, {"axis", floats({0, 0, 1})}},
           {0, -1, 0});  // MaterialX rotates row vectors: v' = v * M
    expect(c, "ND_blackbody", {{"temperature", floats({6504})}}, {1.0f, 1.0f, 1.0f}, 0.06f);
    expect(c, "ND_over_color4", {{"fg", floats({1, 0, 0, 0.5f})}, {"bg", floats({0, 0, 1, 1})}}, {1, 0, 0.5f});
    expect(c, "ND_acescg_to_lin_rec709_color3", {{"in", floats({1, 1, 1})}}, {1, 1, 1}, 1e-3f);
    expect(c, "ND_roughness_anisotropy", {{"roughness", floats({0.5f})}, {"anisotropy", floats({0})}}, {0.25f, 0.25f});
}

// Runtime tests for time/frame separation, register-pressure DAGs (>48 live regs),
// compileDisplacement, and compileVolume.
void extraCompilerTests(const ucr::MaterialCompiler& c)
{
    struct EvalEnv
    {
        float frame = 48.0f;
        float st[2] = {0.5f, 0.5f};
        uint32_t stId = ~0u;
        std::vector<float> pvs;
        bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
        bool primvar(uint32_t id, float* out)
        {
            if (id == stId)
            {
                out[0] = st[0]; out[1] = st[1]; out[2] = out[3] = 0.0f;
                return true;
            }
            if (id >= pvs.size()) return false;
            out[0] = pvs[id]; out[1] = out[2] = out[3] = 0.0f;
            return true;
        }
        void position(uint32_t, float* o) { o[0] = o[1] = o[2] = o[3] = 0.0f; }
        void normal(uint32_t, float* o) { o[0] = 0; o[1] = 0; o[2] = 1; o[3] = 0; }
        void tangent(uint32_t, float* o) { o[0] = 1; o[1] = 0; o[2] = 0; o[3] = 0; }
        void bitangent(uint32_t, float* o) { o[0] = 0; o[1] = 1; o[2] = 0; o[3] = 0; }
        void viewDirection(uint32_t, float* o) { o[0] = 0.48f; o[1] = -0.6f; o[2] = -0.64f; o[3] = 0; }
        float time() { return frame; }
        void transform(uint32_t, uint32_t, uint32_t, float*) {}
    };

    auto checkNear = [](const char* name, float got, float exp, float tol = 1e-4f) {
        ++checks;
        if (std::fabs(got - exp) > tol)
        {
            ++failures;
            std::printf("FAIL %s: got %g, expected %g\n", name, got, exp);
        }
    };
    auto checkBool = [](const char* name, bool ok) {
        ++checks;
        if (!ok)
        {
            ++failures;
            std::printf("FAIL %s\n", name);
        }
    };

    // 1. frame vs time(fps): at frame 48, frame == 48, time(24) == 2.0, time(30) == 1.6.
    auto runTimeNode = [&](const std::string& nd, float fps) -> float {
        ucr::NetworkDesc net = probeNetwork(nd, "out", 1);
        if (fps > 0.0f)
            net.nodes["n"].inputs["fps"].value = floats({fps});
        Resources res;
        ucr::CompiledMaterial mat;
        c.compile(net, res, &mat);
        EvalEnv env;
        float slots[UCR_SLOT_STORAGE];
        std::memcpy(slots, mat.slots, sizeof(slots));
        ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
        return slots[UCR_SLOT_SPECULAR_ROUGHNESS];
    };
    checkNear("frame_48", runTimeNode("ND_frame_float", 0.0f), 48.0f);
    checkNear("time_48_24fps", runTimeNode("ND_time_float", 24.0f), 2.0f);
    checkNear("time_48_30fps", runTimeNode("ND_time_float", 30.0f), 1.6f);

    // The normal is z and the view direction's z -0.64; both are what the node reads without inputs.
    checkNear("facingratio", runTimeNode("ND_facingratio_float", 0.0f), 0.64f);

    // 2. Register-pressure DAG: 64 simultaneously live varying primvars combined in reverse order
    //    so all 64 stay live across the first half of the program (>48 regs, tests 96-reg cap).
    {
        constexpr int kN = 64;
        ucr::NetworkDesc net;
        std::vector<float> vals(kN);
        for (int i = 0; i < kN; ++i)
        {
            vals[size_t(i)] = 0.01f * float(i + 1);
            ucr::NetworkNode& gp = net.nodes["gp_" + std::to_string(i)];
            gp.nodeDef = "ND_geompropvalue_float";
            gp.inputs["geomprop"].value.kind = ucr::ParamValue::Kind::String;
            gp.inputs["geomprop"].value.string = "v_" + std::to_string(i);
        }
        // Build chain that reads gp_0 .. gp_63 first (making all 64 live), then sums in reverse.
        // Force all 64 to be created before any final use by pairing (i) with (kN-1-i) after
        // computing a prefix product of 0..31 and then combining with 32..63 + 0..31 again.
        std::string acc = "gp_0";
        float expected = vals[0];
        for (int i = 1; i < kN; ++i)
        {
            const std::string addName = "add_" + std::to_string(i);
            ucr::NetworkNode& n = net.nodes[addName];
            n.nodeDef = "ND_add_float";
            n.inputs["in1"].upstreamNode = acc;
            n.inputs["in1"].upstreamOutput = "out";
            n.inputs["in2"].upstreamNode = "gp_" + std::to_string(i);
            n.inputs["in2"].upstreamOutput = "out";
            acc = addName;
            expected += vals[size_t(i)];
        }
        // Second pass reusing all 64 primvars in reverse order forces all 64 to stay live!
        for (int i = kN - 1; i >= 0; --i)
        {
            const std::string addName = "add2_" + std::to_string(i);
            ucr::NetworkNode& n = net.nodes[addName];
            n.nodeDef = "ND_add_float";
            n.inputs["in1"].upstreamNode = acc;
            n.inputs["in1"].upstreamOutput = "out";
            n.inputs["in2"].upstreamNode = "gp_" + std::to_string(i);
            n.inputs["in2"].upstreamOutput = "out";
            acc = addName;
            expected += vals[size_t(i)];
        }
        ucr::NetworkNode& surf = net.nodes["s"];
        surf.nodeDef = "ND_open_pbr_surface_surfaceshader";
        surf.inputs["specular_roughness"].upstreamNode = acc;
        surf.inputs["specular_roughness"].upstreamOutput = "out";
        net.surfaceNode = "s";

        Resources res;
        ucr::CompiledMaterial mat;
        c.compile(net, res, &mat);
        ++checks;
        if (!mat.warnings.empty() || mat.code.empty())
        {
            ++failures;
            std::printf("FAIL register_pressure_64: warnings=%zu code=%zu\n",
                        mat.warnings.size(), mat.code.size());
        }
        else
        {
            EvalEnv env;
            env.pvs.resize(res.ids.size(), 0.0f);
            for (int i = 0; i < kN; ++i)
                env.pvs[res.ids["v_" + std::to_string(i)]] = vals[size_t(i)];
            float slots[UCR_SLOT_STORAGE];
            std::memcpy(slots, mat.slots, sizeof(slots));
            ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
            checkNear("register_pressure_64", slots[UCR_SLOT_SPECULAR_ROUGHNESS], expected, 1e-3f);
        }
    }

    // 3. compileDisplacement (scalar & vector with scale).
    {
        ucr::NetworkDesc net;
        net.nodes["d"].nodeDef = "ND_displacement_float";
        net.nodes["d"].inputs["displacement"].value = floats({0.25f});
        net.nodes["d"].inputs["scale"].value = floats({2.0f});
        net.displacementNode = "d";
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compileDisplacement(net, res, &mat);
        ++checks;
        if (!ok || !mat.warnings.empty())
        {
            ++failures;
            std::printf("FAIL compileDisplacement scalar\n");
        }
        checkNear("displacement_scalar_n", mat.slots[2], 0.5f);
    }
    {
        ucr::NetworkDesc net;
        net.nodes["d"].nodeDef = "ND_displacement_vector3";
        net.nodes["d"].inputs["displacement"].value = floats({0.1f, -0.2f, 0.3f});
        net.nodes["d"].inputs["scale"].value = floats({3.0f});
        net.displacementNode = "d";
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compileDisplacement(net, res, &mat);
        ++checks;
        if (!ok || !mat.warnings.empty())
        {
            ++failures;
            std::printf("FAIL compileDisplacement vector3\n");
        }
        checkNear("displacement_vec_x", mat.slots[0], 0.3f);
        checkNear("displacement_vec_y", mat.slots[1], -0.6f);
        checkNear("displacement_vec_z", mat.slots[2], 0.9f);
    }

    // 4. compileVolume (anisotropic_vdf + absorption_vdf + uniform_edf + mix).
    {
        ucr::NetworkDesc net;
        net.nodes["v1"].nodeDef = "ND_anisotropic_vdf";
        net.nodes["v1"].inputs["absorption"].value = floats({0.2f, 0.4f, 0.6f});
        net.nodes["v1"].inputs["scattering"].value = floats({0.6f, 0.6f, 0.6f});
        net.nodes["v1"].inputs["anisotropy"].value = floats({0.5f});
        net.nodes["v2"].nodeDef = "ND_absorption_vdf";
        net.nodes["v2"].inputs["absorption"].value = floats({1.0f, 0.0f, 0.0f});
        net.nodes["vmix"].nodeDef = "ND_mix_vdf";
        net.nodes["vmix"].inputs["fg"].upstreamNode = "v1";
        net.nodes["vmix"].inputs["bg"].upstreamNode = "v2";
        net.nodes["vmix"].inputs["mix"].value = floats({0.25f});
        net.nodes["e"].nodeDef = "ND_uniform_edf";
        net.nodes["e"].inputs["color"].value = floats({1.5f, 0.5f, 0.25f});
        net.nodes["vol"].nodeDef = "ND_volume";
        net.nodes["vol"].inputs["vdf"].upstreamNode = "vmix";
        net.nodes["vol"].inputs["edf"].upstreamNode = "e";
        net.volumeNode = "vol";
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compileVolume(net, res, &mat);
        ++checks;
        if (!ok || !mat.warnings.empty())
        {
            ++failures;
            std::printf("FAIL compileVolume mix\n");
        }
        checkNear("volume_abs_r", mat.slots[UCR_VOLUME_SLOT_ABSORPTION + 0], 0.25f * 0.2f + 0.75f * 1.0f);
        checkNear("volume_abs_g", mat.slots[UCR_VOLUME_SLOT_ABSORPTION + 1], 0.25f * 0.4f);
        checkNear("volume_scat_r", mat.slots[UCR_VOLUME_SLOT_SCATTERING + 0], 0.25f * 0.6f);
        checkNear("volume_aniso", mat.slots[UCR_VOLUME_SLOT_ANISOTROPY], 0.5f);
        checkNear("volume_emit_r", mat.slots[UCR_VOLUME_SLOT_EMISSION + 0], 1.5f);
    }

    // 5. disney_principled surface translation onto OpenPBR 1.1.
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        ucr::NetworkNode& s = net.nodes["s"];
        s.nodeDef = "ND_disney_principled";
        s.inputs["baseColor"].value = floats({0.8f, 0.2f, 0.1f});
        s.inputs["metallic"].value = floats({0.25f});
        s.inputs["roughness"].value = floats({0.4f});
        s.inputs["specular"].value = floats({0.75f});
        s.inputs["specularTint"].value = floats({0.5f});
        s.inputs["sheen"].value = floats({0.6f});
        s.inputs["sheenTint"].value = floats({0.5f});
        s.inputs["clearcoat"].value = floats({0.8f});
        s.inputs["clearcoatGloss"].value = floats({0.7f});
        s.inputs["specTrans"].value = floats({0.3f});
        s.inputs["subsurface"].value = floats({0.2f});
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compile(net, res, &mat);
        checkBool("disney_principled_ok", ok && mat.warnings.empty());
        checkNear("disney_base_r", mat.slots[UCR_SLOT_BASE_COLOR + 0], 0.8f);
        checkNear("disney_metal", mat.slots[UCR_SLOT_BASE_METALNESS], 0.25f);
        checkNear("disney_spec_w", mat.slots[UCR_SLOT_SPECULAR_WEIGHT], 1.5f);
        checkNear("disney_spec_tint_r", mat.slots[UCR_SLOT_SPECULAR_COLOR + 0], 0.9f);
        checkNear("disney_coat_w", mat.slots[UCR_SLOT_COAT_WEIGHT], 0.8f);
        checkNear("disney_coat_r", mat.slots[UCR_SLOT_COAT_ROUGHNESS], 0.3f);
        checkNear("disney_fuzz_w", mat.slots[UCR_SLOT_FUZZ_WEIGHT], 0.6f);
        checkNear("disney_trans_w", mat.slots[UCR_SLOT_TRANSMISSION_WEIGHT], 0.3f);
        checkNear("disney_sss_w", mat.slots[UCR_SLOT_SUBSURFACE_WEIGHT], 0.2f);
    }

    // 6. Custom MaterialX BSDF closure graph (ND_surface over layer(dielectric, oren_nayar) + uniform_edf).
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "surf";
        auto& diff = net.nodes["diff"];
        diff.nodeDef = "ND_oren_nayar_diffuse_bsdf";
        diff.inputs["weight"].value = floats({0.9f});
        diff.inputs["color"].value = floats({0.2f, 0.5f, 0.7f});
        diff.inputs["roughness"].value = floats({0.3f});
        diff.inputs["energy_compensation"].value = floats({1.0f});  // which OpenPBR's has

        auto& spec = net.nodes["spec"];
        spec.nodeDef = "ND_dielectric_bsdf";
        spec.inputs["tint"].value = floats({1.0f, 0.9f, 0.8f});
        spec.inputs["ior"].value = floats({1.6f});
        spec.inputs["roughness"].value = floats({0.09f, 0.09f});

        auto& lay = net.nodes["lay"];
        lay.nodeDef = "ND_layer_bsdf";
        lay.inputs["top"].upstreamNode = "spec";
        lay.inputs["base"].upstreamNode = "diff";

        auto& edf = net.nodes["edf"];
        edf.nodeDef = "ND_uniform_edf";
        edf.inputs["color"].value = floats({0.5f, 0.25f, 0.1f});

        auto& surf = net.nodes["surf"];
        surf.nodeDef = "ND_surface";
        surf.inputs["bsdf"].upstreamNode = "lay";
        surf.inputs["edf"].upstreamNode = "edf";
        surf.inputs["opacity"].value = floats({0.75f});

        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compile(net, res, &mat);
        checkBool("bsdf_closure_ok", ok && mat.warnings.empty());
        checkNear("bsdf_base_w", mat.slots[UCR_SLOT_BASE_WEIGHT], 0.9f);
        checkNear("bsdf_base_g", mat.slots[UCR_SLOT_BASE_COLOR + 1], 0.5f);
        checkNear("bsdf_spec_w", mat.slots[UCR_SLOT_SPECULAR_WEIGHT], 1.0f);
        checkNear("bsdf_spec_r", mat.slots[UCR_SLOT_SPECULAR_ROUGHNESS], 0.3f);  // sqrt(0.09)
        checkNear("bsdf_spec_ior", mat.slots[UCR_SLOT_SPECULAR_IOR], 1.6f);
        checkNear("bsdf_emit_r", mat.slots[UCR_SLOT_EMISSION_COLOR + 0], 0.5f);
        checkNear("bsdf_opacity", mat.slots[UCR_SLOT_GEOMETRY_OPACITY], 0.75f);
    }

    // 6b. ND_add_bsdf reflects what both of its lobes do: weight * colour is the sum of theirs.
    {
        struct Lobe
        {
            float weight, color;
        };
        const auto sum = [&](const char* name, const char* nodeDef, const char* color, int weightSlot, int colorSlot,
                             Lobe a, Lobe b) {
            ucr::NetworkDesc net;
            net.surfaceNode = "surf";
            const auto lobe = [&](const char* node, Lobe l) {
                auto& n = net.nodes[node];
                n.nodeDef = nodeDef;
                n.inputs["weight"].value = floats({l.weight});
                n.inputs[color].value = floats({l.color, 0.5f * l.color, 0.0f});
            };
            lobe("a", a);
            lobe("b", b);
            auto& add = net.nodes["add"];
            add.nodeDef = "ND_add_bsdf";
            add.inputs["in1"].upstreamNode = "a";
            add.inputs["in2"].upstreamNode = "b";
            auto& surf = net.nodes["surf"];
            surf.nodeDef = "ND_surface";
            surf.inputs["bsdf"].upstreamNode = "add";
            Resources res;
            ucr::CompiledMaterial mat;
            checkBool((std::string(name) + "_ok").c_str(), c.compile(net, res, &mat) && mat.warnings.empty());
            const float expected = a.weight * a.color + b.weight * b.color;
            checkBool((std::string(name) + "_w").c_str(), mat.children.empty() && mat.slots[weightSlot] <= 1.0f);
            checkNear((std::string(name) + "_r").c_str(), mat.slots[weightSlot] * mat.slots[colorSlot], expected);
            checkNear((std::string(name) + "_g").c_str(), mat.slots[weightSlot] * mat.slots[colorSlot + 1],
                      0.5f * expected);
        };
        const auto diffuse = [&](const char* name, Lobe a, Lobe b) {
            sum(name, "ND_oren_nayar_diffuse_bsdf", "color", UCR_SLOT_BASE_WEIGHT, UCR_SLOT_BASE_COLOR, a, b);
        };
        const auto specular = [&](const char* name, Lobe a, Lobe b) {
            sum(name, "ND_dielectric_bsdf", "tint", UCR_SLOT_SPECULAR_WEIGHT, UCR_SLOT_SPECULAR_COLOR, a, b);
        };
        diffuse("add_halves", {0.5f, 0.4f}, {0.5f, 0.4f});
        diffuse("add_two_colors", {0.5f, 0.6f}, {0.25f, 0.2f});
        diffuse("add_whole", {1.0f, 0.4f}, {1.0f, 0.3f});  // the weights pass 1, the light does not
        diffuse("add_nothing", {0.0f, 0.4f}, {0.0f, 0.4f});
        specular("add_specular", {0.5f, 0.8f}, {0.25f, 0.4f});
    }

    // 7. UsdPreviewSurface explicit opacityMode="transparent" vs default stochastic cut-out.
    {
        auto compileUsdOpacity = [&](bool authorMode, const std::string& modeStr) {
            ucr::NetworkDesc net;
            net.surfaceNode = "s";
            auto& s = net.nodes["s"];
            s.nodeDef = "ND_UsdPreviewSurface_surfaceshader";
            s.inputs["opacity"].value = floats({0.3f});
            if (authorMode)
            {
                s.inputs["opacityMode"].value.kind = ucr::ParamValue::Kind::String;
                s.inputs["opacityMode"].value.string = modeStr;
            }
            Resources res;
            ucr::CompiledMaterial mat;
            c.compile(net, res, &mat);
            return mat;
        };
        ucr::CompiledMaterial defMat = compileUsdOpacity(false, "");
        checkNear("usd_opacity_default_cutout", defMat.slots[UCR_SLOT_GEOMETRY_OPACITY], 0.3f);
        checkNear("usd_opacity_default_trans", defMat.slots[UCR_SLOT_TRANSMISSION_WEIGHT], 0.0f);

        ucr::CompiledMaterial trMat = compileUsdOpacity(true, "transparent");
        checkNear("usd_opacity_transparent_opac", trMat.slots[UCR_SLOT_GEOMETRY_OPACITY], 1.0f);
        checkNear("usd_opacity_transparent_trans", trMat.slots[UCR_SLOT_TRANSMISSION_WEIGHT], 0.7f);
        checkNear("usd_opacity_transparent_tw", trMat.slots[UCR_SLOT_GEOMETRY_THIN_WALLED], 1.0f);
    }

    // 8. UsdUVTexture 2.2 rgba output on ND_UsdUVTexture_23.
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        auto& tex = net.nodes["tex"];
        tex.nodeDef = "ND_UsdUVTexture_23";
        tex.inputs["fallback"].value = floats({0.2f, 0.4f, 0.6f, 0.8f});
        auto& ext = net.nodes["ext"];
        ext.nodeDef = "ND_extract_color4";
        ext.inputs["in"].upstreamNode = "tex";
        ext.inputs["in"].upstreamOutput = "rgba";
        ext.inputs["index"].value = floats({3.0f});
        auto& s = net.nodes["s"];
        s.nodeDef = "ND_open_pbr_surface_surfaceshader";
        s.inputs["base_weight"].upstreamNode = "ext";
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compile(net, res, &mat);
        checkBool("usduvtex_rgba_ok", ok && mat.warnings.empty());
        checkNear("usduvtex_rgba_alpha", mat.slots[UCR_SLOT_BASE_WEIGHT], 0.8f);
    }

    // 9. gltf_pbr anisotropy_rotation rotates tangent around normal by pi/2.
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        auto& s = net.nodes["s"];
        s.nodeDef = "ND_gltf_pbr_surfaceshader";
        s.inputs["anisotropy_strength"].value = floats({0.8f});
        s.inputs["anisotropy_rotation"].value = floats({1.57079632679f});  // pi/2
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compile(net, res, &mat);
        checkBool("gltf_aniso_rot_ok", ok && mat.warnings.empty());
        float slots[UCR_SLOT_STORAGE];
        std::copy(mat.slots, mat.slots + UCR_SLOT_STORAGE, slots);
        EvalEnv env;
        if (!mat.code.empty())
            ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
        // EvalEnv has N=(0,0,1), T=(1,0,0), so rotating T by +pi/2 around N gives (0,1,0).
        checkNear("gltf_aniso_rot_tx", slots[UCR_SLOT_GEOMETRY_TANGENT + 0], 0.0f);
        checkNear("gltf_aniso_rot_ty", slots[UCR_SLOT_GEOMETRY_TANGENT + 1], 1.0f);
        checkNear("gltf_aniso_rot_tz", slots[UCR_SLOT_GEOMETRY_TANGENT + 2], 0.0f);
    }

    // 10. heighttonormal on a linear ramp height(u, v) = u gives exact analytical normal.
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        auto& ramp = net.nodes["ramp"];
        ramp.nodeDef = "ND_ramplr_float";
        ramp.inputs["valuel"].value = floats({0.0f});
        ramp.inputs["valuer"].value = floats({16.0f});  // dH/du = 16 -> dH/du * (1/16) = 1.0
        auto& h2n = net.nodes["h2n"];
        h2n.nodeDef = "ND_heighttonormal_vector3";
        h2n.inputs["in"].upstreamNode = "ramp";
        h2n.inputs["scale"].value = floats({1.0f});
        auto& s = net.nodes["s"];
        s.nodeDef = "ND_open_pbr_surface_surfaceshader";
        s.inputs["base_color"].upstreamNode = "h2n";
        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compile(net, res, &mat);
        checkBool("heighttonormal_ok", ok && mat.warnings.empty());
        float slots[UCR_SLOT_STORAGE];
        std::copy(mat.slots, mat.slots + UCR_SLOT_STORAGE, slots);
        EvalEnv env;
        env.stId = res.ids.count("st") ? res.ids["st"] : ~0u;
        env.st[0] = 0.5f;
        env.st[1] = 0.5f;
        if (!mat.code.empty())
            ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
        // dH/du = 16, scale = 1 -> n = normalize(-1, 0, 1) = (-0.7071, 0, 0.7071) -> encoded (0.14645, 0.5, 0.85355)
        const float invSqrt2 = 0.70710678f;
        checkNear("h2n_nx", slots[UCR_SLOT_BASE_COLOR + 0], -invSqrt2 * 0.5f + 0.5f);
        checkNear("h2n_ny", slots[UCR_SLOT_BASE_COLOR + 1], 0.5f);
        checkNear("h2n_nz", slots[UCR_SLOT_BASE_COLOR + 2], invSqrt2 * 0.5f + 0.5f);
    }

    // 10b. The same ramp over coordinates read as a primvar: by name, by UsdPrimvarReader, and not called st.
    for (const auto& [nodeDef, input, primvar] : std::initializer_list<std::array<const char*, 3>>{
             {"ND_geompropvalue_vector2", "geomprop", "st"},
             {"ND_UsdPrimvarReader_vector2", "varname", "st"},
             {"ND_UsdPrimvarReader_vector2", "varname", "map1"}})
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        auto& uv = net.nodes["uv"];
        uv.nodeDef = nodeDef;
        uv.inputs[input].value.kind = ucr::ParamValue::Kind::String;
        uv.inputs[input].value.string = primvar;
        auto& ramp = net.nodes["ramp"];
        ramp.nodeDef = "ND_ramplr_float";
        ramp.inputs["valuel"].value = floats({0.0f});
        ramp.inputs["valuer"].value = floats({16.0f});
        ramp.inputs["texcoord"].upstreamNode = "uv";
        auto& h2n = net.nodes["h2n"];
        h2n.nodeDef = "ND_heighttonormal_vector3";
        h2n.inputs["in"].upstreamNode = "ramp";
        auto& s = net.nodes["s"];
        s.nodeDef = "ND_open_pbr_surface_surfaceshader";
        s.inputs["base_color"].upstreamNode = "h2n";
        Resources res;
        ucr::CompiledMaterial mat;
        const std::string name = std::string("h2n_") + nodeDef + "_" + primvar;
        checkBool((name + "_ok").c_str(), c.compile(net, res, &mat) && mat.warnings.empty());
        float slots[UCR_SLOT_STORAGE];
        std::copy(mat.slots, mat.slots + UCR_SLOT_STORAGE, slots);
        EvalEnv env;
        env.stId = res.ids.count(primvar) ? res.ids[primvar] : ~0u;
        env.st[0] = 0.5f;
        env.st[1] = 0.5f;
        if (!mat.code.empty())
            ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
        const float invSqrt2 = 0.70710678f;
        checkNear((name + "_nx").c_str(), slots[UCR_SLOT_BASE_COLOR + 0], -invSqrt2 * 0.5f + 0.5f);
        checkNear((name + "_ny").c_str(), slots[UCR_SLOT_BASE_COLOR + 1], 0.5f);
        checkNear((name + "_nz").c_str(), slots[UCR_SLOT_BASE_COLOR + 2], invSqrt2 * 0.5f + 0.5f);
    }

    // 11. Analytic numerical checks for the 3 MaterialX hair helper nodedefs.
    {
        // deon_hair_absorption_from_melanin
        ucr::NetworkDesc net = probeNetwork("ND_deon_hair_absorption_from_melanin", "absorption", 3);
        net.nodes["n"].inputs["melanin_concentration"].value = floats({0.8f});
        net.nodes["n"].inputs["melanin_redness"].value = floats({0.25f});
        net.nodes["n"].inputs["eumelanin_color"].value = floats({0.657704f, 0.498077f, 0.254107f});
        net.nodes["n"].inputs["pheomelanin_color"].value = floats({0.829444f, 0.67032f, 0.349938f});
        Resources res;
        ucr::CompiledMaterial mat;
        c.compile(net, res, &mat);
        const float mel = -std::log(0.2f);
        const float eu = mel * 0.75f, ph = mel * 0.25f;
        checkNear("deon_abs_x", mat.slots[UCR_SLOT_BASE_COLOR + 0], eu * (-std::log(0.657704f)) + ph * (-std::log(0.829444f)));
        checkNear("deon_abs_y", mat.slots[UCR_SLOT_BASE_COLOR + 1], eu * (-std::log(0.498077f)) + ph * (-std::log(0.67032f)));
        checkNear("deon_abs_z", mat.slots[UCR_SLOT_BASE_COLOR + 2], eu * (-std::log(0.254107f)) + ph * (-std::log(0.349938f)));
    }
    {
        // chiang_hair_absorption_from_color
        ucr::NetworkDesc net = probeNetwork("ND_chiang_hair_absorption_from_color", "absorption", 3);
        net.nodes["n"].inputs["color"].value = floats({0.45f, 0.22f, 0.11f});
        net.nodes["n"].inputs["azimuthal_roughness"].value = floats({0.35f});
        Resources res;
        ucr::CompiledMaterial mat;
        c.compile(net, res, &mat);
        const float bn = 0.35f, b2 = bn * bn, b4 = b2 * b2;
        const float bf = 5.969f - 0.215f * bn + 2.532f * b2 - 10.73f * b2 * bn + 5.574f * b4 + 0.245f * b4 * bn;
        auto sq = [bf](float v) { const float s = std::log(v) / bf; return s * s; };
        checkNear("chiang_abs_x", mat.slots[UCR_SLOT_BASE_COLOR + 0], sq(0.45f));
        checkNear("chiang_abs_y", mat.slots[UCR_SLOT_BASE_COLOR + 1], sq(0.22f));
        checkNear("chiang_abs_z", mat.slots[UCR_SLOT_BASE_COLOR + 2], sq(0.11f));
    }
    {
        // chiang_hair_roughness (R, TT, TRT)
        const float lr = 0.25f, ar = 0.4f;
        const float vr = 0.726f * lr + 0.812f * lr * lr + 3.7f * std::pow(lr, 20.0f);
        const float v = vr * vr;
        const float s = 0.265f * ar + 1.194f * ar * ar + 5.372f * std::pow(ar, 22.0f);
        auto evalHairRough = [&](const std::string& outName, float* rx, float* ry) {
            ucr::NetworkDesc net = probeNetwork("ND_chiang_hair_roughness", outName, 2);
            net.nodes["n"].inputs["longitudinal"].value = floats({lr});
            net.nodes["n"].inputs["azimuthal"].value = floats({ar});
            net.nodes["n"].inputs["scale_TT"].value = floats({0.5f});
            net.nodes["n"].inputs["scale_TRT"].value = floats({2.0f});
            Resources res;
            ucr::CompiledMaterial mat;
            c.compile(net, res, &mat);
            *rx = mat.slots[UCR_SLOT_BASE_COLOR + 0];
            *ry = mat.slots[UCR_SLOT_BASE_COLOR + 1];
        };
        float x = 0, y = 0;
        evalHairRough("roughness_R", &x, &y);
        checkNear("chiang_rough_R_x", x, v);
        checkNear("chiang_rough_R_y", y, s);
        evalHairRough("roughness_TT", &x, &y);
        checkNear("chiang_rough_TT_x", x, v * 0.25f);
        checkNear("chiang_rough_TT_y", y, s);
        evalHairRough("roughness_TRT", &x, &y);
        checkNear("chiang_rough_TRT_x", x, v * 4.0f);
        checkNear("chiang_rough_TRT_y", y, s);
    }

    // Whether light can meet something inside the material (UCR_MATERIAL_HAS_MEDIUM): a scene without such a
    // material has kernels without the code for it.
    {
        const struct
        {
            const char* what;
            float transmission, depth, subsurface;
            bool varyingDepth, medium;
        } cases[] = {{"opaque", 0.0f, 0.0f, 0.0f, false, false},
                     {"opaque with a depth", 0.0f, 2.0f, 0.0f, false, false},
                     {"glass tinted at its surface", 1.0f, 0.0f, 0.0f, false, false},
                     {"glass with a depth", 1.0f, 2.0f, 0.0f, false, true},
                     {"glass with a depth from its program", 1.0f, 0.0f, 0.0f, true, true},
                     {"subsurface", 0.0f, 0.0f, 0.5f, false, true}};
        for (const auto& k : cases)
        {
            ucr::NetworkDesc net;
            net.surfaceNode = "s";
            auto& s = net.nodes["s"];
            s.nodeDef = "ND_open_pbr_surface_surfaceshader";
            s.inputs["transmission_weight"].value = {ucr::ParamValue::Kind::Floats, {k.transmission}, {}};
            s.inputs["transmission_depth"].value = {ucr::ParamValue::Kind::Floats, {k.depth}, {}};
            s.inputs["subsurface_weight"].value = {ucr::ParamValue::Kind::Floats, {k.subsurface}, {}};
            if (k.varyingDepth)
            {
                net.nodes["uv"].nodeDef = "ND_texcoord_vector2";
                auto& noise = net.nodes["noise"];
                noise.nodeDef = "ND_noise2d_float";
                noise.inputs["texcoord"].upstreamNode = "uv";
                noise.inputs["texcoord"].upstreamOutput = "out";
                s.inputs["transmission_depth"].upstreamNode = "noise";
                s.inputs["transmission_depth"].upstreamOutput = "out";
            }
            Resources res;
            ucr::CompiledMaterial mat;
            const bool ok = c.compile(net, res, &mat);
            ++checks;
            if (!ok || ((mat.flags & UCR_MATERIAL_HAS_MEDIUM) != 0u) != k.medium)
            {
                ++failures;
                std::printf("FAIL medium of %s: flags=0x%x\n", k.what, mat.flags);
            }
        }
    }

    // Native Chiang hair BSDF compilation (ND_deon_hair_absorption_from_melanin +
    // ND_chiang_hair_roughness -> ND_chiang_hair_bsdf -> multiply -> ND_surface).
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        auto& mel = net.nodes["mel"];
        mel.nodeDef = "ND_deon_hair_absorption_from_melanin";
        mel.inputs["melanin_concentration"].value = {ucr::ParamValue::Kind::Floats, {0.5f}, {}};
        mel.inputs["melanin_redness"].value = {ucr::ParamValue::Kind::Floats, {0.3f}, {}};

        auto& rough = net.nodes["rough"];
        rough.nodeDef = "ND_chiang_hair_roughness";
        rough.inputs["longitudinal"].value = {ucr::ParamValue::Kind::Floats, {0.25f}, {}};
        rough.inputs["azimuthal"].value = {ucr::ParamValue::Kind::Floats, {0.35f}, {}};

        auto& hair = net.nodes["hair"];
        hair.nodeDef = "ND_chiang_hair_bsdf";
        hair.inputs["tint_R"].value = {ucr::ParamValue::Kind::Floats, {0.9f, 0.8f, 0.7f}, {}};
        hair.inputs["ior"].value = {ucr::ParamValue::Kind::Floats, {1.58f}, {}};
        hair.inputs["cuticle_angle"].value = {ucr::ParamValue::Kind::Floats, {0.52f}, {}};
        hair.inputs["absorption_coefficient"].upstreamNode = "mel";
        hair.inputs["absorption_coefficient"].upstreamOutput = "out";
        hair.inputs["roughness_R"].upstreamNode = "rough";
        hair.inputs["roughness_R"].upstreamOutput = "roughness_R";
        hair.inputs["roughness_TT"].upstreamNode = "rough";
        hair.inputs["roughness_TT"].upstreamOutput = "roughness_TT";
        hair.inputs["roughness_TRT"].upstreamNode = "rough";
        hair.inputs["roughness_TRT"].upstreamOutput = "roughness_TRT";

        auto& mul = net.nodes["mul"];
        mul.nodeDef = "ND_multiply_bsdfF";
        mul.inputs["in1"].upstreamNode = "hair";
        mul.inputs["in1"].upstreamOutput = "out";
        mul.inputs["in2"].value = {ucr::ParamValue::Kind::Floats, {0.5f}, {}};

        auto& s = net.nodes["s"];
        s.nodeDef = "ND_surface";
        s.inputs["bsdf"].upstreamNode = "mul";
        s.inputs["bsdf"].upstreamOutput = "out";

        Resources res;
        ucr::CompiledMaterial mat;
        const bool ok = c.compile(net, res, &mat);
        ++checks;
        if (!ok || !mat.warnings.empty() || (mat.flags & UCR_MATERIAL_HAIR) == 0u ||
            (mat.flags >> UCR_MATERIAL_FEATURE_SHIFT) != 0u)
        {
            ++failures;
            std::printf("FAIL chiang_hair_bsdf compile flags=0x%x warnings=%zu\n", mat.flags, mat.warnings.size());
        }
        checkNear("chiang_tint_R_r", mat.slots[UCR_HAIR_SLOT_TINT_R + 0], 0.45f);
        checkNear("chiang_tint_TT_r", mat.slots[UCR_HAIR_SLOT_TINT_TT + 0], 0.5f);
        checkNear("chiang_ior", mat.slots[UCR_HAIR_SLOT_IOR], 1.58f);
        checkNear("chiang_cuticle", mat.slots[UCR_HAIR_SLOT_CUTICLE_ANGLE], 0.52f);
        checkNear("chiang_opacity", mat.slots[UCR_SLOT_GEOMETRY_OPACITY], 1.0f);
        ++checks;
        if (!(mat.slots[UCR_HAIR_SLOT_ABSORPTION + 2] > mat.slots[UCR_HAIR_SLOT_ABSORPTION + 0] &&
              mat.slots[UCR_HAIR_SLOT_ABSORPTION + 0] > 0.1f))
        {
            ++failures;
            std::printf("FAIL chiang_melanin_absorption (%g,%g,%g)\n",
                        mat.slots[UCR_HAIR_SLOT_ABSORPTION + 0],
                        mat.slots[UCR_HAIR_SLOT_ABSORPTION + 1],
                        mat.slots[UCR_HAIR_SLOT_ABSORPTION + 2]);
        }
    }

    // UCR_OP_IMAGE LOD bias propagation from ND_tiledimage_color3 (uvtiling = 16 -> lodBias = +4.0).
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        auto& t = net.nodes["t"];
        t.nodeDef = "ND_tiledimage_color3";
        t.inputs["file"].value = {ucr::ParamValue::Kind::String, {}, "checker.png"};
        t.inputs["uvtiling"].value = {ucr::ParamValue::Kind::Floats, {16.0f, 16.0f}, {}};
        auto& s = net.nodes["s"];
        s.nodeDef = "ND_open_pbr_surface_surfaceshader";
        s.inputs["base_color"].upstreamNode = "t";
        s.inputs["base_color"].upstreamOutput = "out";
        Resources res;
        ucr::CompiledMaterial mat;
        c.compile(net, res, &mat);
        float foundBias = -999.0f;
        for (const UcrInstr& ins : mat.code)
            if (ucr_instr_opcode(ins) == UCR_OP_IMAGE)
                foundBias = ucr_instr_lod_bias(ins);
        checkNear("tiledimage_lod_bias", foundBias, 4.0f, 1e-4f);
    }
}

void near(const char* what, float got, float expected)
{
    ++checks;
    if (std::fabs(got - expected) <= 1e-4f)
        return;
    ++failures;
    std::printf("FAIL %s: got %g, expected %g\n", what, got, expected);
}

ucr::NetworkInput link(const std::string& node)
{
    ucr::NetworkInput in;
    in.upstreamNode = node;
    in.upstreamOutput = "out";
    return in;
}

// Shaders that pass others on, or mix them (docs/MATERIALX_COVERAGE_PLAN.md, phase 1).
void shaderNodeTests(const ucr::MaterialCompiler& c)
{
    const auto node = [](ucr::NetworkDesc* net, const char* name, const char* nodeDef) -> ucr::NetworkNode& {
        net->nodes[name].nodeDef = nodeDef;
        return net->nodes[name];
    };
    Resources res;
    ucr::CompiledMaterial mat;
    {
        // 0.25 * 3 * 2 along the normal, and 0.75 * (0.4, 0.8, 1.2).
        ucr::NetworkDesc net;
        net.displacementNode = "dot";
        node(&net, "dot", "ND_dot_displacementshader").inputs["in"] = link("mix");
        auto& mix = node(&net, "mix", "ND_mix_displacementshader");
        mix.inputs["fg"] = link("scalar");
        mix.inputs["bg"] = link("vector");
        mix.inputs["mix"].value = floats({0.25f});
        auto& scalar = node(&net, "scalar", "ND_displacement_float");
        scalar.inputs["displacement"].value = floats({3.0f});
        scalar.inputs["scale"].value = floats({2.0f});
        node(&net, "vector", "ND_displacement_vector3").inputs["displacement"].value = floats({0.4f, 0.8f, 1.2f});
        near("mix of displacements", c.compileDisplacement(net, res, &mat) ? 1.0f : 0.0f, 1.0f);
        near("mix of displacements, along the tangent", mat.slots[0], 0.3f);
        near("mix of displacements, along the bitangent", mat.slots[1], 0.6f);
        near("mix of displacements, along the normal", mat.slots[2], 2.4f);
    }
    {
        ucr::NetworkDesc net;
        net.volumeNode = "mix";
        auto& mix = node(&net, "mix", "ND_mix_volumeshader");
        mix.inputs["fg"] = link("a");
        mix.inputs["bg"] = link("b");
        mix.inputs["mix"].value = floats({0.25f});
        node(&net, "a", "ND_volume").inputs["vdf"] = link("haze");
        node(&net, "b", "ND_volume").inputs["edf"] = link("glow");
        auto& haze = node(&net, "haze", "ND_anisotropic_vdf");
        haze.inputs["scattering"].value = floats({4.0f, 2.0f, 1.0f});
        haze.inputs["anisotropy"].value = floats({0.5f});
        node(&net, "glow", "ND_uniform_edf").inputs["color"].value = floats({0.8f, 0.4f, 0.2f});
        near("mix of volumes", c.compileVolume(net, res, &mat) ? 1.0f : 0.0f, 1.0f);
        near("mix of volumes, scattering", mat.slots[UCR_VOLUME_SLOT_SCATTERING], 1.0f);
        near("mix of volumes, anisotropy", mat.slots[UCR_VOLUME_SLOT_ANISOTROPY], 0.5f);
        near("mix of volumes, emission", mat.slots[UCR_VOLUME_SLOT_EMISSION], 0.6f);
    }
    {
        ucr::NetworkDesc net;
        net.surfaceNode = "dot";
        node(&net, "dot", "ND_dot_surfaceshader").inputs["in"] = link("s");
        node(&net, "s", "ND_convert_color4_surfaceshader").inputs["in"].value = floats({0.7f, 0.5f, 0.3f, 0.4f});
        near("a colour as a surface", c.compile(net, res, &mat) ? 1.0f : 0.0f, 1.0f);
        near("a colour as a surface, emission", mat.slots[UCR_SLOT_EMISSION_COLOR], 0.7f);
        near("a colour as a surface, opacity", mat.slots[UCR_SLOT_GEOMETRY_OPACITY], 0.4f);
    }
    {
        // Lama's roughness is squared before MaterialX's BSDF, which takes alpha: ours is alpha's root.
        ucr::NetworkDesc net;
        net.surfaceNode = "s";
        node(&net, "s", "ND_surface").inputs["bsdf"] = link("metal");
        auto& metal = node(&net, "metal", "ND_lama_conductor");
        metal.inputs["reflectivity"].value = floats({0.9f, 0.6f, 0.3f});
        metal.inputs["roughness"].value = floats({0.4f});
        near("Lama's conductor", c.compile(net, res, &mat) ? 1.0f : 0.0f, 1.0f);
        near("Lama's conductor, metalness", mat.slots[UCR_SLOT_BASE_METALNESS], 1.0f);
        near("Lama's conductor, colour", mat.slots[UCR_SLOT_BASE_COLOR + 1], 0.6f);
        near("Lama's conductor, roughness", mat.slots[UCR_SLOT_SPECULAR_ROUGHNESS], 0.4f);
    }
}

void coverage(const ucr::MaterialCompiler& compiler, const mx::DocumentPtr& library, bool list)
{
    static const std::set<std::string> skipTypes = {
        "surfaceshader", "displacementshader", "volumeshader", "lightshader", "material",
        "BSDF", "EDF", "VDF", "matrix33", "matrix44", "string", "filename"};
    std::map<std::string, std::vector<std::string>> missing;  // category -> nodedefs
    std::set<std::string> categories;
    size_t total = 0, supported = 0;
    for (const mx::NodeDefPtr& def : library->getNodeDefs())
    {
        mx::OutputPtr output = def->getOutputs().empty() ? nullptr : def->getOutputs()[0];
        if (!output || skipTypes.count(output->getType()) || typeWidth(output->getType()) == 0)
            continue;
        ++total;
        categories.insert(def->getNodeString());
        ucr::NetworkDesc network =
            probeNetwork(def->getName(), output->getName(), typeWidth(output->getType()));
        Resources resources;
        ucr::CompiledMaterial result;
        compiler.compile(network, resources, &result);
        if (result.warnings.empty())
            ++supported;
        else
        {
            missing[def->getNodeString()].push_back(def->getName());
            if (list)
                for (const std::string& w : result.warnings)
                    std::printf("  %s: %s\n", def->getName().c_str(), w.c_str());
        }
    }
    std::printf("coverage: %zu of %zu nodedefs with value outputs (%zu of %zu categories)\n",
                supported, total, categories.size() - missing.size(), categories.size());
    std::printf("not covered:");
    for (const auto& [category, defs] : missing)
        std::printf(" %s(%zu)", category.c_str(), defs.size());
    std::printf("\n");
}

}  // namespace

// Matrices whose columns are primvars give what constant ones do, through every node of matrices.
void matrixTests(const ucr::MaterialCompiler& c)
{
    struct Env
    {
        std::vector<std::vector<float>> primvars;
        bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
        bool primvar(uint32_t id, float* o)
        {
            for (size_t k = 0; k < 4; ++k)
                o[k] = id < primvars.size() && k < primvars[id].size() ? primvars[id][k] : 0.0f;
            return id < primvars.size();
        }
        void position(uint32_t, float* o) { o[0] = o[1] = o[2] = o[3] = 0.0f; }
        void normal(uint32_t, float* o) { o[0] = o[1] = o[3] = 0.0f, o[2] = 1.0f; }
        void tangent(uint32_t, float* o) { o[1] = o[2] = o[3] = 0.0f, o[0] = 1.0f; }
        void bitangent(uint32_t, float* o) { o[0] = o[2] = o[3] = 0.0f, o[1] = 1.0f; }
        void viewDirection(uint32_t, float* o) { o[0] = o[1] = o[3] = 0.0f, o[2] = -1.0f; }
        float time() { return 0.0f; }
        void transform(uint32_t, uint32_t, uint32_t, float*) {}
    };
    const std::vector<float> values[2] = {{0.9f, 0.2f, -0.3f, 0.1f, 0.4f, 1.2f, 0.25f, -0.2f, 0.3f, -0.15f, 0.7f, 0.35f, 0.5f, 0.6f, -0.4f, 1.1f},
                                          {1.3f, -0.4f, 0.2f, 0.3f, 0.1f, 0.8f, 0.6f, 0.2f, -0.5f, 0.3f, 1.5f, -0.1f, 0.2f, 0.7f, 0.4f, 0.9f}};
    for (const size_t n : {size_t(3), size_t(4)})
        for (const std::string& what : {"add", "addF", "subtract", "subtractF", "multiply", "divide", "transpose", "invertmatrix", "determinant",
                                        "ifgreater", "ifgreatereq", "ifequal", "switch", "dot", "extract"})
        {
            const std::string type = n == 3 ? "matrix33" : "matrix44", column = n == 3 ? "vector3" : "vector4";
            // Columns that vary, or a matrix that does not; seen by rows as well, for the last of them.
            const auto result = [&](bool varying, bool turned) {
                ucr::NetworkDesc net;
                Resources res;
                Env env;
                const bool scalar = what == "determinant", vector = what == "extract", byFloat = what.back() == 'F';
                ucr::NetworkNode& node = net.nodes["n"];
                node.nodeDef = "ND_" + (byFloat ? what.substr(0, what.size() - 1) : what) + "_" + type + (byFloat ? "FA" : "");
                const bool one = what == "transpose" || what == "invertmatrix" || scalar || what == "dot" || vector;
                for (int m = 0; m < (one || byFloat ? 1 : 2); ++m)
                {
                    const std::string name = "m" + std::to_string(m);
                    ucr::NetworkInput& in = node.inputs[one ? "in" : "in" + std::to_string(m + 1)];
                    std::vector<float> all;
                    ucr::NetworkNode create;
                    create.nodeDef = "ND_creatematrix_" + column + "_" + type;
                    for (size_t k = 0; k < n; ++k)
                    {
                        const std::vector<float> v(values[m].begin() + long(4 * k), values[m].begin() + long(4 * k + n));
                        all.insert(all.end(), v.begin(), v.end());
                        const std::string p = name + "_" + std::to_string(k);
                        res.primvarId(p);
                        env.primvars.push_back(v);
                        net.nodes[p].nodeDef = "ND_geompropvalue_" + column;
                        net.nodes[p].inputs["geomprop"].value = {ucr::ParamValue::Kind::String, {}, p, {}};
                        create.inputs["in" + std::to_string(k + 1)] = link(p);
                    }
                    if (varying)
                    {
                        net.nodes[name] = create;
                        in = link(name);
                    }
                    else
                    {
                        in.value.kind = ucr::ParamValue::Kind::Floats;
                        in.value.floats = all;
                    }
                }
                if (byFloat)
                    node.inputs["in2"].value = floats({0.35f});
                if (what.rfind("if", 0) == 0)
                {
                    // By something that varies too.
                    res.primvarId("one");
                    env.primvars.push_back({1.0f});
                    if (varying)
                    {
                        net.nodes["one"].nodeDef = "ND_geompropvalue_float";
                        net.nodes["one"].inputs["geomprop"].value = {ucr::ParamValue::Kind::String, {}, "one", {}};
                        node.inputs["value1"] = link("one");
                    }
                    else
                        node.inputs["value1"].value = floats({1.0f});
                    node.inputs["value2"].value = floats({what == "ifgreatereq" ? 1.0f : 2.0f});
                }
                if (what == "switch")
                    node.inputs["which"].value = floats({1.0f});
                if (vector)
                    node.inputs["index"].value = floats({1.0f});
                std::string from = "n";
                if (!scalar && !vector)
                {
                    if (turned)
                    {
                        net.nodes["turned"].nodeDef = "ND_transpose_" + type;
                        net.nodes["turned"].inputs["in"] = link(from);
                        from = "turned";
                    }
                    net.nodes["on"].nodeDef = n == 3 ? "ND_transformmatrix_vector3" : "ND_transformmatrix_vector3M4";
                    net.nodes["on"].inputs["in"].value = floats({0.3f, 0.5f, 0.7f});
                    net.nodes["on"].inputs["mat"] = link(from);
                    from = "on";
                }
                net.nodes["color"].nodeDef = scalar ? "ND_convert_float_color3" : vector && n == 4 ? "ND_convert_vector4_color4" : "ND_convert_vector3_color3";
                net.nodes["color"].inputs["in"] = link(from);
                from = "color";
                if (vector && n == 4)
                {
                    net.nodes["three"].nodeDef = "ND_convert_color4_color3";
                    net.nodes["three"].inputs["in"] = link(from);
                    from = "three";
                }
                net.surfaceNode = "surface";
                net.nodes["surface"].nodeDef = "ND_open_pbr_surface_surfaceshader";
                net.nodes["surface"].inputs["base_color"] = link(from);
                ucr::CompiledMaterial mat;
                const bool known = c.compile(net, res, &mat) && mat.warnings.empty() && mat.code.empty() != varying;
                std::vector<float> slots(mat.slots, mat.slots + UCR_SLOT_STORAGE);
                if (!mat.code.empty())
                    ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots.data(), env);
                return std::vector<float>{slots[UCR_SLOT_BASE_COLOR], slots[UCR_SLOT_BASE_COLOR + 1], slots[UCR_SLOT_BASE_COLOR + 2],
                                          known ? 1.0f : 0.0f};
            };
            for (const bool turned : {false, true})
            {
                const std::vector<float> varying = result(true, turned), constant = result(false, turned);
                for (size_t k = 0; k < 4; ++k)
                    near((what + " of " + type + (turned ? ", transposed, " : ", ") + std::to_string(k)).c_str(), varying[k],
                         k == 3 ? 1.0f : constant[k]);
            }
        }
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: material_tests <MaterialX libraries folder> [--list]\n");
        return 2;
    }
    mx::DocumentPtr library = mx::createDocument();
    try
    {
        mx::loadLibraries({"stdlib", "pbrlib", "bxdf", "cmlib", "nprlib"}, mx::FileSearchPath(argv[1]), library);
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
    valueTests(compiler);
    extraCompilerTests(compiler);
    shaderNodeTests(compiler);
    matrixTests(compiler);
    coverage(compiler, library, argc > 2 && std::string(argv[2]) == "--list");
    std::printf("values: %d of %d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
