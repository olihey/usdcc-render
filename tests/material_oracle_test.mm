// Differential oracle for MaterialX evaluation:
//   Path A: MaterialCompiler constant-folded on host
//   Path B: MaterialCompiler unfolded bytecode executed on CPU (ucr_material_run)
//   Path C: MaterialCompiler unfolded bytecode executed on Metal GPU (ucr_material_run)
//   Path D: MaterialX's official MslShaderGenerator + MslRenderer (FP32 framebuffer)
//
// Evaluates every supported MaterialX stdlib/pbrlib/cmlib nodedef (all numeric outputs, all 4
// channels) plus an explicit battery of edge-case inputs.
//
// Usage: material_oracle_test <MaterialX libraries folder> <test_eval.metallib> [--verbose]
#include "material_cases.h"

#include "material/compiler.h"
#include "kernel/material/material_eval.h"

#include <MaterialXCore/Document.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXGenMsl/MslShaderGenerator.h>
#include <MaterialXGenShader/DefaultColorManagementSystem.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXRenderMsl/MslRenderer.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mx = MaterialX;

namespace {

struct TestJobGpu
{
    uint32_t codeOffset;
    uint32_t codeCount;
    uint32_t constOffset;
    uint32_t primvarOffset;
    uint32_t primvarCount;
    float timeCode;
    uint32_t pad0;
    uint32_t pad1;
    float initialSlots[UCR_SLOT_STORAGE];
};

struct TestCpuEnv
{
    const std::vector<Float4>* primvars = nullptr;
    float timeCode = 0.0f;

    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
    bool primvar(uint32_t id, float* out)
    {
        if (!primvars || id >= primvars->size())
            return false;
        const Float4& v = (*primvars)[id];
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
        return true;
    }
    void position(uint32_t space, float* out)
    {
        if (space == UCR_SPACE_OBJECT)
        {
            out[0] = 0.37f; out[1] = -0.61f; out[2] = 0.83f; out[3] = 0.0f;
        }
        else
        {
            out[0] = 1.37f; out[1] = -0.61f; out[2] = 2.83f; out[3] = 0.0f;
        }
    }
    void normal(uint32_t, float* out)
    {
        out[0] = 0.26726124f; out[1] = 0.53452248f; out[2] = 0.80178373f; out[3] = 0.0f;
    }
    void tangent(uint32_t, float* out)
    {
        out[0] = 0.96362411f; out[1] = -0.14824986f; out[2] = -0.22237479f; out[3] = 0.0f;
    }
    void bitangent(uint32_t, float* out)
    {
        out[0] = 0.0f; out[1] = 0.83205029f; out[2] = -0.55470020f; out[3] = 0.0f;
    }
    void viewDirection(uint32_t, float* out)
    {
        out[0] = 0.48f; out[1] = -0.6f; out[2] = -0.64f; out[3] = 0.0f;
    }
    float time() { return timeCode; }
    void transform(uint32_t, uint32_t, uint32_t, float*) {}
};

struct TestCase
{
    std::string label;
    std::string nodeDef;
    std::string outputName;
    std::string outputType;
    std::map<std::string, InputSpec> inputs;
    float tol = 1e-3f;
    bool expectFold = true;
    bool runMslOracle = true;
};

struct EvalResult
{
    bool foldedOk = false;
    float folded[4] = {};
    bool cpuOk = false;
    float cpu[4] = {};
    bool gpuOk = false;
    float gpu[4] = {};
    bool refOk = false;
    float ref[4] = {};
    std::string note;
};

float maxDiff(const float a[4], const float b[4], int width)
{
    float d = 0.0f;
    for (int k = 0; k < width; ++k)
    {
        if (std::isnan(a[k]) != std::isnan(b[k]))
            return 1e30f;
        if (std::isnan(a[k]) && std::isnan(b[k]))
            continue;
        const float diff = std::fabs(a[k] - b[k]);
        const float scale = std::max(1.0f, std::max(std::fabs(a[k]), std::fabs(b[k])));
        d = std::max(d, diff / scale);
    }
    return d;
}

std::string fmtVec(const float v[4], int w)
{
    std::ostringstream oss;
    oss << "(";
    for (int k = 0; k < w; ++k)
        oss << (k ? ", " : "") << std::setprecision(6) << v[k];
    oss << ")";
    return oss.str();
}

// Run all GPU unfolded jobs in a single Metal compute dispatch.
bool runGpuJobs(const std::string& metallibPath,
                const std::vector<TestJobGpu>& jobs,
                const std::vector<UcrInstr>& allCode,
                const std::vector<float>& allConsts,
                const std::vector<Float4>& allPrimvars,
                std::vector<float>* outSlots)
{
    @autoreleasepool
    {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device)
        {
            std::fprintf(stderr, "No Metal device available\n");
            return false;
        }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
        if (!lib)
        {
            std::fprintf(stderr, "Failed to load %s: %s\n", metallibPath.c_str(),
                         err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"ucr_test_eval_materials"];
        if (!fn)
        {
            std::fprintf(stderr, "Missing kernel ucr_test_eval_materials\n");
            return false;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso)
        {
            std::fprintf(stderr, "Failed to build pipeline: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        const uint32_t jobCount = uint32_t(jobs.size());
        if (jobCount == 0)
            return true;

        auto makeBuf = [&](const void* ptr, size_t bytes) -> id<MTLBuffer> {
            const size_t sz = std::max<size_t>(bytes, 16);
            id<MTLBuffer> buf = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
            if (ptr && bytes > 0)
                std::memcpy(buf.contents, ptr, bytes);
            return buf;
        };

        id<MTLBuffer> jobBuf = makeBuf(jobs.data(), jobs.size() * sizeof(TestJobGpu));
        id<MTLBuffer> codeBuf = makeBuf(allCode.data(), allCode.size() * sizeof(UcrInstr));
        id<MTLBuffer> constBuf = makeBuf(allConsts.data(), allConsts.size() * sizeof(float));
        id<MTLBuffer> pvBuf = makeBuf(allPrimvars.data(), allPrimvars.size() * sizeof(Float4));
        const size_t outBytes = size_t(jobCount) * UCR_SLOT_STORAGE * sizeof(float);
        id<MTLBuffer> outBuf = [device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:jobBuf offset:0 atIndex:0];
        [enc setBuffer:codeBuf offset:0 atIndex:1];
        [enc setBuffer:constBuf offset:0 atIndex:2];
        [enc setBuffer:pvBuf offset:0 atIndex:3];
        [enc setBuffer:outBuf offset:0 atIndex:4];
        [enc setBytes:&jobCount length:sizeof(jobCount) atIndex:5];
        const NSUInteger tg = std::min<NSUInteger>(64, pso.maxTotalThreadsPerThreadgroup);
        const NSUInteger groups = (jobCount + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
        {
            std::fprintf(stderr, "Metal command buffer failed\n");
            return false;
        }
        outSlots->resize(size_t(jobCount) * UCR_SLOT_STORAGE);
        std::memcpy(outSlots->data(), outBuf.contents, outBytes);
        return true;
    }
}

// Evaluate one test case with MaterialX's official MslShaderGenerator + MslRenderer.
bool evalMaterialXMsl(const mx::DocumentPtr& library,
                      mx::ShaderGeneratorPtr& generator,
                      mx::GenContext& context,
                      mx::MslRendererPtr& renderer,
                      mx::ImagePtr& captureImage,
                      const TestCase& tc,
                      float out[4],
                      std::string* errOut)
{
    try
    {
        mx::DocumentPtr doc = mx::createDocument();
        doc->importLibrary(library);

        mx::ConstNodeDefPtr def = doc->getNodeDef(tc.nodeDef);
        if (!def)
        {
            if (errOut) *errOut = "nodedef not found";
            return false;
        }

        mx::NodePtr node = doc->addNodeInstance(def, "test_node");
        int constIdx = 0;
        for (const auto& [name, spec] : tc.inputs)
        {
            mx::InputPtr decl = def->getActiveInput(name);
            mx::InputPtr in = node->addInput(name, spec.type);
            if (decl && decl->hasDefaultGeomPropString() && !spec.isString && !spec.isMatrix)
            {
                // Inputs with defaultgeomprop ignore literal values in MaterialXGenShader unless
                // explicitly connected to a node.
                mx::NodePtr cnode = doc->addNode("constant", "c_in_" + std::to_string(constIdx++), spec.type);
                cnode->setInputValue("value", formatValueString(spec.type, spec.floats), spec.type);
                in->setConnectedNode(cnode);
            }
            else if (spec.isString || spec.isMatrix)
                in->setValueString(spec.str);
            else
                in->setValueString(formatValueString(spec.type, spec.floats));
        }

        mx::OutputPtr output = doc->addOutput("test_out", tc.outputType);
        output->setConnectedNode(node);
        if (def->getOutputs().size() > 1 && !tc.outputName.empty())
            output->setOutputString(tc.outputName);

        mx::ShaderPtr shader = generator->generate("OracleShader", output, context);
        if (!shader)
        {
            if (errOut) *errOut = "shader generation returned null";
            return false;
        }
        renderer->getFramebuffer()->setEncodeSrgb(false);
        renderer->createProgram(shader);
        renderer->renderTextureSpace(mx::Vector2(0.0f, 0.0f), mx::Vector2(1.0f, 1.0f));
        renderer->captureImage(captureImage);
        const mx::Color4 px = captureImage->getTexelColor(1, 1);
        out[0] = px[0];
        out[1] = px[1];
        out[2] = px[2];
        out[3] = px[3];
        return true;
    }
    catch (const std::exception& e)
    {
        if (errOut) *errOut = e.what();
        return false;
    }
}

void addEdgeCases(std::vector<TestCase>* cases)
{
    auto add = [&](const std::string& label, const std::string& nodeDef, const std::string& outName,
                   const std::string& outType, std::map<std::string, InputSpec> ins, float tol = 1e-3f) {
        TestCase tc;
        tc.label = "edge:" + label;
        tc.nodeDef = nodeDef;
        tc.outputName = outName;
        tc.outputType = outType;
        tc.inputs = std::move(ins);
        tc.tol = tol;
        cases->push_back(std::move(tc));
    };
    auto f1 = [](float v) {
        InputSpec s; s.type = "float"; s.floats = {v}; return s;
    };
    auto i1 = [](int v) {
        InputSpec s; s.type = "integer"; s.floats = {float(v)}; return s;
    };
    auto v2 = [](float a, float b) {
        InputSpec s; s.type = "vector2"; s.floats = {a, b}; return s;
    };
    auto v3 = [](float a, float b, float c) {
        InputSpec s; s.type = "vector3"; s.floats = {a, b, c}; return s;
    };
    auto c3 = [](float a, float b, float c) {
        InputSpec s; s.type = "color3"; s.floats = {a, b, c}; return s;
    };
    auto c4 = [](float a, float b, float c, float d) {
        InputSpec s; s.type = "color4"; s.floats = {a, b, c, d}; return s;
    };
    auto str = [](const std::string& v) {
        InputSpec s; s.type = "string"; s.isString = true; s.str = v; return s;
    };

    // burn & dodge edge cases (fg == 0, fg == 1, bg == 0, bg == 1)
    add("burn_fg0", "ND_burn_float", "out", "float", {{"fg", f1(0.0f)}, {"bg", f1(0.5f)}, {"mix", f1(1.0f)}});
    add("burn_fg0_bg1", "ND_burn_float", "out", "float", {{"fg", f1(0.0f)}, {"bg", f1(1.0f)}, {"mix", f1(1.0f)}});
    add("burn_fg1", "ND_burn_float", "out", "float", {{"fg", f1(1.0f)}, {"bg", f1(0.3f)}, {"mix", f1(1.0f)}});
    add("dodge_fg1", "ND_dodge_float", "out", "float", {{"fg", f1(1.0f)}, {"bg", f1(0.5f)}, {"mix", f1(1.0f)}});
    add("dodge_fg1_bg0", "ND_dodge_float", "out", "float", {{"fg", f1(1.0f)}, {"bg", f1(0.0f)}, {"mix", f1(1.0f)}});
    add("dodge_fg0", "ND_dodge_float", "out", "float", {{"fg", f1(0.0f)}, {"bg", f1(0.3f)}, {"mix", f1(1.0f)}});

    // modulo with negative dividend / divisor
    add("mod_neg_a", "ND_modulo_float", "out", "float", {{"in1", f1(-1.25f)}, {"in2", f1(3.0f)}});
    add("mod_neg_b", "ND_modulo_float", "out", "float", {{"in1", f1(1.25f)}, {"in2", f1(-3.0f)}});
    add("mod_neg_both", "ND_modulo_float", "out", "float", {{"in1", f1(-1.25f)}, {"in2", f1(-3.0f)}});

    // round halfway cases
    for (float x : {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f})
        add("round_" + formatFloat(x), "ND_round_float", "out", "float", {{"in", f1(x)}});

    // smoothstep degenerate bounds
    add("smoothstep_eq_below", "ND_smoothstep_float", "out", "float", {{"in", f1(0.4f)}, {"low", f1(0.5f)}, {"high", f1(0.5f)}});
    add("smoothstep_eq_at", "ND_smoothstep_float", "out", "float", {{"in", f1(0.5f)}, {"low", f1(0.5f)}, {"high", f1(0.5f)}});
    add("smoothstep_eq_above", "ND_smoothstep_float", "out", "float", {{"in", f1(0.6f)}, {"low", f1(0.5f)}, {"high", f1(0.5f)}});
    add("smoothstep_inverted", "ND_smoothstep_float", "out", "float", {{"in", f1(0.5f)}, {"low", f1(0.8f)}, {"high", f1(0.2f)}});

    // safepower with negative base
    add("safepower_neg_even", "ND_safepower_float", "out", "float", {{"in1", f1(-2.0f)}, {"in2", f1(2.0f)}});
    add("safepower_neg_frac", "ND_safepower_float", "out", "float", {{"in1", f1(-2.0f)}, {"in2", f1(0.5f)}});
    add("safepower_zero", "ND_safepower_float", "out", "float", {{"in1", f1(0.0f)}, {"in2", f1(2.0f)}});

    // disjointover edge cases
    add("disjointover_sum_lt1", "ND_disjointover_color4", "out", "color4",
        {{"fg", c4(0.3f, 0.2f, 0.1f, 0.4f)}, {"bg", c4(0.1f, 0.4f, 0.2f, 0.3f)}, {"mix", f1(1.0f)}});
    add("disjointover_sum_gt1", "ND_disjointover_color4", "out", "color4",
        {{"fg", c4(0.3f, 0.2f, 0.1f, 0.7f)}, {"bg", c4(0.1f, 0.4f, 0.2f, 0.6f)}, {"mix", f1(1.0f)}});
    add("disjointover_ba0", "ND_disjointover_color4", "out", "color4",
        {{"fg", c4(0.3f, 0.2f, 0.1f, 0.7f)}, {"bg", c4(0.0f, 0.0f, 0.0f, 0.0f)}, {"mix", f1(1.0f)}});

    // unpremult with alpha == 0
    add("unpremult_a0", "ND_unpremult_color4", "out", "color4", {{"in", c4(0.5f, 0.2f, 0.1f, 0.0f)}});

    // rgbtohsv / hsvtorgb across all 6 hue sectors + gray + hue wrap
    add("rgbtohsv_gray", "ND_rgbtohsv_color3", "out", "color3", {{"in", c3(0.4f, 0.4f, 0.4f)}});
    add("rgbtohsv_zero", "ND_rgbtohsv_color3", "out", "color3", {{"in", c3(0.0f, 0.0f, 0.0f)}});
    for (int s = 0; s < 6; ++s)
    {
        const float h = (float(s) + 0.35f) / 6.0f;
        add("hsvtorgb_sector" + std::to_string(s), "ND_hsvtorgb_color3", "out", "color3",
            {{"in", c3(h, 0.75f, 0.9f)}});
    }
    add("hsvtorgb_neg_h", "ND_hsvtorgb_color3", "out", "color3", {{"in", c3(-0.25f, 0.8f, 0.9f)}});
    add("hsvtorgb_gt1_h", "ND_hsvtorgb_color3", "out", "color3", {{"in", c3(1.42f, 0.8f, 0.9f)}});

    // blackbody across full temperature range
    for (float k : {800.0f, 1500.0f, 2500.0f, 4000.0f, 6504.0f, 12000.0f, 25000.0f})
        add("blackbody_" + std::to_string(int(k)), "ND_blackbody", "out", "color3", {{"temperature", f1(k)}}, 5e-3f);

    // normalmap tangent space + zero fallback (MaterialX 1.39 ND_normalmap_vector2 is tangent-space only)
    add("normalmap_zero", "ND_normalmap_vector2", "out", "vector3",
        {{"in", v3(0.0f, 0.0f, 0.0f)}, {"scale", v2(0.8f, 1.3f)},
         {"normal", v3(0.26726124f, 0.53452248f, 0.80178373f)},
         {"tangent", v3(0.96362411f, -0.14824986f, -0.22237479f)},
         {"bitangent", v3(0.0f, 0.83205029f, -0.55470020f)}});
    add("normalmap_tangent", "ND_normalmap_vector2", "out", "vector3",
        {{"in", v3(0.7f, 0.25f, 0.9f)}, {"scale", v2(0.8f, 1.3f)},
         {"normal", v3(0.26726124f, 0.53452248f, 0.80178373f)},
         {"tangent", v3(0.96362411f, -0.14824986f, -0.22237479f)},
         {"bitangent", v3(0.0f, 0.83205029f, -0.55470020f)}});

    // worleynoise styles 0, 1, 2
    for (int st = 0; st <= 2; ++st)
    {
        add("worley2d_style" + std::to_string(st), "ND_worleynoise2d_float", "out", "float",
            {{"texcoord", v2(1.37f, 2.61f)}, {"jitter", f1(0.8f)}, {"style", i1(st)}});
        add("worley3d_style" + std::to_string(st), "ND_worleynoise3d_float", "out", "float",
            {{"position", v3(1.37f, 2.61f, -0.83f)}, {"jitter", f1(0.8f)}, {"style", i1(st)}});
    }

    // roughness_anisotropy negative/positive/high anisotropy
    for (float aniso : {-0.5f, 0.0f, 0.5f, 0.99f})
        add("rough_aniso_" + formatFloat(aniso), "ND_roughness_anisotropy", "out", "vector2",
            {{"roughness", f1(0.4f)}, {"anisotropy", f1(aniso)}});

    // Hair helpers & flake2d/flake3d explicit edge cases
    add("deon_hair_dark", "ND_deon_hair_absorption_from_melanin", "absorption", "vector3",
        {{"melanin_concentration", f1(0.8f)}, {"melanin_redness", f1(0.25f)},
         {"eumelanin_color", c3(0.657704f, 0.498077f, 0.254107f)},
         {"pheomelanin_color", c3(0.829444f, 0.67032f, 0.349938f)}});
    add("chiang_hair_abs", "ND_chiang_hair_absorption_from_color", "absorption", "vector3",
        {{"color", c3(0.45f, 0.22f, 0.11f)}, {"azimuthal_roughness", f1(0.35f)}});
    add("chiang_hair_rough_R", "ND_chiang_hair_roughness", "roughness_R", "vector2",
        {{"longitudinal", f1(0.25f)}, {"azimuthal", f1(0.4f)}, {"scale_TT", f1(0.5f)}, {"scale_TRT", f1(2.0f)}});
    add("chiang_hair_rough_TT", "ND_chiang_hair_roughness", "roughness_TT", "vector2",
        {{"longitudinal", f1(0.25f)}, {"azimuthal", f1(0.4f)}, {"scale_TT", f1(0.5f)}, {"scale_TRT", f1(2.0f)}});
    add("chiang_hair_rough_TRT", "ND_chiang_hair_roughness", "roughness_TRT", "vector2",
        {{"longitudinal", f1(0.25f)}, {"azimuthal", f1(0.4f)}, {"scale_TT", f1(0.5f)}, {"scale_TRT", f1(2.0f)}});
    add("flake2d_normal", "ND_flake2d", "flakenormal", "vector3",
        {{"size", f1(0.1f)}, {"roughness", f1(0.25f)}, {"coverage", f1(0.9f)},
         {"texcoord", v2(0.37f, 0.61f)},
         {"normal", v3(0.26726124f, 0.53452248f, 0.80178373f)},
         {"tangent", v3(0.96362411f, -0.14824986f, -0.22237479f)},
         {"bitangent", v3(0.0f, 0.83205029f, -0.55470020f)}});
    add("flake3d_normal", "ND_flake3d", "flakenormal", "vector3",
        {{"size", f1(0.1f)}, {"roughness", f1(0.25f)}, {"coverage", f1(0.9f)},
         {"position", v3(0.37f, -0.61f, 0.83f)},
         {"normal", v3(0.26726124f, 0.53452248f, 0.80178373f)},
         {"tangent", v3(0.96362411f, -0.14824986f, -0.22237479f)},
         {"bitangent", v3(0.0f, 0.83205029f, -0.55470020f)}});
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: material_oracle_test <MaterialX libraries folder> <test_eval.metallib> [--verbose]\n");
        return 2;
    }
    const std::string libPath = argv[1];
    const std::string metallibPath = argv[2];
    const bool verbose = argc > 3 && std::string(argv[3]) == "--verbose";

    mx::DocumentPtr library = mx::createDocument();
    try
    {
        mx::loadLibraries({"targets", "stdlib", "pbrlib", "bxdf", "cmlib", "nprlib"}, mx::FileSearchPath(libPath), library);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "cannot load MaterialX libraries: %s\n", e.what());
        return 2;
    }

    const ucr::MaterialCompiler compiler(library);

    // Categories that inherently depend on runtime scene geometry, textures, or time — we still
    // compile them for coverage, and test pure math/procedural/noise/color/compositing nodedefs
    // across all 4 paths.
    static const std::set<std::string> kSkipOracleCategories = {
        "position", "normal", "tangent", "bitangent", "texcoord", "geomcolor",
        "geompropvalue", "geompropvalueuniform", "time", "frame",
        "transformpoint", "transformvector", "transformnormal",
        "image", "tiledimage", "triplanarprojection", "UsdUVTexture",
        "UsdPrimvarReader", "ambientocclusion", "curvature", "viewdirection", "gooch_shade",
        "randomfloat", "randomcolor", "geomname",
        // Matrix outputs are skipped via skipTypes; these take filename/string/matrix dynamic inputs.
    };

    static const std::set<std::string> kSkipOutputTypes = {
        "surfaceshader", "displacementshader", "volumeshader", "lightshader", "material",
        "BSDF", "EDF", "VDF", "matrix33", "matrix44", "string", "filename"};

    // Expected unsupported categories (ratchet: 100% of value nodedefs must be supported).
    static const std::set<std::string> kKnownUnsupported = {};

    std::vector<TestCase> cases;
    std::set<std::string> unsupportedCategories;
    size_t totalValueDefs = 0, supportedValueDefs = 0;

    for (const mx::NodeDefPtr& def : library->getNodeDefs())
    {
        const std::vector<mx::OutputPtr> outputs = def->getActiveOutputs();
        if (outputs.empty())
            continue;
        bool hasNumericOutput = false;
        for (const mx::OutputPtr& o : outputs)
            if (!kSkipOutputTypes.count(o->getType()) && typeWidth(o->getType()) > 0)
                hasNumericOutput = true;
        if (!hasNumericOutput)
            continue;
        ++totalValueDefs;

        const std::string cat = def->getNodeString();
        // Quick compile check for coverage ratchet.
        const std::map<std::string, InputSpec> ins = chooseInputs(def);
        {
            const mx::OutputPtr& o0 = outputs[0];
            ucr::NetworkDesc net = buildProbeNetwork(def->getName(), o0->getName(), o0->getType(), ins, false, nullptr);
            Resources res;
            ucr::CompiledMaterial mat;
            compiler.compile(net, res, &mat);
            if (!mat.warnings.empty())
            {
                unsupportedCategories.insert(cat);
                continue;
            }
            ++supportedValueDefs;
        }

        if (kSkipOracleCategories.count(cat))
            continue;

        // Check whether any input is a filename or unsupported runtime-only type.
        bool hasFileInput = false;
        for (const mx::InputPtr& in : def->getActiveInputs())
            if (in->getType() == "filename")
                hasFileInput = true;
        if (hasFileInput)
            continue;

        for (const mx::OutputPtr& o : outputs)
        {
            if (kSkipOutputTypes.count(o->getType()) || typeWidth(o->getType()) == 0)
                continue;
            TestCase tc;
            tc.label = def->getName() + (outputs.size() > 1 ? ("." + o->getName()) : "");
            tc.nodeDef = def->getName();
            tc.outputName = o->getName();
            tc.outputType = o->getType();
            tc.inputs = ins;
            // Noise / blackbody / color transforms allow slightly wider float tolerance due to
            // transcendentals and fast-math.
            if (cat == "blackbody")
                tc.tol = 5e-3f;
            cases.push_back(std::move(tc));
        }
    }

    addEdgeCases(&cases);

    std::printf("coverage: %zu of %zu value nodedefs supported; testing %zu cases\n",
                supportedValueDefs, totalValueDefs, cases.size());

    // Step 1: Compile Path A (folded) and Path B (unfolded bytecode), run Path B on CPU,
    // and pack Path C jobs for Metal GPU.
    std::vector<EvalResult> results(cases.size());
    std::vector<TestJobGpu> gpuJobs;
    std::vector<size_t> gpuJobToCase;
    std::vector<UcrInstr> allCode;
    std::vector<float> allConsts;
    std::vector<Float4> allPrimvars;

    for (size_t i = 0; i < cases.size(); ++i)
    {
        const TestCase& tc = cases[i];
        EvalResult& r = results[i];
        const int w = typeWidth(tc.outputType);

        // Path A: folded
        {
            ucr::NetworkDesc net = buildProbeNetwork(tc.nodeDef, tc.outputName, tc.outputType, tc.inputs, false, nullptr);
            Resources res;
            ucr::CompiledMaterial mat;
            compiler.compile(net, res, &mat);
            if (mat.warnings.empty() && mat.code.empty())
            {
                r.foldedOk = true;
                readProbeSlots(mat.slots, w, r.folded);
            }
            else if (mat.warnings.empty())
            {
                // Some nodes (e.g. those reading default geomprops we didn't override) produce code.
                TestCpuEnv env;
                float slots[UCR_SLOT_STORAGE];
                std::memcpy(slots, mat.slots, sizeof(slots));
                ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
                r.foldedOk = true;
                readProbeSlots(slots, w, r.folded);
            }
            else
            {
                r.note = "fold warning: " + mat.warnings[0];
            }
        }

        // Path B & C: unfolded via primvars
        {
            std::map<std::string, Float4> pvMap;
            ucr::NetworkDesc net = buildProbeNetwork(tc.nodeDef, tc.outputName, tc.outputType, tc.inputs, true, &pvMap);
            Resources res;
            ucr::CompiledMaterial mat;
            compiler.compile(net, res, &mat);
            if (mat.warnings.empty())
            {
                std::vector<Float4> pvVec(res.names.size(), Float4{0, 0, 0, 0});
                for (size_t p = 0; p < res.names.size(); ++p)
                {
                    auto it = pvMap.find(res.names[p]);
                    if (it != pvMap.end())
                        pvVec[p] = it->second;
                }
                TestCpuEnv env;
                env.primvars = &pvVec;
                float slots[UCR_SLOT_STORAGE];
                std::memcpy(slots, mat.slots, sizeof(slots));
                if (!mat.code.empty())
                    ucr_material_run(mat.code.data(), uint32_t(mat.code.size()), mat.constants.data(), slots, env);
                r.cpuOk = true;
                readProbeSlots(slots, w, r.cpu);

                // Queue GPU job
                TestJobGpu job = {};
                job.codeOffset = uint32_t(allCode.size());
                job.codeCount = uint32_t(mat.code.size());
                job.constOffset = uint32_t(allConsts.size());
                job.primvarOffset = uint32_t(allPrimvars.size());
                job.primvarCount = uint32_t(pvVec.size());
                std::memcpy(job.initialSlots, mat.slots, sizeof(job.initialSlots));
                allCode.insert(allCode.end(), mat.code.begin(), mat.code.end());
                allConsts.insert(allConsts.end(), mat.constants.begin(), mat.constants.end());
                allPrimvars.insert(allPrimvars.end(), pvVec.begin(), pvVec.end());
                gpuJobs.push_back(job);
                gpuJobToCase.push_back(i);
            }
            else if (r.note.empty())
            {
                r.note = "unfold warning: " + mat.warnings[0];
            }
        }
    }

    // Step 2: Execute all Path C jobs in one Metal dispatch.
    std::vector<float> gpuOutSlots;
    if (!runGpuJobs(metallibPath, gpuJobs, allCode, allConsts, allPrimvars, &gpuOutSlots))
        return 1;
    for (size_t j = 0; j < gpuJobs.size(); ++j)
    {
        const size_t ci = gpuJobToCase[j];
        results[ci].gpuOk = true;
        readProbeSlots(gpuOutSlots.data() + j * UCR_SLOT_STORAGE,
                       typeWidth(cases[ci].outputType), results[ci].gpu);
    }

    // Step 3: Execute Path D (MaterialX official MslShaderGenerator + MslRenderer).
    mx::ShaderGeneratorPtr generator = mx::MslShaderGenerator::create();
    mx::GenContext context(generator);
    context.registerSourceCodeSearchPath(mx::FilePath(libPath).getParentPath());
    context.registerSourceCodeSearchPath(mx::FilePath(libPath));
    context.getOptions().hwSrgbEncodeOutput = false;
    context.getOptions().shaderInterfaceType = mx::SHADER_INTERFACE_REDUCED;
    mx::DefaultColorManagementSystemPtr cms =
        mx::DefaultColorManagementSystem::create(generator->getTarget());
    cms->loadLibrary(library);
    generator->setColorManagementSystem(cms);

    mx::MslRendererPtr renderer = mx::MslRenderer::create(4, 4, mx::Image::BaseType::FLOAT);
    renderer->initialize();
    mx::ImagePtr captureImage = mx::Image::create(4, 4, 4, mx::Image::BaseType::FLOAT);
    captureImage->createResourceBuffer();

    int refSkipped = 0;
    for (size_t i = 0; i < cases.size(); ++i)
    {
        if (!cases[i].runMslOracle)
            continue;
        std::string err;
        if (evalMaterialXMsl(library, generator, context, renderer, captureImage, cases[i], results[i].ref, &err))
            results[i].refOk = true;
        else
        {
            ++refSkipped;
            if (verbose)
                std::printf("  [oracle skip] %s: %s\n", cases[i].label.c_str(), err.c_str());
        }
    }

    // Step 4: Compare all paths and report failures.
    int foldVsCpuFail = 0, cpuVsGpuFail = 0, oursVsMslFail = 0, compileFail = 0;
    int oracleChecked = 0;
    for (size_t i = 0; i < cases.size(); ++i)
    {
        const TestCase& tc = cases[i];
        const EvalResult& r = results[i];
        const int w = typeWidth(tc.outputType);

        if (!r.foldedOk || !r.cpuOk || !r.gpuOk)
        {
            ++compileFail;
            std::printf("FAIL [compile] %s: %s\n", tc.label.c_str(), r.note.c_str());
            continue;
        }
        const float dFoldCpu = maxDiff(r.folded, r.cpu, w);
        if (dFoldCpu > 1e-4f)
        {
            ++foldVsCpuFail;
            std::printf("FAIL [fold vs cpu] %s: fold=%s cpu=%s diff=%g\n",
                        tc.label.c_str(), fmtVec(r.folded, w).c_str(), fmtVec(r.cpu, w).c_str(), dFoldCpu);
            std::map<std::string, Float4> pvMap;
            ucr::NetworkDesc net = buildProbeNetwork(tc.nodeDef, tc.outputName, tc.outputType, tc.inputs, true, &pvMap);
            Resources res;
            ucr::CompiledMaterial mat;
            compiler.compile(net, res, &mat);
            std::printf("%s", ucr::disassemble(mat).c_str());
        }
        const float dCpuGpu = maxDiff(r.cpu, r.gpu, w);
        if (dCpuGpu > 1e-4f)
        {
            ++cpuVsGpuFail;
            std::printf("FAIL [cpu vs gpu]  %s: cpu=%s gpu=%s diff=%g\n",
                        tc.label.c_str(), fmtVec(r.cpu, w).c_str(), fmtVec(r.gpu, w).c_str(), dCpuGpu);
        }
        if (r.refOk)
        {
            ++oracleChecked;
            const float dRef = maxDiff(r.cpu, r.ref, w);
            if (dRef > tc.tol)
            {
                ++oursVsMslFail;
                std::printf("FAIL [ours vs msl] %s: ours=%s msl=%s diff=%g (tol=%g)\n",
                            tc.label.c_str(), fmtVec(r.cpu, w).c_str(), fmtVec(r.ref, w).c_str(), dRef, tc.tol);
            }
            else if (verbose)
            {
                std::printf("ok   %s: ours=%s msl=%s diff=%g\n",
                            tc.label.c_str(), fmtVec(r.cpu, w).c_str(), fmtVec(r.ref, w).c_str(), dRef);
            }
        }
    }

    // Coverage ratchet: fail if any new unsupported category appeared.
    int regressionCats = 0;
    for (const std::string& cat : unsupportedCategories)
    {
        if (!kKnownUnsupported.count(cat))
        {
            ++regressionCats;
            std::printf("FAIL [coverage regression] category %s is no longer supported\n", cat.c_str());
        }
    }

    std::printf("\nSummary (%zu cases, %d checked against MaterialX MSL, %d oracle skipped):\n",
                cases.size(), oracleChecked, refSkipped);
    std::printf("  compile failures:        %d\n", compileFail);
    std::printf("  fold vs CPU bytecode:    %d failures\n", foldVsCpuFail);
    std::printf("  CPU vs Metal bytecode:   %d failures\n", cpuVsGpuFail);
    std::printf("  ours vs MaterialX MSL:   %d failures\n", oursVsMslFail);
    std::printf("  coverage regressions:    %d\n", regressionCats);

    const int totalFailures = compileFail + foldVsCpuFail + cpuVsGpuFail + oursVsMslFail + regressionCats;
    return totalFailures == 0 ? 0 : 1;
}
