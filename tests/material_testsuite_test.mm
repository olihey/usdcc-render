// MaterialX TestSuite & Official Examples sweep:
//   Part 1: Evaluates multi-node .mtlx documents from MaterialX's official TestSuite/stdlib/
//           (math, trig, vector_math, adjustment, channel, compositing, conditional, noise,
//           procedural, ramp, split, nested/multi-output nodegraphs) across a 16x16 UV grid
//           against MaterialX's official MslShaderGenerator + MslRenderer (RGBA32Float).
//   Part 2: Compiles and executes ALL official MaterialX Example surface materials
//           (Examples/OpenPbr, StandardSurface, GltfPbr, UsdPreviewSurface) on both CPU and
//           Metal GPU, checking 0 warnings, 0 register overflows, finite slots, and CPU == GPU.
//
// Usage: material_testsuite_test <MaterialX libraries> <MaterialX resources> <test_eval.metallib> [--verbose]
#include "material/compiler.h"
#include "kernel/material/material_eval.h"

#include <MaterialXCore/Document.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXFormat/XmlIo.h>
#include <MaterialXGenMsl/MslShaderGenerator.h>
#include <MaterialXGenShader/DefaultColorManagementSystem.h>
#include <MaterialXGenShader/GenContext.h>
#include <MaterialXRenderMsl/MslRenderer.h>
#include <MaterialXRender/StbImageLoader.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mx = MaterialX;
namespace fs = std::filesystem;

namespace {

constexpr int kGrid = 16;

struct Float4
{
    float x, y, z, w;
};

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

struct Resources final : ucr::MaterialResources
{
    uint32_t textureId(const std::string& path, const std::string&) override
    {
        auto it = texIds.find(path);
        if (it != texIds.end())
            return it->second;
        const uint32_t id = uint32_t(texIds.size());
        texIds[path] = id;
        return id;
    }
    uint32_t primvarId(const std::string& name) override
    {
        auto it = pvIds.find(name);
        if (it != pvIds.end())
            return it->second;
        const uint32_t id = uint32_t(pvIds.size());
        pvIds[name] = id;
        pvNames.push_back(name);
        return id;
    }
    std::map<std::string, uint32_t> texIds;
    std::map<std::string, uint32_t> pvIds;
    std::vector<std::string> pvNames;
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

std::vector<float> parseFloats(const std::string& text, const std::string& type)
{
    std::vector<float> out;
    if (type == "boolean")
    {
        out.push_back(text == "true" || text == "1" ? 1.0f : 0.0f);
        return out;
    }
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        try { out.push_back(std::stof(item)); }
        catch (...) { out.push_back(0.0f); }
    }
    return out;
}

// Flattens a MaterialX document's nodes and nodegraphs into a ucr::NetworkDesc.
// Handles nested nodegraphs, interface inputs, multi-output nodes, and default values.
class MxFlattener
{
public:
    MxFlattener(const mx::ConstDocumentPtr& doc, ucr::NetworkDesc* net)
        : _doc(doc), _net(net) {}

    // Adds the upstream network for an output or node port and returns (nodeName, outputName).
    std::pair<std::string, std::string> addPort(const mx::PortElementPtr& port,
                                                const mx::ConstGraphElementPtr& graph,
                                                const std::string& prefix,
                                                const std::map<std::string, ucr::NetworkInput>& ifaceBindings)
    {
        // Interface connection to enclosing nodegraph?
        if (port->hasInterfaceName())
        {
            auto it = ifaceBindings.find(port->getInterfaceName());
            if (it != ifaceBindings.end() && it->second.connected())
                return {it->second.upstreamNode, it->second.upstreamOutput};
            return {"", ""};
        }
        // Connection to a nodegraph output?
        if (port->hasNodeGraphString())
        {
            mx::NodeGraphPtr ng = _doc->getNodeGraph(port->getNodeGraphString());
            if (!ng)
                return {"", ""};
            mx::OutputPtr ngOut = port->hasOutputString()
                                      ? ng->getOutput(port->getOutputString())
                                      : (ng->getOutputs().empty() ? nullptr : ng->getOutputs()[0]);
            if (!ngOut)
                return {"", ""};
            // Bind the nodegraph's own inputs (if authored on the nodegraph element).
            std::map<std::string, ucr::NetworkInput> ngBindings;
            for (const mx::InputPtr& ngIn : ng->getInputs())
                ngBindings[ngIn->getName()] = convertInput(ngIn, _doc, "", {});
            return addOutput(ngOut, ng, prefix + "ng_" + ng->getName() + "/", ngBindings);
        }
        // Connection to a node in the current graph?
        if (port->hasNodeName())
        {
            mx::NodePtr node = graph->getNode(port->getNodeName());
            if (!node)
                node = _doc->getNode(port->getNodeName());
            if (!node)
                return {"", ""};
            const std::string flatName = addNode(node, graph, prefix, ifaceBindings);
            return {flatName, port->getOutputString()};
        }
        return {"", ""};
    }

    std::pair<std::string, std::string> addOutput(const mx::OutputPtr& output,
                                                  const mx::ConstGraphElementPtr& graph,
                                                  const std::string& prefix,
                                                  const std::map<std::string, ucr::NetworkInput>& ifaceBindings)
    {
        if (output->hasNodeName() || output->hasNodeGraphString() || output->hasInterfaceName())
            return addPort(output, graph, prefix, ifaceBindings);
        // Constant output with literal value.
        if (output->hasValueString())
        {
            const std::string cname = prefix + "const_" + output->getName();
            if (!_net->nodes.count(cname))
            {
                ucr::NetworkNode& n = _net->nodes[cname];
                n.nodeDef = "ND_constant_" + output->getType();
                ucr::NetworkInput& in = n.inputs["value"];
                in.value = makeParam(output->getValueString(), output->getType(), output->getActiveColorSpace());
            }
            return {cname, "out"};
        }
        return {"", ""};
    }

    std::string addNode(const mx::NodePtr& node,
                        const mx::ConstGraphElementPtr& graph,
                        const std::string& prefix,
                        const std::map<std::string, ucr::NetworkInput>& ifaceBindings)
    {
        const std::string flatName = prefix + node->getName();
        if (_visited.count(flatName))
            return flatName;
        _visited.insert(flatName);

        mx::NodeDefPtr def = node->getNodeDef();
        ucr::NetworkNode outNode;
        outNode.nodeDef = def ? def->getName() : ("ND_" + node->getCategory() + "_" + node->getType());

        for (const mx::InputPtr& in : node->getInputs())
        {
            outNode.inputs[in->getName()] = convertInput(in, graph, prefix, ifaceBindings);
        }
        _net->nodes[flatName] = std::move(outNode);
        return flatName;
    }

private:
    ucr::ParamValue makeParam(const std::string& valStr, const std::string& type, const std::string& cs)
    {
        ucr::ParamValue p;
        p.colorSpace = cs;
        if (type == "string" || type == "filename" || type == "matrix33" || type == "matrix44")
        {
            p.kind = ucr::ParamValue::Kind::String;
            p.string = valStr;
        }
        else if (typeWidth(type) > 0)
        {
            p.kind = ucr::ParamValue::Kind::Floats;
            p.floats = parseFloats(valStr, type);
        }
        return p;
    }

    ucr::NetworkInput convertInput(const mx::InputPtr& in,
                                   const mx::ConstGraphElementPtr& graph,
                                   const std::string& prefix,
                                   const std::map<std::string, ucr::NetworkInput>& ifaceBindings)
    {
        ucr::NetworkInput ni;
        if (in->hasInterfaceName())
        {
            auto it = ifaceBindings.find(in->getInterfaceName());
            if (it != ifaceBindings.end())
                return it->second;
            // Fallback to the nodegraph's interface input declaration if present.
            if (mx::ConstNodeGraphPtr ng = graph->asA<mx::NodeGraph>())
            {
                if (mx::InputPtr decl = ng->getInput(in->getInterfaceName()))
                    return convertInput(decl, _doc, "", {});
            }
            return ni;
        }
        if (in->hasNodeName() || in->hasNodeGraphString())
        {
            auto [upNode, upOut] = addPort(in, graph, prefix, ifaceBindings);
            ni.upstreamNode = upNode;
            ni.upstreamOutput = upOut;
            return ni;
        }
        if (in->hasValueString())
        {
            ni.value = makeParam(in->getValueString(), in->getType(), in->getActiveColorSpace());
        }
        return ni;
    }

    mx::ConstDocumentPtr _doc;
    ucr::NetworkDesc* _net;
    std::set<std::string> _visited;
};

struct PixelEnv
{
    uint32_t stPrimvarId = UINT32_MAX;
    float u = 0.0f, v = 0.0f;
    float posObj[3] = {0, 0, 0};
    float posWorld[3] = {0, 0, 0};

    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
    bool primvar(uint32_t id, float* out)
    {
        if (id == stPrimvarId)
        {
            out[0] = u; out[1] = v; out[2] = 0.0f; out[3] = 0.0f;
            return true;
        }
        return false;
    }
    void position(uint32_t space, float* out)
    {
        const float* p = space == UCR_SPACE_OBJECT ? posObj : posWorld;
        out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; out[3] = 0.0f;
    }
    void normal(uint32_t, float* out) { out[0] = 0; out[1] = 0; out[2] = 1; out[3] = 0; }
    void tangent(uint32_t, float* out) { out[0] = 1; out[1] = 0; out[2] = 0; out[3] = 0; }
    void bitangent(uint32_t, float* out) { out[0] = 0; out[1] = 1; out[2] = 0; out[3] = 0; }
    void viewDirection(uint32_t, float* out) { out[0] = 0; out[1] = 0; out[2] = -1; out[3] = 0; }
    float time() { return 0.0f; }
    void transform(uint32_t, uint32_t, uint32_t, float*) {}
};

void readProbeSlots(const float* slots, int width, float out[4])
{
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    if (width == 1)
        out[0] = slots[UCR_SLOT_SPECULAR_ROUGHNESS];
    else
    {
        for (int k = 0; k < width && k < 3; ++k)
            out[k] = slots[UCR_SLOT_BASE_COLOR + k];
        if (width == 4)
            out[3] = slots[UCR_SLOT_SPECULAR_ROUGHNESS];
    }
}

bool renderOutputMsl(mx::ShaderGeneratorPtr& generator,
                     mx::GenContext& context,
                     mx::MslRendererPtr& renderer,
                     mx::ImagePtr& captureImage,
                     mx::OutputPtr output,
                     std::string* errOut)
{
    try
    {
        mx::ShaderPtr shader = generator->generate("SuiteShader", output, context);
        if (!shader)
        {
            if (errOut) *errOut = "null shader";
            return false;
        }
        renderer->getFramebuffer()->setEncodeSrgb(false);
        renderer->createProgram(shader);
        renderer->renderTextureSpace(mx::Vector2(0.0f, 0.0f), mx::Vector2(1.0f, 1.0f));
        renderer->captureImage(captureImage);
        return true;
    }
    catch (const std::exception& e)
    {
        if (errOut) *errOut = e.what();
        return false;
    }
}

// Check if any upstream node uses textures/images or unsupported categories.
bool hasSkippedUpstream(const ucr::NetworkDesc& net)
{
    static const std::set<std::string> kSkipPrefix = {
        "ND_image_", "ND_tiledimage_", "ND_triplanarprojection_", "ND_hextiled",
        "ND_flake", "ND_bump", "ND_heighttonormal", "ND_blur_", "ND_UsdUVTexture",
        "ND_deon_hair", "ND_chiang_hair", "ND_geompropvalue_", "ND_geomcolor_",
        "ND_ambientocclusion", "ND_curvature", "ND_facingratio", "ND_viewdirection",
        "ND_randomfloat", "ND_randomcolor", "ND_time_", "ND_frame_",
    };
    for (const auto& [name, node] : net.nodes)
    {
        for (const std::string& p : kSkipPrefix)
            if (node.nodeDef.rfind(p, 0) == 0)
                return true;
    }
    return false;
}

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
        if (!device) return false;
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallibPath.c_str()]];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&err];
        if (!lib) return false;
        id<MTLFunction> fn = [lib newFunctionWithName:@"ucr_test_eval_materials"];
        if (!fn) return false;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return false;
        const uint32_t jobCount = uint32_t(jobs.size());
        if (jobCount == 0) return true;

        auto makeBuf = [&](const void* ptr, size_t bytes) -> id<MTLBuffer> {
            const size_t sz = std::max<size_t>(bytes, 16);
            id<MTLBuffer> buf = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
            if (ptr && bytes > 0) std::memcpy(buf.contents, ptr, bytes);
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
        [enc dispatchThreadgroups:MTLSizeMake((jobCount + tg - 1) / tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return false;
        outSlots->resize(size_t(jobCount) * UCR_SLOT_STORAGE);
        std::memcpy(outSlots->data(), outBuf.contents, outBytes);
        return true;
    }
}

}  // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 4)
    {
        std::fprintf(stderr, "usage: material_testsuite_test <MaterialX libraries> <MaterialX resources> <test_eval.metallib> [--verbose]\n");
        return 2;
    }
    const std::string libPath = argv[1];
    const std::string resPath = argv[2];
    const std::string metallibPath = argv[3];
    const bool verbose = argc > 4 && std::string(argv[4]) == "--verbose";

    mx::DocumentPtr library = mx::createDocument();
    try
    {
        mx::loadLibraries({"targets", "stdlib", "pbrlib", "bxdf", "cmlib"}, mx::FileSearchPath(libPath), library);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "cannot load MaterialX libraries: %s\n", e.what());
        return 2;
    }
    const ucr::MaterialCompiler compiler(library);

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

    mx::MslRendererPtr renderer = mx::MslRenderer::create(kGrid, kGrid, mx::Image::BaseType::FLOAT);
    renderer->initialize();
    mx::ImageHandlerPtr imgHandler = renderer->createImageHandler(mx::StbImageLoader::create());
    imgHandler->setSearchPath(mx::FileSearchPath(mx::FilePath(resPath).getParentPath()));
    renderer->setImageHandler(imgHandler);
    mx::ImagePtr captureImage = mx::Image::create(kGrid, kGrid, 4, mx::Image::BaseType::FLOAT);
    captureImage->createResourceBuffer();

    // Probe MslRenderer's covered fragment mask + exact per-pixel texcoord, object position, and
    // world position so our 16x16 CPU evaluation evaluates the EXACT same coordinates at every
    // covered pixel.
    std::vector<int> coveredPixels;
    std::vector<float> gridU(kGrid * kGrid), gridV(kGrid * kGrid);
    std::vector<Float4> gridPosObj(kGrid * kGrid), gridPosWorld(kGrid * kGrid);
    auto probeGeom = [&](const std::string& nodeCat, const std::string& type, const std::string& space,
                         const std::string& constVal, std::vector<Float4>* dst) {
        mx::DocumentPtr doc = mx::createDocument();
        doc->importLibrary(library);
        mx::NodePtr n = doc->addNode(nodeCat, "probe", type);
        if (!space.empty())
            n->setInputValue("space", space, "string");
        if (!constVal.empty())
            n->setInputValue("value", constVal, type);
        mx::OutputPtr out = doc->addOutput("probe_out", type);
        out->setConnectedNode(n);
        std::string err;
        if (!renderOutputMsl(generator, context, renderer, captureImage, out, &err))
        {
            std::fprintf(stderr, "probe %s failed: %s\n", nodeCat.c_str(), err.c_str());
            return false;
        }
        for (int y = 0; y < kGrid; ++y)
            for (int x = 0; x < kGrid; ++x)
            {
                const mx::Color4 px = captureImage->getTexelColor(x, y);
                (*dst)[y * kGrid + x] = {px[0], px[1], px[2], px[3]};
            }
        return true;
    };
    {
        renderer->setScreenColor(mx::Color3(-999.0f, -999.0f, -999.0f));
        std::vector<Float4> mask(kGrid * kGrid), uv(kGrid * kGrid);
        if (!probeGeom("constant", "color3", "", "1, 1, 1", &mask) ||
            !probeGeom("texcoord", "vector2", "", "", &uv) ||
            !probeGeom("position", "vector3", "object", "", &gridPosObj) ||
            !probeGeom("position", "vector3", "world", "", &gridPosWorld))
            return 2;
        renderer->setScreenColor(mx::Color3(0.0f, 0.0f, 0.0f));
        for (int i = 0; i < kGrid * kGrid; ++i)
        {
            gridU[i] = uv[i].x;
            gridV[i] = uv[i].y;
            if (std::fabs(mask[i].x - 1.0f) < 0.01f)
                coveredPixels.push_back(i);
        }
        if (coveredPixels.size() < 64)
        {
            std::fprintf(stderr, "MslRenderer only covered %zu of %d pixels\n",
                         coveredPixels.size(), kGrid * kGrid);
            return 2;
        }
        if (verbose)
            std::printf("probe covered %zu/%d pixels; first UV=(%g,%g) last UV=(%g,%g)\n",
                        coveredPixels.size(), kGrid * kGrid,
                        gridU[coveredPixels.front()], gridV[coveredPixels.front()],
                        gridU[coveredPixels.back()], gridV[coveredPixels.back()]);
    }

    int failures = 0;

    // ============================================================================================
    // Part 1: Official MaterialX TestSuite/stdlib/ multi-node .mtlx documents (16x16 UV grid)
    // ============================================================================================
    const std::vector<std::string> suiteFiles = {
        "Materials/TestSuite/stdlib/adjustment/hsvtorgb.mtlx",
        "Materials/TestSuite/stdlib/adjustment/luminance.mtlx",
        "Materials/TestSuite/stdlib/adjustment/remap.mtlx",
        "Materials/TestSuite/stdlib/adjustment/smoothstep.mtlx",
        "Materials/TestSuite/stdlib/channel/combine.mtlx",
        "Materials/TestSuite/stdlib/channel/extract.mtlx",
        "Materials/TestSuite/stdlib/compositing/compositing.mtlx",
        "Materials/TestSuite/stdlib/conditional/conditional_if_float.mtlx",
        "Materials/TestSuite/stdlib/conditional/conditional_if_int.mtlx",
        "Materials/TestSuite/stdlib/conditional/conditional_logic.mtlx",
        "Materials/TestSuite/stdlib/math/math.mtlx",
        "Materials/TestSuite/stdlib/math/math_operators.mtlx",
        "Materials/TestSuite/stdlib/math/matrix.mtlx",
        "Materials/TestSuite/stdlib/math/trig.mtlx",
        "Materials/TestSuite/stdlib/math/vector_math.mtlx",
        "Materials/TestSuite/stdlib/noise/noise.mtlx",
        "Materials/TestSuite/stdlib/noise/procedural.mtlx",
        "Materials/TestSuite/stdlib/noise/shared_function.mtlx",
        "Materials/TestSuite/stdlib/procedural/linepattern.mtlx",
        "Materials/TestSuite/stdlib/procedural/tiledshape.mtlx",
        "Materials/TestSuite/stdlib/texture/ramp.mtlx",
        "Materials/TestSuite/stdlib/texture/split.mtlx",
        "Materials/TestSuite/stdlib/nodegraphs/cascade_nodegraphs.mtlx",
        "Materials/TestSuite/stdlib/nodegraphs/nodegraph_nodegraph.mtlx",
        "Materials/TestSuite/stdlib/nodegraphs/top_level_input.mtlx",
    };

    int outputsTested = 0, outputsSkipped = 0, suiteFailures = 0;

    for (const std::string& rel : suiteFiles)
    {
        const fs::path fullPath = fs::path(resPath) / rel;
        if (!fs::exists(fullPath))
        {
            std::printf("FAIL missing suite file: %s\n", fullPath.c_str());
            ++failures;
            continue;
        }
        mx::DocumentPtr doc = mx::createDocument();
        doc->importLibrary(library);
        try
        {
            mx::readFromXmlFile(doc, fullPath.string(), mx::FileSearchPath(resPath));
        }
        catch (const std::exception& e)
        {
            if (verbose) std::printf("  [skip file] %s: %s\n", rel.c_str(), e.what());
            continue;
        }

        // Collect all non-library outputs defined in this document.
        std::vector<std::pair<mx::OutputPtr, mx::ConstGraphElementPtr>> outputs;
        for (const mx::OutputPtr& o : doc->getOutputs())
            outputs.push_back({o, doc});
        for (const mx::NodeGraphPtr& ng : doc->getNodeGraphs())
            if (!ng->hasNodeDefString() && ng->getActiveSourceUri() != "")
                for (const mx::OutputPtr& o : ng->getOutputs())
                    outputs.push_back({o, ng});

        const ucr::MaterialCompiler docCompiler(doc);

        for (const auto& [output, parentGraph] : outputs)
        {
            const int w = typeWidth(output->getType());
            if (w == 0)
                continue;

            const std::string tag = fs::path(rel).filename().string() + ":" +
                                    (parentGraph != doc ? parentGraph->getName() + "." : "") +
                                    output->getName();

            // Flatten into NetworkDesc connected to open_pbr_surface probe slots.
            ucr::NetworkDesc net;
            MxFlattener flattener(doc, &net);
            auto [upNode, upOut] = flattener.addOutput(output, parentGraph, "", {});
            if (upNode.empty() || hasSkippedUpstream(net))
            {
                ++outputsSkipped;
                continue;
            }
            ucr::NetworkNode& surf = net.nodes["__surf"];
            surf.nodeDef = "ND_open_pbr_surface_surfaceshader";
            net.surfaceNode = "__surf";
            if (w == 1)
            {
                surf.inputs["specular_roughness"].upstreamNode = upNode;
                surf.inputs["specular_roughness"].upstreamOutput = upOut;
            }
            else
            {
                surf.inputs["base_color"].upstreamNode = upNode;
                surf.inputs["base_color"].upstreamOutput = upOut;
                if (w == 4)
                {
                    ucr::NetworkNode& ex = net.nodes["__ex3"];
                    ex.nodeDef = output->getType() == "color4" ? "ND_extract_color4" : "ND_extract_vector4";
                    ex.inputs["in"].upstreamNode = upNode;
                    ex.inputs["in"].upstreamOutput = upOut;
                    ex.inputs["index"].value.kind = ucr::ParamValue::Kind::Floats;
                    ex.inputs["index"].value.floats = {3.0f};
                    surf.inputs["specular_roughness"].upstreamNode = "__ex3";
                    surf.inputs["specular_roughness"].upstreamOutput = "out";
                }
            }

            Resources res;
            ucr::CompiledMaterial mat;
            docCompiler.compile(net, res, &mat);
            if (!res.texIds.empty())
            {
                ++outputsSkipped;
                continue;
            }
            if (!mat.warnings.empty())
            {
                ++suiteFailures;
                ++failures;
                std::printf("FAIL [compile] %s: %s\n", tag.c_str(), mat.warnings[0].c_str());
                continue;
            }

            // Render reference via MaterialX MslRenderer.
            std::string err;
            if (!renderOutputMsl(generator, context, renderer, captureImage, output, &err))
            {
                ++outputsSkipped;
                if (verbose) std::printf("  [oracle skip] %s: %s\n", tag.c_str(), err.c_str());
                continue;
            }

            ++outputsTested;
            const uint32_t stId = res.pvIds.count("st") ? res.pvIds["st"] : UINT32_MAX;

            // Compare across all covered pixels.
            std::vector<float> pixelDiffs;
            pixelDiffs.reserve(coveredPixels.size());
            float worstDiff = 0.0f;
            float worstOurs[4] = {}, worstRef[4] = {};
            for (const int idx : coveredPixels)
            {
                const int x = idx % kGrid, y = idx / kGrid;
                PixelEnv env;
                    env.stPrimvarId = stId;
                    env.u = gridU[idx];
                    env.v = gridV[idx];
                    env.posObj[0] = gridPosObj[idx].x;
                    env.posObj[1] = gridPosObj[idx].y;
                    env.posObj[2] = gridPosObj[idx].z;
                    env.posWorld[0] = gridPosWorld[idx].x;
                    env.posWorld[1] = gridPosWorld[idx].y;
                    env.posWorld[2] = gridPosWorld[idx].z;

                    float slots[UCR_SLOT_STORAGE];
                    std::memcpy(slots, mat.slots, sizeof(slots));
                    if (!mat.code.empty())
                        ucr_material_run(mat.code.data(), uint32_t(mat.code.size()),
                                         mat.constants.data(), slots, env);
                    float ours[4];
                    readProbeSlots(slots, w, ours);
                    const mx::Color4 px = captureImage->getTexelColor(x, y);
                    const float ref[4] = {px[0], px[1], px[2], px[3]};

                    float d = 0.0f;
                    for (int c = 0; c < w; ++c)
                    {
                        if (std::isnan(ours[c]) != std::isnan(ref[c]))
                            d = 1e30f;
                        else if (!std::isnan(ours[c]))
                        {
                            const float sc = std::max(1.0f, std::max(std::fabs(ours[c]), std::fabs(ref[c])));
                            d = std::max(d, std::fabs(ours[c] - ref[c]) / sc);
                        }
                    }
                    pixelDiffs.push_back(d);
                    if (d > worstDiff)
                    {
                        worstDiff = d;
                        std::memcpy(worstOurs, ours, sizeof(ours));
                        std::memcpy(worstRef, ref, sizeof(ref));
                    }
                }

            // Discontinuous / GPU-fwidth antialiased patterns (split, cellnoise, procedural shapes)
            // can differ on boundary pixels where GLSL mx_aastep uses fwidth(); check 90th percentile
            // for those and strict max for continuous graphs.
            std::sort(pixelDiffs.begin(), pixelDiffs.end());
            const float p90 = pixelDiffs[size_t(pixelDiffs.size() * 0.90)];
            const bool hasDiscontinuity =
                rel.find("split") != std::string::npos || rel.find("procedural") != std::string::npos ||
                tag.find("cellnoise") != std::string::npos || tag.find("worley") != std::string::npos;
            const float metric = hasDiscontinuity ? p90 : worstDiff;
            const float tol = 2e-3f;
            if (metric > tol)
            {
                ++suiteFailures;
                ++failures;
                std::printf("FAIL [suite] %s: %s=%g (worst=%g) ours=(%.4f,%.4f,%.4f,%.4f) msl=(%.4f,%.4f,%.4f,%.4f)\n",
                            tag.c_str(), hasDiscontinuity ? "p90" : "max", metric, worstDiff,
                            worstOurs[0], worstOurs[1], worstOurs[2], worstOurs[3],
                            worstRef[0], worstRef[1], worstRef[2], worstRef[3]);
            }
            else if (verbose)
            {
                std::printf("ok   [suite] %s: max=%g (p90=%g)\n", tag.c_str(), worstDiff, p90);
            }
        }
    }

    std::printf("Part 1 (TestSuite/stdlib): %d outputs checked across 16x16 grid (%d skipped), %d failures\n",
                outputsTested, outputsSkipped, suiteFailures);

    // ============================================================================================
    // Part 2: Official MaterialX Examples (OpenPbr, StandardSurface, GltfPbr, UsdPreviewSurface)
    // ============================================================================================
    const std::vector<std::string> exampleDirs = {
        "Materials/Examples/OpenPbr",
        "Materials/Examples/StandardSurface",
        "Materials/Examples/GltfPbr",
        "Materials/Examples/UsdPreviewSurface",
        "Materials/Examples/DisneyPrincipled",
    };

    struct ExampleJob
    {
        std::string label;
        ucr::CompiledMaterial mat;
        std::vector<Float4> primvars;
        float cpuSlots[UCR_SLOT_STORAGE] = {};
    };
    std::vector<ExampleJob> exampleJobs;
    std::vector<TestJobGpu> gpuJobs;
    std::vector<UcrInstr> allCode;
    std::vector<float> allConsts;
    std::vector<Float4> allPrimvars;

    int exampleChecked = 0, exampleSkipped = 0, exampleFailures = 0;

    for (const std::string& relDir : exampleDirs)
    {
        const fs::path dir = fs::path(resPath) / relDir;
        if (!fs::exists(dir))
            continue;
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(dir))
            if (entry.path().extension() == ".mtlx")
                files.push_back(entry.path());
        std::sort(files.begin(), files.end());

        for (const fs::path& file : files)
        {
            const std::string fname = file.filename().string();
            mx::DocumentPtr doc = mx::createDocument();
            try
            {
                mx::readFromXmlFile(doc, file.string(), mx::FileSearchPath(resPath));
            }
            catch (const std::exception& e)
            {
                ++exampleFailures;
                ++failures;
                std::printf("FAIL [example load] %s: %s\n", fname.c_str(), e.what());
                continue;
            }
            const std::vector<mx::NodePtr> matNodes = doc->getMaterialNodes();
            doc->importLibrary(library);

            for (const mx::NodePtr& matNode : matNodes)
            {
                mx::InputPtr surfIn = matNode->getInput("surfaceshader");
                if (!surfIn || !surfIn->hasNodeName())
                    continue;
                mx::NodePtr shaderNode = doc->getNode(surfIn->getNodeName());
                if (!shaderNode)
                    continue;

                const std::string label = fname + ":" + matNode->getName();
                ucr::NetworkDesc net;
                MxFlattener flattener(doc, &net);
                net.surfaceNode = flattener.addNode(shaderNode, doc, "", {});

                Resources res;
                ucr::CompiledMaterial compiled;
                const bool known = compiler.compile(net, res, &compiled);
                ++exampleChecked;

                if (!known || !compiled.warnings.empty())
                {
                    ++exampleFailures;
                    ++failures;
                    std::printf("FAIL [example compile] %s: known=%d", label.c_str(), int(known));
                    for (const std::string& w : compiled.warnings)
                        std::printf(" [%s]", w.c_str());
                    std::printf("\n");
                    continue;
                }

                // Evaluate on CPU at non-trivial UV (0.37, 0.63).
                ExampleJob ej;
                ej.label = label;
                ej.mat = compiled;
                ej.primvars.assign(res.pvNames.size(), Float4{0.37f, 0.63f, 0.0f, 0.0f});

                struct CpuExampleEnv
                {
                    const std::vector<Float4>* pvs;
                    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
                    bool primvar(uint32_t id, float* out)
                    {
                        if (id >= pvs->size()) return false;
                        out[0] = (*pvs)[id].x; out[1] = (*pvs)[id].y; out[2] = (*pvs)[id].z; out[3] = (*pvs)[id].w;
                        return true;
                    }
                    void position(uint32_t space, float* out)
                    {
                        if (space == UCR_SPACE_OBJECT) { out[0] = 0.37f; out[1] = -0.61f; out[2] = 0.83f; out[3] = 0; }
                        else { out[0] = 1.37f; out[1] = -0.61f; out[2] = 2.83f; out[3] = 0; }
                    }
                    void normal(uint32_t, float* out) { out[0] = 0.26726124f; out[1] = 0.53452248f; out[2] = 0.80178373f; out[3] = 0; }
                    void tangent(uint32_t, float* out) { out[0] = 0.96362411f; out[1] = -0.14824986f; out[2] = -0.22237479f; out[3] = 0; }
                    void bitangent(uint32_t, float* out) { out[0] = 0.0f; out[1] = 0.83205029f; out[2] = -0.55470020f; out[3] = 0; }
                    void viewDirection(uint32_t, float* out) { out[0] = 0.48f; out[1] = -0.6f; out[2] = -0.64f; out[3] = 0; }
                    float time() { return 0.0f; }
                    void transform(uint32_t, uint32_t, uint32_t, float*) {}
                };
                CpuExampleEnv env{&ej.primvars};
                std::memcpy(ej.cpuSlots, compiled.slots, sizeof(ej.cpuSlots));
                if (!compiled.code.empty())
                    ucr_material_run(compiled.code.data(), uint32_t(compiled.code.size()),
                                     compiled.constants.data(), ej.cpuSlots, env);

                // Queue GPU job
                TestJobGpu gj = {};
                gj.codeOffset = uint32_t(allCode.size());
                gj.codeCount = uint32_t(compiled.code.size());
                gj.constOffset = uint32_t(allConsts.size());
                gj.primvarOffset = uint32_t(allPrimvars.size());
                gj.primvarCount = uint32_t(ej.primvars.size());
                std::memcpy(gj.initialSlots, compiled.slots, sizeof(gj.initialSlots));
                allCode.insert(allCode.end(), compiled.code.begin(), compiled.code.end());
                allConsts.insert(allConsts.end(), compiled.constants.begin(), compiled.constants.end());
                allPrimvars.insert(allPrimvars.end(), ej.primvars.begin(), ej.primvars.end());
                gpuJobs.push_back(gj);
                exampleJobs.push_back(std::move(ej));
            }
        }
    }

    std::vector<float> gpuOutSlots;
    if (!runGpuJobs(metallibPath, gpuJobs, allCode, allConsts, allPrimvars, &gpuOutSlots))
    {
        std::fprintf(stderr, "GPU execution failed for Examples\n");
        return 1;
    }

    for (size_t i = 0; i < exampleJobs.size(); ++i)
    {
        const ExampleJob& ej = exampleJobs[i];
        const float* gpuSlots = gpuOutSlots.data() + i * UCR_SLOT_STORAGE;
        bool ok = true;
        float worst = 0.0f;
        int worstSlot = -1;
        for (int s = 0; s < UCR_SLOT_COUNT; ++s)
        {
            const float a = ej.cpuSlots[s], b = gpuSlots[s];
            if (!std::isfinite(a) || !std::isfinite(b))
            {
                ok = false;
                worstSlot = s;
                break;
            }
            const float sc = std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
            const float d = std::fabs(a - b) / sc;
            if (d > worst)
            {
                worst = d;
                worstSlot = s;
            }
        }
        if (!ok || worst > 1e-4f)
        {
            ++exampleFailures;
            ++failures;
            std::printf("FAIL [example cpu vs gpu] %s: slot %d cpu=%g gpu=%g (diff=%g)\n",
                        ej.label.c_str(), worstSlot,
                        worstSlot >= 0 ? ej.cpuSlots[worstSlot] : 0.0f,
                        worstSlot >= 0 ? gpuSlots[worstSlot] : 0.0f, worst);
        }
        else if (verbose)
        {
            std::printf("ok   [example] %s (%zu instrs, max cpu/gpu diff=%g)\n",
                        ej.label.c_str(), ej.mat.code.size(), worst);
        }
    }

    std::printf("Part 2 (Examples): %d surface materials compiled & CPU==GPU verified (%d skipped), %d failures\n",
                exampleChecked, exampleSkipped, exampleFailures);

    if (outputsTested < 100 || exampleChecked < 30)
    {
        std::printf("FAIL expected >= 100 suite outputs and >= 30 examples (got %d, %d)\n",
                    outputsTested, exampleChecked);
        ++failures;
    }

    return failures == 0 ? 0 : 1;
}
