#include "material/compiler.h"

#include "kernel/material/material_eval.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Geom.h>
#include <MaterialXCore/Interface.h>
#include <MaterialXCore/Node.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <sstream>
#include <unordered_map>

namespace mx = MaterialX;

namespace ucr {
namespace {

struct SlotInfo
{
    const char* name;
    int slot;
    int width;
};

// open_pbr_surface's inputs; the geometry directions are handled apart.
const SlotInfo kSlots[] = {
    {"base_weight", UCR_SLOT_BASE_WEIGHT, 1},
    {"base_color", UCR_SLOT_BASE_COLOR, 3},
    {"base_diffuse_roughness", UCR_SLOT_BASE_DIFFUSE_ROUGHNESS, 1},
    {"base_metalness", UCR_SLOT_BASE_METALNESS, 1},
    {"specular_weight", UCR_SLOT_SPECULAR_WEIGHT, 1},
    {"specular_color", UCR_SLOT_SPECULAR_COLOR, 3},
    {"specular_roughness", UCR_SLOT_SPECULAR_ROUGHNESS, 1},
    {"specular_roughness_anisotropy", UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY, 1},
    {"specular_ior", UCR_SLOT_SPECULAR_IOR, 1},
    {"transmission_weight", UCR_SLOT_TRANSMISSION_WEIGHT, 1},
    {"transmission_color", UCR_SLOT_TRANSMISSION_COLOR, 3},
    {"transmission_depth", UCR_SLOT_TRANSMISSION_DEPTH, 1},
    {"transmission_scatter", UCR_SLOT_TRANSMISSION_SCATTER, 3},
    {"transmission_scatter_anisotropy", UCR_SLOT_TRANSMISSION_SCATTER_ANISOTROPY, 1},
    {"transmission_dispersion_scale", UCR_SLOT_TRANSMISSION_DISPERSION_SCALE, 1},
    {"transmission_dispersion_abbe_number", UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER, 1},
    {"subsurface_weight", UCR_SLOT_SUBSURFACE_WEIGHT, 1},
    {"subsurface_color", UCR_SLOT_SUBSURFACE_COLOR, 3},
    {"subsurface_radius", UCR_SLOT_SUBSURFACE_RADIUS, 1},
    {"subsurface_radius_scale", UCR_SLOT_SUBSURFACE_RADIUS_SCALE, 3},
    {"subsurface_scatter_anisotropy", UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY, 1},
    {"fuzz_weight", UCR_SLOT_FUZZ_WEIGHT, 1},
    {"fuzz_color", UCR_SLOT_FUZZ_COLOR, 3},
    {"fuzz_roughness", UCR_SLOT_FUZZ_ROUGHNESS, 1},
    {"coat_weight", UCR_SLOT_COAT_WEIGHT, 1},
    {"coat_color", UCR_SLOT_COAT_COLOR, 3},
    {"coat_roughness", UCR_SLOT_COAT_ROUGHNESS, 1},
    {"coat_roughness_anisotropy", UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY, 1},
    {"coat_ior", UCR_SLOT_COAT_IOR, 1},
    {"coat_darkening", UCR_SLOT_COAT_DARKENING, 1},
    {"thin_film_weight", UCR_SLOT_THIN_FILM_WEIGHT, 1},
    {"thin_film_thickness", UCR_SLOT_THIN_FILM_THICKNESS, 1},
    {"thin_film_ior", UCR_SLOT_THIN_FILM_IOR, 1},
    {"emission_luminance", UCR_SLOT_EMISSION_LUMINANCE, 1},
    {"emission_color", UCR_SLOT_EMISSION_COLOR, 3},
    {"geometry_opacity", UCR_SLOT_GEOMETRY_OPACITY, 1},
    {"geometry_thin_walled", UCR_SLOT_GEOMETRY_THIN_WALLED, 1},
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
    return 0;  // strings, filenames, matrices, shaders
}

bool isMatrixType(const std::string& type)
{
    return type == "matrix33" || type == "matrix44";
}

bool isStringType(const std::string& type)
{
    return type == "string" || type == "filename";
}

std::vector<float> parseFloats(const std::string& text, const std::string& type)
{
    std::vector<float> out;
    if (type == "boolean")
    {
        out.push_back(text == "true" || text == "1" ? 1.0f : 0.0f);
        return out;
    }
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ','))
    {
        try
        {
            out.push_back(std::stof(item));
        }
        catch (...)
        {
            out.push_back(0.0f);
        }
    }
    return out;
}

// A value during compilation: a constant, or a virtual register filled at run time.
struct Val
{
    int width = 0;
    bool isConst = true;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int vreg = -1;
    bool isString = false;
    std::string str;
    std::string colorSpace;
    bool valid = false;  // false: unknown (no input, unsupported node)

    static Val constant(int width, const float* v)
    {
        Val r;
        r.width = width;
        r.valid = true;
        for (int k = 0; k < width && k < 4; ++k)
            r.c[k] = v[k];
        return r;
    }
    static Val scalar(float v) { return constant(1, &v); }
    static Val string(const std::string& s, const std::string& colorSpace = {})
    {
        Val r;
        r.isString = true;
        r.str = s;
        r.colorSpace = colorSpace;
        r.valid = true;
        return r;
    }
    // A constant matrix, as MaterialX lists it: column by column for column vectors.
    std::vector<float> matrix;
    static Val matrixConstant(const std::string& text, const std::string& type)
    {
        Val r;
        r.valid = true;
        r.matrix = parseFloats(text, "float");
        r.matrix.resize(type == "matrix33" ? 9 : 16, 0.0f);
        return r;
    }
};

// Folding runs ops through the interpreter with an environment that has nothing.
struct NullEnv
{
    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*) { return false; }
    bool primvar(uint32_t, float*) { return false; }
    void position(uint32_t, float* o) { o[0] = o[1] = o[2] = o[3] = 0.0f; }
    void normal(uint32_t, float* o) { o[0] = o[1] = o[3] = 0.0f; o[2] = 1.0f; }
    void tangent(uint32_t, float* o) { o[1] = o[2] = o[3] = 0.0f; o[0] = 1.0f; }
    void bitangent(uint32_t, float* o) { o[0] = o[2] = o[3] = 0.0f; o[1] = 1.0f; }
    float time() { return 0.0f; }
    void transform(uint32_t, uint32_t, uint32_t, float*) {}
};

bool isFoldable(uint32_t op)
{
    return op < UCR_OP_POSITION;
}

uint32_t encodeOp(uint32_t op, int width)
{
    return op | (uint32_t(width) << 16);
}

// Where inputs of the node being compiled come from.
using InputFn = std::function<Val(const std::string& name)>;

class Compilation
{
public:
    Compilation(const mx::ConstDocumentPtr& library, const NetworkDesc& network,
                MaterialResources& resources, CompiledMaterial* result)
        : _library(library)
        , _network(network)
        , _resources(resources)
        , _result(result)
    {
    }

    bool run();
    bool runDisplacement();
    bool runVolume();

private:
    // What a node of type VDF or EDF comes to: absorption and scattering, or emission.
    struct Medium
    {
        Val first, second, anisotropy;
    };
    bool medium(const std::string& nodeName, Medium* result);
    // Reads the inputs of one of the network's own nodes.
    InputFn inputsOf(const NetworkNode& node, const mx::ConstNodeDefPtr& def);
    // Emission
    Val emit(uint32_t op, int width, std::initializer_list<Val> args, uint32_t imm = 0,
             uint32_t extraArgs = 0);
    int materialise(const Val& v);
    Val broadcast(const Val& v, int width);
    Val resize(const Val& v, int width, bool alphaOne = false);
    Val constant(int width, std::initializer_list<float> values);
    void store(int slot, const Val& v, int width);
    void allocateRegisters();

    // Graph walking
    Val networkOutput(const std::string& node, const std::string& output);
    // scopeKey names the node instance, so all its outputs share one expansion of its graph.
    Val nodeOutput(const mx::ConstNodeDefPtr& def, const std::string& output, const InputFn& in,
                   const std::string& scopeKey);
    Val graphOutput(const mx::ConstNodeGraphPtr& graph, const std::string& output,
                    const InputFn& iface, int scope);
    Val graphNode(const mx::ConstNodePtr& node, const std::string& output, const InputFn& iface,
                  int scope);
    Val inputDefault(const mx::ConstNodeDefPtr& def, const std::string& name);
    Val geomProp(const std::string& name, int width);
    Val texcoord(int set);
    bool native(const mx::ConstNodeDefPtr& def, const std::string& output, const InputFn& in,
                Val* result);

    // Surfaces
    void surfaceOpenPbr(const InputFn& in, const std::function<bool(const std::string&)>& connected);
    void surfaceUsdPreview(const InputFn& in, const std::function<bool(const std::string&)>& connected);
    void surfaceGltfPbr(const InputFn& in, const std::function<bool(const std::string&)>& connected);
    void geometryDirections(const InputFn& in, const std::function<bool(const std::string&)>& connected,
                            const char* normal, const char* tangent, const char* coatNormal,
                            const char* coatTangent = nullptr);

    void warn(const std::string& message)
    {
        if (std::find(_result->warnings.begin(), _result->warnings.end(), message) ==
            _result->warnings.end())
            _result->warnings.push_back(message);
    }

    mx::ConstDocumentPtr _library;
    const NetworkDesc& _network;
    MaterialResources& _resources;
    CompiledMaterial* _result;

    struct VInstr
    {
        UcrInstr instr = {0, 0, 0, 0};
        int dst = -1;     // virtual register written, -1 for stores
        int args[4] = {-1, -1, -1, -1};
    };
    std::vector<VInstr> _code;
    int _nextVreg = 0;
    std::map<std::string, Val> _networkMemo;
    std::map<std::string, Val> _graphMemo;
    // Common subexpressions: the register that already holds an instruction's result.
    std::map<std::string, int> _cse;
    std::map<std::string, int> _scopes;
    int _nextScope = 1;
    int _depth = 0;
};

Val Compilation::constant(int width, std::initializer_list<float> values)
{
    float v[4] = {0, 0, 0, 0};
    int k = 0;
    for (float f : values)
        if (k < 4)
            v[k++] = f;
    if (k == 1)
        v[1] = v[2] = v[3] = v[0];
    return Val::constant(width, v);
}

int Compilation::materialise(const Val& v)
{
    if (!v.isConst)
        return v.vreg;
    std::string key = "c" + std::to_string(std::max(v.width, 1));
    for (int k = 0; k < std::max(v.width, 1); ++k)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v.c[k], sizeof(bits));
        key += "," + std::to_string(bits);
    }
    auto known = _cse.find(key);
    if (known != _cse.end())
        return known->second;
    VInstr in;
    in.instr.op = encodeOp(UCR_OP_CONST, std::max(v.width, 1));
    in.instr.imm = uint32_t(_result->constants.size());
    for (int k = 0; k < std::max(v.width, 1); ++k)
        _result->constants.push_back(v.c[k]);
    in.dst = _nextVreg++;
    _code.push_back(in);
    _cse[key] = in.dst;
    return in.dst;
}

namespace {

bool allEqual(const Val& v, int width, float x)
{
    if (!v.isConst || !v.valid)
        return false;
    for (int k = 0; k < width; ++k)
        if (v.c[v.width == 1 ? 0 : k] != x)
            return false;
    return true;
}

}  // namespace

Val Compilation::emit(uint32_t op, int width, std::initializer_list<Val> args, uint32_t imm,
                      uint32_t extraArgs)
{
    bool allConst = isFoldable(op);
    for (const Val& a : args)
        allConst = allConst && a.isConst;

    if (allConst)
    {
        // Run the one instruction through the interpreter.
        UcrInstr program[6];
        float constants[16] = {};
        int n = 0, reg = 0;
        uint32_t packed = 0;
        for (const Val& a : args)
        {
            for (int k = 0; k < 4; ++k)
                constants[reg * 4 + k] = a.c[k];
            program[n++] = UcrInstr{encodeOp(UCR_OP_CONST, 4), uint32_t(reg), 0, uint32_t(reg * 4)};
            packed |= uint32_t(reg) << (8 * reg);
            ++reg;
        }
        packed |= extraArgs;
        program[n++] = UcrInstr{encodeOp(op, width), 7, packed, imm};
        program[n++] = UcrInstr{encodeOp(UCR_OP_STORE, 4), 0, 7, 0};
        float out[UCR_SLOT_STORAGE] = {};
        NullEnv env;
        ucr_material_run(program, uint32_t(n), constants, out, env);
        return Val::constant(width, out);
    }

    // Identities: x * 1, x + 0, x - 0, x / 1.
    if (args.size() == 2)
    {
        const Val& a = *args.begin();
        const Val& b = *(args.begin() + 1);
        if ((op == UCR_OP_MUL && allEqual(b, width, 1.0f)) || (op == UCR_OP_ADD && allEqual(b, width, 0.0f)) ||
            (op == UCR_OP_SUB && allEqual(b, width, 0.0f)) || (op == UCR_OP_DIV && allEqual(b, width, 1.0f)))
            if (!a.isConst && a.width == width)
                return a;
        if ((op == UCR_OP_MUL && allEqual(a, width, 1.0f)) || (op == UCR_OP_ADD && allEqual(a, width, 0.0f)))
            if (!b.isConst && b.width == width)
                return b;
    }

    VInstr in;
    in.instr.op = encodeOp(op, width);
    in.instr.imm = imm;
    uint32_t packed = extraArgs;
    int k = 0;
    for (const Val& a : args)
    {
        in.args[k] = materialise(a);
        ++k;
    }
    in.instr.args = packed;
    std::string key = std::to_string(in.instr.op) + "/" + std::to_string(imm) + "/" + std::to_string(extraArgs);
    for (int a : in.args)
        key += "/" + std::to_string(a);
    auto known = _cse.find(key);
    if (known != _cse.end())
    {
        Val r;
        r.width = width;
        r.isConst = false;
        r.vreg = known->second;
        r.valid = true;
        return r;
    }
    in.dst = _nextVreg++;
    _code.push_back(in);
    _cse[key] = in.dst;
    Val r;
    r.width = width;
    r.isConst = false;
    r.vreg = in.dst;
    r.valid = true;
    return r;
}

Val Compilation::broadcast(const Val& v, int width)
{
    if (v.width == width || width <= 1)
        return v;
    if (v.width == 1)
        return emit(UCR_OP_SPLAT, width, {v});
    return resize(v, width);
}

// Changes the width: drops elements, or pads with 0 (alpha with 1 when asked).
Val Compilation::resize(const Val& v, int width, bool alphaOne)
{
    if (v.width == width)
        return v;
    if (v.isConst)
    {
        Val r = v;
        for (int k = v.width; k < 4; ++k)
            r.c[k] = (alphaOne && k == 3) ? 1.0f : 0.0f;
        r.width = width;
        return r;
    }
    Val src = v;
    Val r = emit(UCR_OP_MOVE, std::min(v.width, width), {src}, alphaOne ? 2u : 0u);
    r.width = width;
    return r;
}

void Compilation::store(int slot, const Val& value, int width)
{
    if (!value.valid || value.isString)
        return;
    Val v = value.width == 1 && width > 1 ? broadcast(value, width) : resize(value, width);
    if (v.isConst)
    {
        for (int k = 0; k < width; ++k)
            _result->slots[slot + k] = v.c[k];
        return;
    }
    VInstr in;
    in.instr.op = encodeOp(UCR_OP_STORE, width);
    in.instr.imm = uint32_t(slot);
    in.args[0] = v.vreg;
    _code.push_back(in);
}

// Linear scan over the straight-line program: a register is free after its last read.
void Compilation::allocateRegisters()
{
    std::vector<int> lastUse(size_t(_nextVreg), -1);
    for (size_t i = 0; i < _code.size(); ++i)
        for (int a : _code[i].args)
            if (a >= 0)
                lastUse[size_t(a)] = int(i);

    std::vector<int> physical(size_t(_nextVreg), -1);
    std::vector<int> freeList;
    for (int r = UCR_MAT_MAX_REGISTERS - 1; r >= 0; --r)
        freeList.push_back(r);
    std::vector<UcrInstr> out;
    out.reserve(_code.size());
    bool overflow = false;

    for (size_t i = 0; i < _code.size(); ++i)
    {
        VInstr& v = _code[i];
        UcrInstr in = v.instr;
        const uint32_t op = in.op & 0xffffu;
        // Address modes and other small operands already sit in the argument bytes.
        uint32_t packed = in.args;
        for (int k = 0; k < 4; ++k)
            if (v.args[k] >= 0)
            {
                packed &= ~(0xffu << (8 * k));
                packed |= uint32_t(physical[size_t(v.args[k])]) << (8 * k);
            }
        in.args = packed;
        // Registers whose last read is this instruction are free for its result.
        for (int k = 0; k < 4; ++k)
            if (v.args[k] >= 0 && lastUse[size_t(v.args[k])] == int(i))
            {
                const int p = physical[size_t(v.args[k])];
                if (std::find(freeList.begin(), freeList.end(), p) == freeList.end())
                    freeList.push_back(p);
            }
        if (v.dst >= 0)
        {
            if (lastUse[size_t(v.dst)] < 0)
                continue;  // never read: dead
            if (freeList.empty())
            {
                overflow = true;
                break;
            }
            const int p = freeList.back();
            freeList.pop_back();
            physical[size_t(v.dst)] = p;
            in.dst = uint32_t(p);
        }
        (void)op;
        out.push_back(in);
    }
    if (overflow)
    {
        warn("program needs more than " + std::to_string(UCR_MAT_MAX_REGISTERS) +
             " registers; varying inputs dropped");
        out.clear();
    }
    _result->code = std::move(out);
}

// Texture coordinate sets are primvars: set 0 is "st", as USD names it, set n "st<n>".
Val Compilation::texcoord(int set)
{
    const std::string name = set <= 0 ? "st" : "st" + std::to_string(set);
    return resize(emit(UCR_OP_PRIMVAR, 4, {constant(4, {0.0f})}, _resources.primvarId(name)), 2);
}

Val Compilation::geomProp(const std::string& name, int width)
{
    mx::GeomPropDefPtr def = _library->getGeomPropDef(name);
    if (!def)
    {
        warn("unknown geomprop " + name);
        return Val();
    }
    const std::string prop = def->getGeomProp();
    const uint32_t space = def->getSpace() == "object" ? UCR_SPACE_OBJECT : UCR_SPACE_WORLD;
    Val r;
    if (prop == "position")
        r = emit(UCR_OP_POSITION, 3, {}, space);
    else if (prop == "normal")
        r = emit(UCR_OP_NORMAL, 3, {}, space);
    else if (prop == "tangent")
        r = emit(UCR_OP_TANGENT, 3, {}, space);
    else if (prop == "bitangent")
        r = emit(UCR_OP_BITANGENT, 3, {}, space);
    else if (prop == "texcoord")
        r = texcoord(def->getIndex().empty() ? 0 : std::stoi(def->getIndex()));
    else
    {
        warn("unsupported geomprop " + prop);
        return Val();
    }
    return resize(r, width);
}

Val Compilation::inputDefault(const mx::ConstNodeDefPtr& def, const std::string& name)
{
    mx::InputPtr input = def->getActiveInput(name);
    if (!input)
        return Val();
    const std::string type = input->getType();
    if (input->hasDefaultGeomPropString())
        return geomProp(input->getDefaultGeomPropString(), typeWidth(type));
    if (isStringType(type))
        return Val::string(input->getValueString(), input->getActiveColorSpace());
    if (isMatrixType(type))
        return Val::matrixConstant(input->getValueString(), type);
    const int width = typeWidth(type);
    if (width == 0)
        return Val();
    std::vector<float> f = parseFloats(input->getValueString(), type);
    f.resize(4, 0.0f);
    return Val::constant(width, f.data());
}

Val Compilation::networkOutput(const std::string& nodeName, const std::string& output)
{
    const std::string key = nodeName + "." + output;
    auto memo = _networkMemo.find(key);
    if (memo != _networkMemo.end())
        return memo->second;

    auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end())
        return Val();
    const NetworkNode& node = found->second;
    mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
    if (!def && node.nodeDef.rfind("ND_", 0) == 0)
    {
        // MaterialX 1.38 named some nodedefs without their type ("ND_normalmap"), as files
        // written then still do: the first nodedef of that node that has the authored inputs,
        // as MaterialX's own version upgrade picks.
        for (const mx::NodeDefPtr& candidate : _library->getMatchingNodeDefs(node.nodeDef.substr(3)))
        {
            bool fits = true;
            for (const auto& input : node.inputs)
                fits = fits && candidate->getActiveInput(input.first) != nullptr;
            if (fits)
            {
                def = candidate;
                break;
            }
        }
    }
    if (!def)
    {
        warn("unknown node " + node.nodeDef);
        return Val();
    }
    InputFn in = [this, &node, def](const std::string& name) -> Val {
        auto i = node.inputs.find(name);
        if (i == node.inputs.end())
            return inputDefault(def, name);
        const NetworkInput& input = i->second;
        mx::InputPtr decl = def->getActiveInput(name);
        const int width = decl ? typeWidth(decl->getType()) : 0;
        if (input.connected())
        {
            Val v = networkOutput(input.upstreamNode, input.upstreamOutput);
            return v.valid ? (v.isString ? v : resize(v, width ? width : v.width)) : inputDefault(def, name);
        }
        if (decl && isMatrixType(decl->getType()))
        {
            if (input.value.kind == ParamValue::Kind::String)
                return Val::matrixConstant(input.value.string, decl->getType());
            if (input.value.kind == ParamValue::Kind::Floats)
            {
                Val r;
                r.valid = true;
                r.matrix = input.value.floats;
                r.matrix.resize(decl->getType() == "matrix33" ? 9 : 16, 0.0f);
                return r;
            }
        }
        if (input.value.kind == ParamValue::Kind::String)
            return Val::string(input.value.string, input.value.colorSpace);
        if (input.value.kind == ParamValue::Kind::Floats)
        {
            float v[4] = {0, 0, 0, 0};
            for (size_t k = 0; k < input.value.floats.size() && k < 4; ++k)
                v[k] = input.value.floats[k];
            return Val::constant(width ? width : int(input.value.floats.size()), v);
        }
        return inputDefault(def, name);
    };
    // UsdPreviewSurface's shaders name their outputs differently from the nodedefs that
    // stand for them (result, surface): a node with one output needs no name.
    std::string outputName = output;
    if (!def->getActiveOutput(outputName) && def->getActiveOutputs().size() == 1)
        outputName = def->getActiveOutputs()[0]->getName();
    Val r = nodeOutput(def, outputName, in, "network/" + nodeName);
    _networkMemo[key] = r;
    return r;
}

Val Compilation::nodeOutput(const mx::ConstNodeDefPtr& def, const std::string& output,
                            const InputFn& in, const std::string& scopeKey)
{
    const std::string& where = scopeKey;
    if (++_depth > 256)
    {
        --_depth;
        warn("node graphs nested too deep at " + where);
        return Val();
    }
    Val r;
    if (!native(def, output, in, &r))
    {
        mx::InterfaceElementPtr impl = def->getImplementation();
        mx::NodeGraphPtr graph = impl ? impl->asA<mx::NodeGraph>() : nullptr;
        if (graph)
        {
            auto scope = _scopes.find(scopeKey);
            if (scope == _scopes.end())
                scope = _scopes.emplace(scopeKey, _nextScope++).first;
            r = graphOutput(graph, output, in, scope->second);
        }
        else
            warn("no implementation for " + def->getName());
    }
    --_depth;
    return r;
}

Val Compilation::graphOutput(const mx::ConstNodeGraphPtr& graph, const std::string& outputName,
                             const InputFn& iface, int scope)
{
    mx::OutputPtr output = outputName.empty() || outputName == "out"
                               ? (graph->getOutput(outputName.empty() ? "out" : outputName)
                                      ? graph->getOutput(outputName.empty() ? "out" : outputName)
                                      : (graph->getOutputs().empty() ? nullptr : graph->getOutputs()[0]))
                               : graph->getOutput(outputName);
    if (!output)
    {
        warn("graph " + graph->getName() + " has no output " + outputName);
        return Val();
    }
    const int width = typeWidth(output->getType());
    if (output->hasInterfaceName())
        return iface(output->getInterfaceName());
    if (output->hasNodeName())
    {
        mx::NodePtr node = graph->getNode(output->getNodeName());
        if (!node)
            return Val();
        Val v = graphNode(node, output->getOutputString(), iface, scope);
        return v.isString ? v : resize(v, width ? width : v.width);
    }
    if (output->hasValueString())
    {
        std::vector<float> f = parseFloats(output->getValueString(), output->getType());
        f.resize(4, 0.0f);
        return Val::constant(width, f.data());
    }
    return Val();
}

Val Compilation::graphNode(const mx::ConstNodePtr& node, const std::string& output,
                           const InputFn& iface, int scope)
{
    const std::string key = std::to_string(scope) + "/" + node->getName() + "." + output;
    auto memo = _graphMemo.find(key);
    if (memo != _graphMemo.end())
        return memo->second;

    mx::NodeDefPtr def = node->getNodeDef();
    if (!def)
    {
        warn("no nodedef for " + node->getCategory() + " (" + node->getType() + ")");
        return Val();
    }
    mx::ConstNodeGraphPtr parent = node->getParent()->asA<mx::NodeGraph>();
    InputFn in = [this, node, def, iface, scope, parent](const std::string& name) -> Val {
        mx::InputPtr input = node->getInput(name);
        if (!input)
            return inputDefault(def, name);
        const int width = typeWidth(input->getType());
        if (input->hasInterfaceName())
        {
            Val v = iface(input->getInterfaceName());
            if (!v.valid)
                return inputDefault(def, name);
            if (!v.isString && input->hasColorSpace())
                v.colorSpace = input->getColorSpace();
            return v.isString ? v : resize(v, width ? width : v.width);
        }
        if (input->hasNodeName() && parent)
        {
            mx::NodePtr upstream = parent->getNode(input->getNodeName());
            if (upstream)
            {
                Val v = graphNode(upstream, input->getOutputString(), iface, scope);
                return v.isString ? v : resize(v, width ? width : v.width);
            }
        }
        if (input->hasValueString() || isStringType(input->getType()))
        {
            if (isMatrixType(input->getType()))
                return Val::matrixConstant(input->getValueString(), input->getType());
            if (isStringType(input->getType()))
                return Val::string(input->getValueString(), input->getActiveColorSpace());
            std::vector<float> f = parseFloats(input->getValueString(), input->getType());
            f.resize(4, 0.0f);
            return Val::constant(width, f.data());
        }
        if (input->hasDefaultGeomPropString())
            return geomProp(input->getDefaultGeomPropString(), width);
        return inputDefault(def, name);
    };
    Val r = nodeOutput(def, output, in, std::to_string(scope) + "/" + node->getName());
    _graphMemo[key] = r;
    return r;
}

uint32_t addressMode(const std::string& s)
{
    if (s == "clamp")
        return UCR_ADDRESS_CLAMP;
    if (s == "mirror")
        return UCR_ADDRESS_MIRROR;
    if (s == "constant" || s == "black")
        return UCR_ADDRESS_CONSTANT;
    return UCR_ADDRESS_PERIODIC;
}

bool Compilation::native(const mx::ConstNodeDefPtr& def, const std::string& output,
                         const InputFn& in, Val* result)
{
    const std::string cat = def->getNodeString();
    const std::string type = def->getType();
    const int w = typeWidth(type);
    auto out = [&](Val v) {
        *result = v;
        return true;
    };
    auto same = [&](const char* name) { return broadcast(in(name), w); };

    static const std::unordered_map<std::string, uint32_t> binary = {
        {"add", UCR_OP_ADD}, {"subtract", UCR_OP_SUB}, {"multiply", UCR_OP_MUL},
        {"divide", UCR_OP_DIV}, {"modulo", UCR_OP_MOD}, {"power", UCR_OP_POW},
        {"min", UCR_OP_MIN}, {"max", UCR_OP_MAX}};
    static const std::unordered_map<std::string, uint32_t> unary = {
        {"absval", UCR_OP_ABS}, {"sign", UCR_OP_SIGN}, {"floor", UCR_OP_FLOOR},
        {"ceil", UCR_OP_CEIL}, {"round", UCR_OP_ROUND}, {"fract", UCR_OP_FRACT},
        {"sqrt", UCR_OP_SQRT}, {"exp", UCR_OP_EXP}, {"ln", UCR_OP_LN}, {"sin", UCR_OP_SIN},
        {"cos", UCR_OP_COS}, {"tan", UCR_OP_TAN}, {"asin", UCR_OP_ASIN}, {"acos", UCR_OP_ACOS}};

    if (isMatrixType(type))
    {
        const int n = type == "matrix33" ? 3 : 4;
        auto makeMat = [&](std::vector<float> data) {
            Val r;
            r.valid = true;
            r.matrix = std::move(data);
            return r;
        };
        auto invertMat = [&](const std::vector<float>& src, std::vector<float>* dst) -> bool {
            // Gauss-Jordan elimination in double precision on column-major n x n matrix.
            double a[4][8] = {};
            for (int r = 0; r < n; ++r)
            {
                for (int c = 0; c < n; ++c)
                    a[r][c] = src[size_t(c * n + r)];
                a[r][n + r] = 1.0;
            }
            for (int col = 0; col < n; ++col)
            {
                int pivot = col;
                for (int r = col + 1; r < n; ++r)
                    if (std::fabs(a[r][col]) > std::fabs(a[pivot][col]))
                        pivot = r;
                if (std::fabs(a[pivot][col]) < 1e-20)
                    return false;
                if (pivot != col)
                    for (int k = 0; k < 2 * n; ++k)
                        std::swap(a[col][k], a[pivot][k]);
                const double invP = 1.0 / a[col][col];
                for (int k = 0; k < 2 * n; ++k)
                    a[col][k] *= invP;
                for (int r = 0; r < n; ++r)
                    if (r != col)
                    {
                        const double f = a[r][col];
                        for (int k = 0; k < 2 * n; ++k)
                            a[r][k] -= f * a[col][k];
                    }
            }
            dst->assign(size_t(n * n), 0.0f);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c)
                    (*dst)[size_t(c * n + r)] = float(a[r][n + c]);
            return true;
        };
        auto mulMat = [&](const std::vector<float>& lhs, const std::vector<float>& rhs) {
            // Standard column-major matrix product lhs * rhs.
            std::vector<float> res(size_t(n * n), 0.0f);
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r)
                {
                    double sum = 0.0;
                    for (int k = 0; k < n; ++k)
                        sum += double(lhs[size_t(k * n + r)]) * double(rhs[size_t(c * n + k)]);
                    res[size_t(c * n + r)] = float(sum);
                }
            return res;
        };

        if (cat == "constant")
            return out(in("value"));
        if (cat == "dot")
            return out(in("in"));
        if (cat == "add" || cat == "subtract")
        {
            const Val a = in("in1"), b = in("in2");
            if (a.matrix.size() != size_t(n * n))
                return false;
            const float sign = cat == "add" ? 1.0f : -1.0f;
            std::vector<float> res(size_t(n * n), 0.0f);
            if (b.matrix.size() == size_t(n * n))
                for (size_t i = 0; i < res.size(); ++i)
                    res[i] = a.matrix[i] + sign * b.matrix[i];
            else if (b.isConst && b.width == 1)
                for (size_t i = 0; i < res.size(); ++i)
                    res[i] = a.matrix[i] + sign * b.c[0];
            else
                return false;
            return out(makeMat(std::move(res)));
        }
        if (cat == "multiply")
        {
            const Val a = in("in1"), b = in("in2");
            if (a.matrix.size() != size_t(n * n))
                return false;
            if (b.matrix.size() == size_t(n * n))
                // MaterialX multiply(in1, in2) = mx_matrix_mul(in2, in1)
                return out(makeMat(mulMat(b.matrix, a.matrix)));
            if (b.isConst && b.width == 1)
            {
                std::vector<float> res(a.matrix.size());
                for (size_t i = 0; i < res.size(); ++i)
                    res[i] = a.matrix[i] * b.c[0];
                return out(makeMat(std::move(res)));
            }
            return false;
        }
        if (cat == "divide")
        {
            const Val a = in("in1"), b = in("in2");
            if (a.matrix.size() != size_t(n * n))
                return false;
            if (b.matrix.size() == size_t(n * n))
            {
                std::vector<float> invB;
                if (!invertMat(b.matrix, &invB))
                    invB.assign(size_t(n * n), 0.0f);
                // MaterialX divide(in1, in2) = mx_matrix_mul(mx_inverse(in2), in1)
                return out(makeMat(mulMat(invB, a.matrix)));
            }
            if (b.isConst && b.width == 1)
            {
                std::vector<float> res(a.matrix.size());
                for (size_t i = 0; i < res.size(); ++i)
                    res[i] = a.matrix[i] / b.c[0];
                return out(makeMat(std::move(res)));
            }
            return false;
        }
        if (cat == "transpose")
        {
            const Val a = in("in");
            if (a.matrix.size() != size_t(n * n))
                return false;
            std::vector<float> res(size_t(n * n), 0.0f);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c)
                    res[size_t(c * n + r)] = a.matrix[size_t(r * n + c)];
            return out(makeMat(std::move(res)));
        }
        if (cat == "invertmatrix")
        {
            const Val a = in("in");
            if (a.matrix.size() != size_t(n * n))
                return false;
            std::vector<float> res;
            if (!invertMat(a.matrix, &res))
                res.assign(size_t(n * n), 0.0f);
            return out(makeMat(std::move(res)));
        }
        if (cat == "creatematrix")
        {
            std::vector<float> res(size_t(n * n), 0.0f);
            const char* names[4] = {"in1", "in2", "in3", "in4"};
            for (int c = 0; c < n; ++c)
            {
                const Val col = in(names[c]);
                if (!col.isConst || col.width == 0)
                    return false;
                for (int r = 0; r < col.width && r < n; ++r)
                    res[size_t(c * n + r)] = col.c[r];
                if (n == 4 && col.width == 3)
                    res[size_t(c * 4 + 3)] = (c == 3) ? 1.0f : 0.0f;
            }
            return out(makeMat(std::move(res)));
        }
        if (cat == "ifgreater" || cat == "ifgreatereq" || cat == "ifequal")
        {
            const Val v1 = in("value1"), v2 = in("value2"), a = in("in1"), b = in("in2");
            if (!v1.isConst || !v2.isConst || a.matrix.empty() || b.matrix.empty())
                return false;
            const bool take = cat == "ifgreater" ? (v1.c[0] > v2.c[0])
                              : cat == "ifgreatereq" ? (v1.c[0] >= v2.c[0]) : (v1.c[0] == v2.c[0]);
            return out(take ? a : b);
        }
    }
    if (cat == "transformmatrix" || cat == "determinant")
    {
        const Val m = in(cat == "determinant" ? "in" : "mat");
        if (m.matrix.empty())
        {
            warn(def->getName() + " needs a constant matrix");
            return out(Val());
        }
        const int n = m.matrix.size() == 9 ? 3 : 4;
        if (cat == "determinant")
        {
            const std::vector<float>& a = m.matrix;
            auto det3 = [&](int r0, int r1, int r2, int c0, int c1, int c2) {
                auto at = [&](int row, int col) { return a[col * n + row]; };
                return at(r0, c0) * (at(r1, c1) * at(r2, c2) - at(r1, c2) * at(r2, c1)) -
                       at(r0, c1) * (at(r1, c0) * at(r2, c2) - at(r1, c2) * at(r2, c0)) +
                       at(r0, c2) * (at(r1, c0) * at(r2, c1) - at(r1, c1) * at(r2, c0));
            };
            float d = 0.0f;
            if (n == 3)
                d = det3(0, 1, 2, 0, 1, 2);
            else
            {
                const int cols[4][3] = {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
                for (int c = 0; c < 4; ++c)
                    d += (c % 2 ? -1.0f : 1.0f) * a[c * n + 0] *
                         det3(1, 2, 3, cols[c][0], cols[c][1], cols[c][2]);
            }
            return out(Val::scalar(d));
        }
        // mx_matrix_mul(mat, v): v extended to n with a homogeneous 1, then a sum of columns.
        Val v = in("in");
        const int inWidth = v.width;
        Val sum;
        for (int j = 0; j < n; ++j)
        {
            float column[4] = {0, 0, 0, 0};
            for (int i = 0; i < n; ++i)
                column[i] = m.matrix[j * n + i];
            Val c = Val::constant(n, column);
            Val term = j < inWidth ? emit(UCR_OP_MUL, n, {broadcast(emit(UCR_OP_EXTRACT, 1, {v}, uint32_t(j)), n), c})
                                   : c;
            sum = j == 0 ? term : emit(UCR_OP_ADD, n, {sum, term});
        }
        return out(resize(sum, w));
    }
    if (cat == "artistic_ior")
    {
        Val one = constant(3, {1.0f});
        Val r = emit(UCR_OP_CLAMP, 3, {in("reflectivity"), constant(3, {0.0f}), constant(3, {0.99f})});
        Val rs = emit(UCR_OP_SQRT, 3, {r});
        Val nMin = emit(UCR_OP_DIV, 3, {emit(UCR_OP_SUB, 3, {one, r}), emit(UCR_OP_ADD, 3, {one, r})});
        Val nMax = emit(UCR_OP_DIV, 3, {emit(UCR_OP_ADD, 3, {one, rs}), emit(UCR_OP_SUB, 3, {one, rs})});
        Val ior = emit(UCR_OP_MIX, 3, {nMax, nMin, in("edge_color")});
        if (output == "ior")
            return out(ior);
        Val np1 = emit(UCR_OP_ADD, 3, {ior, one});
        Val nm1 = emit(UCR_OP_SUB, 3, {ior, one});
        Val k2 = emit(UCR_OP_DIV, 3, {emit(UCR_OP_SUB, 3, {emit(UCR_OP_MUL, 3, {emit(UCR_OP_MUL, 3, {np1, np1}), r}),
                                                          emit(UCR_OP_MUL, 3, {nm1, nm1})}),
                                      emit(UCR_OP_SUB, 3, {one, r})});
        return out(emit(UCR_OP_SQRT, 3, {emit(UCR_OP_MAX, 3, {k2, constant(3, {0.0f})})}));
    }

    if (w == 0 && cat != "extract" && type != "multioutput")
        return false;  // matrices, shaders: not native

    if (auto b = binary.find(cat); b != binary.end())
        return out(emit(b->second, w, {same("in1"), same("in2")}));
    if (auto u = unary.find(cat); u != unary.end())
        return out(emit(u->second, w, {same("in")}));
    if (cat == "atan2")
        return out(emit(UCR_OP_ATAN2, w, {same("iny"), same("inx")}));
    if (cat == "constant" || cat == "dot")
        return out(resize(in(cat == "constant" ? "value" : "in"), w));
    if (cat == "clamp")
        return out(emit(UCR_OP_CLAMP, w, {same("in"), same("low"), same("high")}));
    if (cat == "mix")
        return out(emit(UCR_OP_MIX, w, {same("bg"), same("fg"), same("mix")}));
    if (cat == "smoothstep")
        return out(emit(UCR_OP_SMOOTHSTEP, w, {same("in"), same("low"), same("high")}));
    if (cat == "invert")
        return out(emit(UCR_OP_SUB, w, {same("amount"), same("in")}));
    if (cat == "remap")
    {
        // outlow + (in - inlow) * (outhigh - outlow) / (inhigh - inlow)
        Val x = emit(UCR_OP_SUB, w, {same("in"), same("inlow")});
        Val range = emit(UCR_OP_SUB, w, {same("outhigh"), same("outlow")});
        Val span = emit(UCR_OP_SUB, w, {same("inhigh"), same("inlow")});
        Val t = emit(UCR_OP_DIV, w, {emit(UCR_OP_MUL, w, {x, range}), span});
        return out(emit(UCR_OP_ADD, w, {same("outlow"), t}));
    }
    if (cat == "normalize")
        return out(emit(UCR_OP_NORMALIZE, w, {in("in")}));
    if (cat == "magnitude")
    {
        Val v = in("in");
        Val r = emit(UCR_OP_LENGTH, v.width, {v});
        r.width = 1;
        return out(r);
    }
    if (cat == "dotproduct")
    {
        Val a = in("in1");
        Val b = broadcast(in("in2"), a.width);
        Val r = emit(UCR_OP_DOT, a.width, {a, b});
        r.width = 1;
        return out(r);
    }
    if (cat == "crossproduct")
        return out(emit(UCR_OP_CROSS, 3, {in("in1"), in("in2")}));
    if (cat == "ifgreater" || cat == "ifgreatereq" || cat == "ifequal")
    {
        const uint32_t op = cat == "ifgreater" ? UCR_OP_SELECT_GT
                            : cat == "ifgreatereq" ? UCR_OP_SELECT_GE : UCR_OP_SELECT_EQ;
        Val a = in("value1"), b = in("value2");
        if (type == "boolean")
            return out(emit(op, 1, {a, b, Val::scalar(1.0f), Val::scalar(0.0f)}));
        return out(emit(op, w, {a, b, same("in1"), same("in2")}));
    }
    if (cat == "and" || cat == "or" || cat == "xor")
    {
        const uint32_t op = cat == "and" ? UCR_OP_AND : cat == "or" ? UCR_OP_OR : UCR_OP_XOR;
        return out(emit(op, 1, {in("in1"), in("in2")}));
    }
    if (cat == "not")
        return out(emit(UCR_OP_NOT, 1, {in("in")}));
    if (cat == "convert")
    {
        // Booleans and integers are floats already; converting to boolean normalises non-zero to 1;
        // scalars splat; vector2/vector3/color3 to vector4/color4 gets an alpha/w of one.
        Val v = in("in");
        if (type == "boolean")
            return out(emit(UCR_OP_NOT, 1, {emit(UCR_OP_NOT, 1, {v})}));
        if (v.width == 1)
            return out(broadcast(v, w));
        return out(resize(v, w, (v.width == 2 || v.width == 3) && w == 4));
    }
    if (cat == "extract")
    {
        Val v = in("in");
        const Val index = in("index");
        const uint32_t i = uint32_t(std::max(0.0f, index.c[0]));
        if (!v.matrix.empty())
        {
            const uint32_t n = v.matrix.size() == 9 ? 3u : 4u;
            const uint32_t col = std::min(i, n - 1u);
            float elem[4] = {0, 0, 0, 0};
            for (uint32_t k = 0; k < n; ++k)
                elem[k] = v.matrix[col * n + k];
            return out(Val::constant(int(n), elem));
        }
        if (v.isConst)
            return out(Val::scalar(v.c[i & 3u]));
        return out(emit(UCR_OP_EXTRACT, 1, {v}, i));
    }
    if (cat == "combine2" || cat == "combine3" || cat == "combine4")
    {
        Val a = in("in1"), b = in("in2");
        if (cat == "combine2" && a.width > 1)
        {
            // combine2(vector3/color3, float) or (vector2, vector2) into a vector4
            Val x = emit(UCR_OP_EXTRACT, 1, {a}, 0), y = emit(UCR_OP_EXTRACT, 1, {a}, 1);
            if (a.width == 3)
                return out(emit(UCR_OP_COMBINE, 4, {x, y, emit(UCR_OP_EXTRACT, 1, {a}, 2), b}));
            return out(emit(UCR_OP_COMBINE, 4,
                            {x, y, emit(UCR_OP_EXTRACT, 1, {b}, 0), emit(UCR_OP_EXTRACT, 1, {b}, 1)}));
        }
        if (cat == "combine2")
            return out(emit(UCR_OP_COMBINE, 2, {a, b}));
        if (cat == "combine3")
            return out(emit(UCR_OP_COMBINE, 3, {a, b, in("in3")}));
        return out(emit(UCR_OP_COMBINE, 4, {a, b, in("in3"), in("in4")}));
    }
    if (cat == "luminance")
    {
        Val c = resize(in("in"), 4);
        Val k = resize(in("lumacoeffs"), 4);
        Val r = emit(UCR_OP_LUMINANCE, 4, {c, k});
        return out(resize(r, w));
    }
    if (cat == "rgbtohsv" || cat == "hsvtorgb")
    {
        Val r = emit(cat == "rgbtohsv" ? UCR_OP_RGB_TO_HSV : UCR_OP_HSV_TO_RGB, 4, {resize(in("in"), 4)});
        return out(resize(r, w));
    }
    if (cat == "texcoord")
        return out(resize(texcoord(int(in("index").c[0])), w));
    if (cat == "position" || cat == "normal" || cat == "tangent" || cat == "bitangent")
    {
        const Val space = in("space");
        const uint32_t s = space.str == "object" || space.str == "model" ? UCR_SPACE_OBJECT : UCR_SPACE_WORLD;
        const uint32_t op = cat == "position" ? UCR_OP_POSITION
                            : cat == "normal" ? UCR_OP_NORMAL
                            : cat == "tangent" ? UCR_OP_TANGENT : UCR_OP_BITANGENT;
        return out(resize(emit(op, 3, {}, s), w));
    }
    if (cat == "time")
    {
        Val fps = in("fps");
        if (!fps.valid || (fps.isConst && fps.c[0] <= 0.0f))
            fps = Val::scalar(24.0f);
        else
            fps = emit(UCR_OP_MAX, 1, {fps, Val::scalar(1e-6f)});
        return out(emit(UCR_OP_DIV, 1, {emit(UCR_OP_TIME, 1, {}), fps}));
    }
    if (cat == "geompropvalue" || cat == "geompropvalueuniform")
    {
        const Val name = in("geomprop");
        Val fallback = resize(in("default"), 4);
        const uint32_t id = _resources.primvarId(name.str);
        return out(resize(emit(UCR_OP_PRIMVAR, 4, {fallback}, id), w));
    }
    if (cat == "image")
    {
        const Val file = in("file");
        Val fallback = resize(in("default"), 4);
        if (!file.valid || file.str.empty())
            return out(resize(fallback, w));
        Val uv = in("texcoord");
        // mx_transform_uv: uv * uv_scale + uv_offset. Code generators add these two inputs to
        // the nodedef's; a graph may set them.
        Val scale = in("uv_scale");
        Val offset = in("uv_offset");
        if (scale.valid)
            uv = emit(UCR_OP_MUL, 2, {uv, broadcast(scale, 2)});
        if (offset.valid)
            uv = emit(UCR_OP_ADD, 2, {uv, broadcast(offset, 2)});
        const uint32_t modes = (addressMode(in("uaddressmode").str) << 16) |
                               (addressMode(in("vaddressmode").str) << 24);
        const uint32_t id = _resources.textureId(file.str, file.colorSpace);
        Val r = emit(UCR_OP_IMAGE, 4, {uv, fallback}, id, modes);
        return out(resize(r, w));
    }
    if (cat == "normalmap")
    {
        // mx_normalmap_vector2: zero input falls back to (0, 0, 1); otherwise (value * 2 - 1).
        // Legacy MaterialX 1.38 graphs may specify space="object" (object-space normal -> world).
        Val v = in("in");
        Val d = emit(UCR_OP_SUB, 3, {emit(UCR_OP_MUL, 3, {v, constant(3, {2.0f})}), constant(3, {1.0f})});
        Val len2 = emit(UCR_OP_DOT, 3, {v, v});
        d = emit(UCR_OP_SELECT_EQ, 3, {len2, Val::scalar(0.0f), constant(3, {0.0f, 0.0f, 1.0f}), d});
        const Val space = in("space");
        if (space.isString && space.str == "object")
        {
            const uint32_t imm = UCR_TRANSFORM_NORMAL | (UCR_SPACE_OBJECT << 4) | (UCR_SPACE_WORLD << 8);
            return out(emit(UCR_OP_NORMALIZE, 3, {emit(UCR_OP_TRANSFORM, 3, {d}, imm)}));
        }
        Val scale = in("scale");
        Val sx = scale.width >= 2 ? emit(UCR_OP_EXTRACT, 1, {scale}, 0) : scale;
        Val sy = scale.width >= 2 ? emit(UCR_OP_EXTRACT, 1, {scale}, 1) : scale;
        Val x = emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {d}, 0), sx});
        Val y = emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {d}, 1), sy});
        Val z = emit(UCR_OP_EXTRACT, 1, {d}, 2);
        Val t = emit(UCR_OP_MUL, 3, {resize(in("tangent"), 3), broadcast(x, 3)});
        Val b = emit(UCR_OP_MUL, 3, {resize(in("bitangent"), 3), broadcast(y, 3)});
        Val n = emit(UCR_OP_MUL, 3, {resize(in("normal"), 3), broadcast(z, 3)});
        return out(emit(UCR_OP_NORMALIZE, 3, {emit(UCR_OP_ADD, 3, {emit(UCR_OP_ADD, 3, {t, b}), n})}));
    }
    if (cat == "rotate2d")
    {
        // Rotates in by amount degrees about the origin, as mx_rotate_vector2 (row-vector convention).
        Val v = in("in");
        Val rad = emit(UCR_OP_MUL, 1, {in("amount"), Val::scalar(UCR_MAT_PI / 180.0f)});
        Val s = emit(UCR_OP_SIN, 1, {rad}), c = emit(UCR_OP_COS, 1, {rad});
        Val x = emit(UCR_OP_EXTRACT, 1, {v}, 0), y = emit(UCR_OP_EXTRACT, 1, {v}, 1);
        Val nx = emit(UCR_OP_ADD, 1, {emit(UCR_OP_MUL, 1, {c, x}), emit(UCR_OP_MUL, 1, {s, y})});
        Val ny = emit(UCR_OP_SUB, 1, {emit(UCR_OP_MUL, 1, {c, y}), emit(UCR_OP_MUL, 1, {s, x})});
        return out(emit(UCR_OP_COMBINE, 2, {nx, ny}));
    }
    // Compositing operations, as their GLSL source code reads.
    if (cat == "plus" || cat == "minus" || cat == "difference" || cat == "screen" ||
        cat == "inside" || cat == "outside")
    {
        if (cat == "inside" || cat == "outside")
        {
            Val m = broadcast(in("mask"), w);
            if (cat == "outside")
                m = emit(UCR_OP_SUB, w, {constant(w, {1.0f}), m});
            return out(emit(UCR_OP_MUL, w, {same("in"), m}));
        }
        Val fg = same("fg"), bg = same("bg");
        Val v;
        if (cat == "plus")
            v = emit(UCR_OP_ADD, w, {bg, fg});
        else if (cat == "minus")
            v = emit(UCR_OP_SUB, w, {bg, fg});
        else if (cat == "difference")
            v = emit(UCR_OP_ABS, w, {emit(UCR_OP_SUB, w, {bg, fg})});
        else
        {
            Val one = constant(w, {1.0f});
            v = emit(UCR_OP_SUB, w, {one, emit(UCR_OP_MUL, w, {emit(UCR_OP_SUB, w, {one, fg}),
                                                               emit(UCR_OP_SUB, w, {one, bg})})});
        }
        return out(emit(UCR_OP_MIX, w, {bg, v, same("mix")}));
    }
    if (cat == "burn" || cat == "dodge")
    {
        // mx_burn / mx_dodge: per-channel guard against division by zero returning 0 directly,
        // otherwise mix(bg, 1 - (1 - bg) / fg, mix) or mix(bg, bg / (1 - fg), mix).
        Val fg = same("fg"), bg = same("bg"), m = same("mix");
        const Val eps = Val::scalar(1e-8f);
        const Val zero = Val::scalar(0.0f);
        const Val one = Val::scalar(1.0f);
        auto channel = [&](int k) {
            Val f = w == 1 ? fg : emit(UCR_OP_EXTRACT, 1, {fg}, uint32_t(k));
            Val b = w == 1 ? bg : emit(UCR_OP_EXTRACT, 1, {bg}, uint32_t(k));
            Val mv = w == 1 ? m : emit(UCR_OP_EXTRACT, 1, {m}, uint32_t(k));
            Val denom = cat == "burn" ? f : emit(UCR_OP_SUB, 1, {one, f});
            Val absDenom = emit(UCR_OP_ABS, 1, {denom});
            Val safeDenom = emit(UCR_OP_SELECT_GT, 1, {absDenom, eps, denom, one});
            Val v = cat == "burn"
                        ? emit(UCR_OP_SUB, 1, {one, emit(UCR_OP_DIV, 1, {emit(UCR_OP_SUB, 1, {one, b}), safeDenom})})
                        : emit(UCR_OP_DIV, 1, {b, safeDenom});
            Val blended = emit(UCR_OP_MIX, 1, {b, v, mv});
            return emit(UCR_OP_SELECT_GT, 1, {absDenom, eps, blended, zero});
        };
        if (w == 1)
            return out(channel(0));
        if (w == 2)
            return out(emit(UCR_OP_COMBINE, 2, {channel(0), channel(1)}));
        if (w == 3)
            return out(emit(UCR_OP_COMBINE, 3, {channel(0), channel(1), channel(2)}));
        return out(emit(UCR_OP_COMBINE, 4, {channel(0), channel(1), channel(2), channel(3)}));
    }
    if (cat == "premult" || cat == "unpremult")
    {
        Val c = in("in");
        Val a = emit(UCR_OP_EXTRACT, 1, {c}, 3);
        Val rgb = resize(c, 3);
        Val k = cat == "premult" ? a : emit(UCR_OP_DIV, 1, {Val::scalar(1.0f), a});
        Val s = emit(UCR_OP_MUL, 3, {rgb, broadcast(k, 3)});
        return out(emit(UCR_OP_COMBINE, 4, {emit(UCR_OP_EXTRACT, 1, {s}, 0), emit(UCR_OP_EXTRACT, 1, {s}, 1),
                                            emit(UCR_OP_EXTRACT, 1, {s}, 2), a}));
    }
    if (cat == "ramplr" || cat == "ramptb" || cat == "splitlr" || cat == "splittb")
    {
        Val uv = in("texcoord");
        const bool lr = cat == "ramplr" || cat == "splitlr";
        Val t = emit(UCR_OP_EXTRACT, 1, {uv}, lr ? 0u : 1u);
        if (cat == "ramplr" || cat == "ramptb")
            t = emit(UCR_OP_CLAMP, 1, {t, Val::scalar(0.0f), Val::scalar(1.0f)});
        else
            t = emit(UCR_OP_SMOOTHSTEP, 1, {t, in("center"), in("center")});
        Val a = same(lr ? "valuel" : "valueb");
        Val b = same(lr ? "valuer" : "valuet");
        return out(emit(UCR_OP_MIX, w, {a, b, broadcast(t, w)}));
    }
    if (cat == "noise2d" || cat == "noise3d" || cat == "fractal2d" || cat == "fractal3d" ||
        cat == "cellnoise2d" || cat == "cellnoise3d" || cat == "worleynoise2d" || cat == "worleynoise3d")
    {
        const bool flat = cat.find("2d") != std::string::npos;
        const uint32_t dims = flat ? 2u : 3u;
        Val p = resize(in(flat ? "texcoord" : "position"), int(dims));
        if (cat.rfind("noise", 0) == 0)
            return out(emit(UCR_OP_ADD, w, {emit(UCR_OP_MUL, w, {emit(UCR_OP_NOISE, w, {p}, dims), same("amplitude")}),
                                            same("pivot")}));
        if (cat.rfind("fractal", 0) == 0)
            return out(emit(UCR_OP_MUL, w, {emit(UCR_OP_FRACTAL, w, {p, in("octaves"), in("lacunarity"), in("diminish")}, dims),
                                            same("amplitude")}));
        if (cat.rfind("cellnoise", 0) == 0)
            return out(resize(emit(UCR_OP_CELLNOISE, 1, {p}, dims), w));
        return out(emit(UCR_OP_WORLEY, w, {p, in("jitter"), in("style")}, dims));
    }
    if (cat == "transformpoint" || cat == "transformvector" || cat == "transformnormal")
    {
        auto space = [](const std::string& s) { return s == "object" || s == "model" ? UCR_SPACE_OBJECT : UCR_SPACE_WORLD; };
        const std::string from = in("fromspace").str, to = in("tospace").str;
        Val v = in("in");
        if (from.empty() || to.empty() || space(from) == space(to))
            return out(v);
        const uint32_t kind = cat == "transformpoint" ? UCR_TRANSFORM_POINT
                              : cat == "transformvector" ? UCR_TRANSFORM_VECTOR : UCR_TRANSFORM_NORMAL;
        return out(emit(UCR_OP_TRANSFORM, 3, {v}, kind | (space(from) << 4) | (space(to) << 8)));
    }
    if (cat == "rotate3d")
    {
        // mx_rotate_vector3: Rodrigues' formula for v' = v * M.
        Val v = in("in");
        Val axis = emit(UCR_OP_NORMALIZE, 3, {in("axis")});
        Val rad = emit(UCR_OP_MUL, 1, {in("amount"), Val::scalar(UCR_MAT_PI / 180.0f)});
        Val sn = broadcast(emit(UCR_OP_SIN, 1, {rad}), 3);
        Val cs = emit(UCR_OP_COS, 1, {rad});
        Val oc = emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), cs});
        Val d = emit(UCR_OP_MUL, 1, {emit(UCR_OP_DOT, 3, {axis, v}), oc});
        Val r = emit(UCR_OP_ADD, 3, {emit(UCR_OP_MUL, 3, {v, broadcast(cs, 3)}),
                                     emit(UCR_OP_MUL, 3, {emit(UCR_OP_CROSS, 3, {v, axis}), sn})});
        return out(emit(UCR_OP_ADD, 3, {r, emit(UCR_OP_MUL, 3, {axis, broadcast(d, 3)})}));
    }
    if (cat == "over" || cat == "in" || cat == "out" || cat == "mask" || cat == "matte" || cat == "disjointover")
    {
        Val fg = in("fg"), bg = in("bg");
        Val one = constant(4, {1.0f});
        Val fa = emit(UCR_OP_EXTRACT, 1, {fg}, 3), ba = emit(UCR_OP_EXTRACT, 1, {bg}, 3);
        auto inv = [&](const Val& a) { return emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), a}); };
        Val v;
        if (cat == "over")
            v = emit(UCR_OP_ADD, 4, {fg, emit(UCR_OP_MUL, 4, {bg, broadcast(inv(fa), 4)})});
        else if (cat == "in")
            v = emit(UCR_OP_MUL, 4, {fg, broadcast(ba, 4)});
        else if (cat == "out")
            v = emit(UCR_OP_MUL, 4, {fg, broadcast(inv(ba), 4)});
        else if (cat == "mask")
            v = emit(UCR_OP_MUL, 4, {bg, broadcast(fa, 4)});
        else if (cat == "matte")
        {
            Val rgb = emit(UCR_OP_ADD, 3, {emit(UCR_OP_MUL, 3, {resize(fg, 3), broadcast(fa, 3)}),
                                           emit(UCR_OP_MUL, 3, {resize(bg, 3), broadcast(inv(fa), 3)})});
            Val a = emit(UCR_OP_ADD, 1, {fa, emit(UCR_OP_MUL, 1, {ba, inv(fa)})});
            v = emit(UCR_OP_COMBINE, 4, {emit(UCR_OP_EXTRACT, 1, {rgb}, 0), emit(UCR_OP_EXTRACT, 1, {rgb}, 1),
                                         emit(UCR_OP_EXTRACT, 1, {rgb}, 2), a});
        }
        else
        {
            Val sum = emit(UCR_OP_ADD, 1, {fa, ba});
            Val fgRgb = resize(fg, 3), bgRgb = resize(bg, 3);
            Val scaled = emit(UCR_OP_ADD, 3, {fgRgb, emit(UCR_OP_MUL, 3, {bgRgb, broadcast(emit(UCR_OP_DIV, 1, {inv(fa), ba}), 3)})});
            scaled = emit(UCR_OP_SELECT_GT, 3, {emit(UCR_OP_ABS, 1, {ba}), Val::scalar(1.1920929e-7f), scaled, constant(3, {0.0f})});
            Val rgb = emit(UCR_OP_SELECT_GT, 3, {sum, Val::scalar(1.0f), scaled, emit(UCR_OP_ADD, 3, {fgRgb, bgRgb})});
            Val a = emit(UCR_OP_MIN, 1, {sum, Val::scalar(1.0f)});
            v = emit(UCR_OP_COMBINE, 4, {emit(UCR_OP_EXTRACT, 1, {rgb}, 0), emit(UCR_OP_EXTRACT, 1, {rgb}, 1),
                                         emit(UCR_OP_EXTRACT, 1, {rgb}, 2), a});
        }
        (void)one;
        return out(emit(UCR_OP_MIX, 4, {bg, v, broadcast(in("mix"), 4)}));
    }
    if (cat == "geomcolor")
    {
        const float fallback[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        const uint32_t id = _resources.primvarId("displayColor");
        return out(resize(emit(UCR_OP_PRIMVAR, 4, {Val::constant(4, fallback)}, id), w));
    }
    if (cat == "frame")
        return out(emit(UCR_OP_TIME, 1, {}));
    if (cat == "blackbody")
        return out(emit(UCR_OP_BLACKBODY, 3, {in("temperature")}));
    if (cat == "roughness_anisotropy" || cat == "roughness_dual")
    {
        const float eps = 1.1920929e-7f;
        Val x, y;
        if (cat == "roughness_anisotropy")
        {
            Val rough = in("roughness");
            Val r2 = emit(UCR_OP_CLAMP, 1, {emit(UCR_OP_MUL, 1, {rough, rough}), Val::scalar(eps), Val::scalar(1.0f)});
            // anisotropy <= 0 clamps to 0, an aspect of 1: no branch needed.
            Val aspect = emit(UCR_OP_SQRT, 1, {emit(UCR_OP_SUB, 1, {Val::scalar(1.0f),
                                                   emit(UCR_OP_CLAMP, 1, {in("anisotropy"), Val::scalar(0.0f), Val::scalar(0.98f)})})});
            x = emit(UCR_OP_MIN, 1, {emit(UCR_OP_DIV, 1, {r2, aspect}), Val::scalar(1.0f)});
            y = emit(UCR_OP_MUL, 1, {r2, aspect});
        }
        else
        {
            Val rough = in("roughness");
            Val rx = emit(UCR_OP_EXTRACT, 1, {rough}, 0), ry = emit(UCR_OP_EXTRACT, 1, {rough}, 1);
            ry = emit(UCR_OP_SELECT_GT, 1, {Val::scalar(0.0f), ry, rx, ry});
            x = emit(UCR_OP_CLAMP, 1, {emit(UCR_OP_MUL, 1, {rx, rx}), Val::scalar(eps), Val::scalar(1.0f)});
            y = emit(UCR_OP_CLAMP, 1, {emit(UCR_OP_MUL, 1, {ry, ry}), Val::scalar(eps), Val::scalar(1.0f)});
        }
        return out(emit(UCR_OP_COMBINE, 2, {x, y}));
    }
    return false;
}

void Compilation::geometryDirections(const InputFn& in,
                                     const std::function<bool(const std::string&)>& connected,
                                     const char* normal, const char* tangent, const char* coatNormal,
                                     const char* coatTangent)
{
    if (normal && connected(normal))
        store(UCR_SLOT_GEOMETRY_NORMAL, in(normal), 3);
    if (tangent && connected(tangent))
        store(UCR_SLOT_GEOMETRY_TANGENT, in(tangent), 3);
    if (coatNormal && connected(coatNormal))
        store(UCR_SLOT_GEOMETRY_COAT_NORMAL, in(coatNormal), 3);
    if (coatTangent && connected(coatTangent))
        store(UCR_SLOT_GEOMETRY_COAT_TANGENT, in(coatTangent), 3);
}

void Compilation::surfaceOpenPbr(const InputFn& in,
                                 const std::function<bool(const std::string&)>& connected)
{
    for (const SlotInfo& s : kSlots)
        store(s.slot, in(s.name), s.width);
    geometryDirections(in, connected, "geometry_normal", "geometry_tangent", "geometry_coat_normal",
                       "geometry_coat_tangent");
}

// UsdPreviewSurface 2.6 onto OpenPBR.
void Compilation::surfaceUsdPreview(const InputFn& in,
                                    const std::function<bool(const std::string&)>& connected)
{
    const Val specularWorkflow = in("useSpecularWorkflow");
    const Val diffuse = in("diffuseColor");
    const Val ior = in("ior");

    store(UCR_SLOT_BASE_WEIGHT, Val::scalar(1.0f), 1);
    store(UCR_SLOT_BASE_COLOR, diffuse, 3);
    store(UCR_SLOT_SPECULAR_WEIGHT, Val::scalar(1.0f), 1);
    store(UCR_SLOT_SPECULAR_ROUGHNESS, in("roughness"), 1);
    store(UCR_SLOT_SPECULAR_IOR, ior, 1);

    if (specularWorkflow.isConst && specularWorkflow.c[0] == 0.0f)
    {
        store(UCR_SLOT_BASE_METALNESS, in("metallic"), 1);
        store(UCR_SLOT_SPECULAR_COLOR, constant(3, {1.0f}), 3);
    }
    else
    {
        // Specular workflow: F0 is specularColor. OpenPBR tints a dielectric's Fresnel with
        // specular_color in [0, 1], so the largest component sets the IOR and the colour its
        // hue: ior = (1 + sqrt(m)) / (1 - sqrt(m)), color = specularColor / m.
        Val spec = in("specularColor");
        Val m = emit(UCR_OP_MAX, 1, {emit(UCR_OP_EXTRACT, 1, {spec}, 0),
                                     emit(UCR_OP_MAX, 1, {emit(UCR_OP_EXTRACT, 1, {spec}, 1),
                                                          emit(UCR_OP_EXTRACT, 1, {spec}, 2)})});
        m = emit(UCR_OP_CLAMP, 1, {m, Val::scalar(1e-4f), Val::scalar(0.98f)});
        Val sq = emit(UCR_OP_SQRT, 1, {m});
        Val specIor = emit(UCR_OP_DIV, 1, {emit(UCR_OP_ADD, 1, {Val::scalar(1.0f), sq}),
                                           emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), sq})});
        Val color = emit(UCR_OP_DIV, 3, {spec, broadcast(m, 3)});
        if (specularWorkflow.isConst)
        {
            store(UCR_SLOT_BASE_METALNESS, Val::scalar(0.0f), 1);
            store(UCR_SLOT_SPECULAR_IOR, specIor, 1);
            store(UCR_SLOT_SPECULAR_COLOR, color, 3);
        }
        else
        {
            store(UCR_SLOT_BASE_METALNESS,
                  emit(UCR_OP_SELECT_GT, 1, {specularWorkflow, Val::scalar(0.0f), Val::scalar(0.0f), in("metallic")}), 1);
            store(UCR_SLOT_SPECULAR_IOR,
                  emit(UCR_OP_SELECT_GT, 1, {specularWorkflow, Val::scalar(0.0f), specIor, ior}), 1);
            store(UCR_SLOT_SPECULAR_COLOR,
                  emit(UCR_OP_SELECT_GT, 3, {specularWorkflow, Val::scalar(0.0f), color, constant(3, {1.0f})}), 3);
        }
    }

    store(UCR_SLOT_COAT_WEIGHT, in("clearcoat"), 1);
    store(UCR_SLOT_COAT_ROUGHNESS, in("clearcoatRoughness"), 1);
    store(UCR_SLOT_COAT_IOR, Val::scalar(1.5f), 1);
    store(UCR_SLOT_COAT_DARKENING, Val::scalar(0.0f), 1);
    store(UCR_SLOT_EMISSION_LUMINANCE, Val::scalar(1.0f), 1);
    store(UCR_SLOT_EMISSION_COLOR, in("emissiveColor"), 3);

    // opacityThreshold > 0 makes opacity a cut-out mask.
    const Val opacity = in("opacity");
    const Val threshold = in("opacityThreshold");
    if (threshold.isConst && threshold.c[0] <= 0.0f)
        store(UCR_SLOT_GEOMETRY_OPACITY, opacity, 1);
    else
        store(UCR_SLOT_GEOMETRY_OPACITY,
              emit(UCR_OP_SELECT_GT, 1, {threshold, Val::scalar(0.0f),
                                         emit(UCR_OP_SELECT_GE, 1, {opacity, threshold, Val::scalar(1.0f), Val::scalar(0.0f)}),
                                         opacity}),
              1);

    // normal is in tangent space; the default (0, 0, 1) is the surface's own.
    if (connected("normal"))
    {
        Val n = in("normal");
        Val t = emit(UCR_OP_MUL, 3, {geomProp("Tworld", 3), broadcast(emit(UCR_OP_EXTRACT, 1, {n}, 0), 3)});
        Val b = emit(UCR_OP_MUL, 3, {geomProp("Bworld", 3), broadcast(emit(UCR_OP_EXTRACT, 1, {n}, 1), 3)});
        Val z = emit(UCR_OP_MUL, 3, {geomProp("Nworld", 3), broadcast(emit(UCR_OP_EXTRACT, 1, {n}, 2), 3)});
        store(UCR_SLOT_GEOMETRY_NORMAL,
              emit(UCR_OP_NORMALIZE, 3, {emit(UCR_OP_ADD, 3, {emit(UCR_OP_ADD, 3, {t, b}), z})}), 3);
    }
}

// glTF PBR 2.0 (ND_gltf_pbr_surfaceshader) onto OpenPBR 1.1.
void Compilation::surfaceGltfPbr(const InputFn& in,
                                 const std::function<bool(const std::string&)>& connected)
{
    const Val baseColor = in("base_color");
    store(UCR_SLOT_BASE_WEIGHT, Val::scalar(1.0f), 1);
    store(UCR_SLOT_BASE_COLOR, baseColor, 3);
    store(UCR_SLOT_BASE_METALNESS, in("metallic"), 1);
    store(UCR_SLOT_SPECULAR_WEIGHT, in("specular"), 1);
    store(UCR_SLOT_SPECULAR_COLOR, in("specular_color"), 3);
    store(UCR_SLOT_SPECULAR_ROUGHNESS, in("roughness"), 1);
    store(UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY, in("anisotropy_strength"), 1);
    store(UCR_SLOT_SPECULAR_IOR, in("ior"), 1);

    // Clearcoat (glTF clearcoat uses IOR 1.5 and no coat darkening).
    store(UCR_SLOT_COAT_WEIGHT, in("clearcoat"), 1);
    store(UCR_SLOT_COAT_ROUGHNESS, in("clearcoat_roughness"), 1);
    store(UCR_SLOT_COAT_IOR, Val::scalar(1.5f), 1);
    store(UCR_SLOT_COAT_DARKENING, Val::scalar(0.0f), 1);

    // Sheen -> OpenPBR fuzz: derive weight from max channel so black sheen keeps fuzz off.
    const Val sheen = in("sheen_color");
    Val sheenMax = emit(UCR_OP_MAX, 1, {emit(UCR_OP_EXTRACT, 1, {sheen}, 0),
                                        emit(UCR_OP_MAX, 1, {emit(UCR_OP_EXTRACT, 1, {sheen}, 1),
                                                             emit(UCR_OP_EXTRACT, 1, {sheen}, 2)})});
    if (sheenMax.isConst && sheenMax.c[0] <= 0.0f)
    {
        store(UCR_SLOT_FUZZ_WEIGHT, Val::scalar(0.0f), 1);
    }
    else
    {
        Val denom = emit(UCR_OP_MAX, 1, {sheenMax, Val::scalar(1e-6f)});
        store(UCR_SLOT_FUZZ_WEIGHT, emit(UCR_OP_CLAMP, 1, {sheenMax, Val::scalar(0.0f), Val::scalar(1.0f)}), 1);
        store(UCR_SLOT_FUZZ_COLOR, emit(UCR_OP_DIV, 3, {sheen, broadcast(denom, 3)}), 3);
        store(UCR_SLOT_FUZZ_ROUGHNESS, in("sheen_roughness"), 1);
    }

    // Iridescence -> thin film (glTF thickness is in nm, OpenPBR in micrometers).
    store(UCR_SLOT_THIN_FILM_WEIGHT, in("iridescence"), 1);
    store(UCR_SLOT_THIN_FILM_IOR, in("iridescence_ior"), 1);
    store(UCR_SLOT_THIN_FILM_THICKNESS, emit(UCR_OP_MUL, 1, {in("iridescence_thickness"), Val::scalar(0.001f)}), 1);

    // Transmission & volume: thickness == 0 is thin-walled tinted by base_color; thickness > 0 uses
    // volumetric attenuation_color and attenuation_distance.
    store(UCR_SLOT_TRANSMISSION_WEIGHT, in("transmission"), 1);
    const Val thickness = in("thickness");
    const Val attDist = in("attenuation_distance");
    const Val attColor = in("attenuation_color");
    if (thickness.isConst && thickness.c[0] <= 0.0f)
    {
        store(UCR_SLOT_GEOMETRY_THIN_WALLED, Val::scalar(1.0f), 1);
        store(UCR_SLOT_TRANSMISSION_COLOR, baseColor, 3);
        store(UCR_SLOT_TRANSMISSION_DEPTH, Val::scalar(0.0f), 1);
    }
    else
    {
        store(UCR_SLOT_GEOMETRY_THIN_WALLED,
              emit(UCR_OP_SELECT_GT, 1, {thickness, Val::scalar(0.0f), Val::scalar(0.0f), Val::scalar(1.0f)}), 1);
        store(UCR_SLOT_TRANSMISSION_DEPTH, attDist, 1);
        store(UCR_SLOT_TRANSMISSION_COLOR,
              emit(UCR_OP_SELECT_GT, 3, {thickness, Val::scalar(0.0f), attColor, baseColor}), 3);
    }

    // Dispersion: glTF dispersion = 20 / abbe_number.
    const Val disp = in("dispersion");
    if (!disp.isConst || disp.c[0] > 0.0f)
    {
        Val safeDisp = emit(UCR_OP_MAX, 1, {disp, Val::scalar(1e-4f)});
        store(UCR_SLOT_TRANSMISSION_DISPERSION_SCALE,
              emit(UCR_OP_SELECT_GT, 1, {disp, Val::scalar(0.0f), Val::scalar(1.0f), Val::scalar(0.0f)}), 1);
        store(UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER,
              emit(UCR_OP_DIV, 1, {Val::scalar(20.0f), safeDisp}), 1);
    }

    // Emission.
    store(UCR_SLOT_EMISSION_LUMINANCE, in("emissive_strength"), 1);
    store(UCR_SLOT_EMISSION_COLOR, in("emissive"), 3);

    // Alpha mode: 0 = OPAQUE, 1 = MASK, 2 = BLEND.
    const Val alpha = in("alpha");
    const Val alphaMode = in("alpha_mode");
    const Val cutoff = in("alpha_cutoff");
    int mode = 0;
    if (alphaMode.isString)
        mode = alphaMode.str == "MASK" ? 1 : (alphaMode.str == "BLEND" ? 2 : 0);
    else if (alphaMode.isConst)
        mode = int(std::lround(alphaMode.c[0]));
    if (mode == 0)
        store(UCR_SLOT_GEOMETRY_OPACITY, Val::scalar(1.0f), 1);
    else if (mode == 1)
        store(UCR_SLOT_GEOMETRY_OPACITY,
              emit(UCR_OP_SELECT_GE, 1, {alpha, cutoff, Val::scalar(1.0f), Val::scalar(0.0f)}), 1);
    else
        store(UCR_SLOT_GEOMETRY_OPACITY, alpha, 1);

    geometryDirections(in, connected, "normal", "tangent", "clearcoat_normal");
}

InputFn Compilation::inputsOf(const NetworkNode& node, const mx::ConstNodeDefPtr& def)
{
    return [this, &node, def](const std::string& name) -> Val {
        auto i = node.inputs.find(name);
        if (i == node.inputs.end())
            return inputDefault(def, name);
        mx::InputPtr decl = def->getActiveInput(name);
        const int width = decl ? typeWidth(decl->getType()) : 0;
        if (i->second.connected())
        {
            Val v = networkOutput(i->second.upstreamNode, i->second.upstreamOutput);
            return v.valid ? resize(v, width ? width : v.width) : inputDefault(def, name);
        }
        if (i->second.value.kind == ParamValue::Kind::Floats)
        {
            float v[4] = {0, 0, 0, 0};
            for (size_t k = 0; k < i->second.value.floats.size() && k < 4; ++k)
                v[k] = i->second.value.floats[k];
            return Val::constant(width ? width : 1, v);
        }
        return inputDefault(def, name);
    };
}

bool Compilation::runDisplacement()
{
    std::fill(_result->slots, _result->slots + UCR_SLOT_STORAGE, 0.0f);
    const auto found = _network.nodes.find(_network.displacementNode);
    if (found == _network.nodes.end())
        return false;
    const mx::ConstNodeDefPtr def = _library->getNodeDef(found->second.nodeDef);
    if (!def)
    {
        warn("unknown displacement " + found->second.nodeDef);
        return false;
    }
    const InputFn in = inputsOf(found->second, def);
    if (def->getNodeString() != "displacement" && def->getNodeString() != "UsdPreviewSurface")
    {
        warn("unsupported displacement " + def->getNodeString());
        return false;
    }
    Val amount = in("displacement");
    if (def->getNodeString() == "displacement")
        amount = emit(UCR_OP_MUL, amount.width, {amount, broadcast(in("scale"), amount.width)});
    if (amount.width == 1)
        store(2, amount, 1);  // along the normal
    else
        store(0, amount, 3);
    allocateRegisters();
    return !_result->code.empty() || _result->slots[0] != 0.0f || _result->slots[1] != 0.0f ||
           _result->slots[2] != 0.0f;
}

bool Compilation::medium(const std::string& nodeName, Medium* result)
{
    const Val zero = constant(3, {0.0f});
    result->first = result->second = zero;
    result->anisotropy = Val::scalar(0.0f);
    const auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end() || ++_depth > 64)
        return false;
    const NetworkNode& node = found->second;
    const mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
    bool known = def != nullptr;
    if (known)
    {
        const std::string cat = def->getNodeString();
        const InputFn in = inputsOf(node, def);
        const auto operand = [&](const char* name) {
            Medium m;
            const auto i = node.inputs.find(name);
            if (i != node.inputs.end() && i->second.connected())
                known = medium(i->second.upstreamNode, &m) && known;
            else
            {
                m.first = m.second = zero;
                m.anisotropy = Val::scalar(0.0f);
            }
            return m;
        };
        if (cat == "absorption_vdf")
            result->first = in("absorption");
        else if (cat == "anisotropic_vdf")
        {
            result->first = in("absorption");
            result->second = in("scattering");
            result->anisotropy = in("anisotropy");
        }
        else if (cat == "uniform_edf")
            result->first = in("color");
        else if (cat == "add" || cat == "mix")
        {
            Medium a = operand(cat == "add" ? "in1" : "fg"), b = operand(cat == "add" ? "in2" : "bg");
            if (cat == "mix")
            {
                const Val w = broadcast(in("mix"), 3);
                const Val rest = emit(UCR_OP_SUB, 3, {constant(3, {1.0f}), w});
                for (Val* v : {&a.first, &a.second})
                    *v = emit(UCR_OP_MUL, 3, {*v, w});
                for (Val* v : {&b.first, &b.second})
                    *v = emit(UCR_OP_MUL, 3, {*v, rest});
            }
            result->first = emit(UCR_OP_ADD, 3, {a.first, b.first});
            result->second = emit(UCR_OP_ADD, 3, {a.second, b.second});
            // One phase function stands for both: each as much as it scatters.
            const Val third = constant(3, {1.0f / 3.0f});
            const Val wa = emit(UCR_OP_DOT, 3, {a.second, third}), wb = emit(UCR_OP_DOT, 3, {b.second, third});
            const Val sum = emit(UCR_OP_MAX, 1, {emit(UCR_OP_ADD, 1, {wa, wb}), Val::scalar(1e-20f)});
            result->anisotropy =
                emit(UCR_OP_DIV, 1, {emit(UCR_OP_ADD, 1, {emit(UCR_OP_MUL, 1, {a.anisotropy, wa}),
                                                          emit(UCR_OP_MUL, 1, {b.anisotropy, wb})}), sum});
        }
        else if (cat == "multiply")
        {
            *result = operand("in1");
            const Val w = broadcast(in("in2"), 3);
            result->first = emit(UCR_OP_MUL, 3, {result->first, w});
            result->second = emit(UCR_OP_MUL, 3, {result->second, w});
        }
        else
            known = false;
    }
    if (!known)
        warn("unsupported medium " + node.nodeDef);
    --_depth;
    return known;
}

bool Compilation::runVolume()
{
    std::fill(_result->slots, _result->slots + UCR_SLOT_STORAGE, 0.0f);
    const auto found = _network.nodes.find(_network.volumeNode);
    if (found == _network.nodes.end())
        return false;
    const mx::ConstNodeDefPtr def = _library->getNodeDef(found->second.nodeDef);
    if (!def || def->getNodeString() != "volume")
    {
        warn("unsupported volume " + found->second.nodeDef);
        return false;
    }
    bool known = true;
    for (const char* input : {"vdf", "edf"})
    {
        const auto i = found->second.inputs.find(input);
        if (i == found->second.inputs.end() || !i->second.connected())
            continue;
        Medium m;
        known = medium(i->second.upstreamNode, &m) && known;
        if (std::string(input) == "edf")
        {
            store(UCR_VOLUME_SLOT_EMISSION, m.first, 3);
            continue;
        }
        store(UCR_VOLUME_SLOT_ABSORPTION, m.first, 3);
        store(UCR_VOLUME_SLOT_SCATTERING, m.second, 3);
        store(UCR_VOLUME_SLOT_ANISOTROPY, m.anisotropy, 1);
    }
    allocateRegisters();
    return known;
}

bool Compilation::run()
{
    defaultSlots(_result->slots);
    auto found = _network.nodes.find(_network.surfaceNode);
    if (found == _network.nodes.end())
        return false;
    const NetworkNode& surface = found->second;
    mx::ConstNodeDefPtr def = _library->getNodeDef(surface.nodeDef);
    if (!def)
    {
        warn("unknown surface " + surface.nodeDef);
        return false;
    }
    const std::string cat = def->getNodeString();

    auto connected = [&surface](const std::string& name) {
        auto i = surface.inputs.find(name);
        return i != surface.inputs.end() && i->second.connected();
    };
    const InputFn in = inputsOf(surface, def);

    bool known = true;
    if (cat == "open_pbr_surface")
        surfaceOpenPbr(in, connected);
    else if (cat == "UsdPreviewSurface")
        surfaceUsdPreview(in, connected);
    else if (cat == "gltf_pbr")
        surfaceGltfPbr(in, connected);
    else if (cat == "surface_unlit")
    {
        store(UCR_SLOT_BASE_WEIGHT, Val::scalar(0.0f), 1);
        store(UCR_SLOT_SPECULAR_WEIGHT, Val::scalar(0.0f), 1);
        store(UCR_SLOT_SPECULAR_IOR, Val::scalar(1.0f), 1);
        store(UCR_SLOT_SPECULAR_ROUGHNESS, Val::scalar(0.0f), 1);
        store(UCR_SLOT_EMISSION_LUMINANCE, in("emission"), 1);
        store(UCR_SLOT_EMISSION_COLOR, in("emission_color"), 3);
        store(UCR_SLOT_TRANSMISSION_WEIGHT, in("transmission"), 1);
        store(UCR_SLOT_TRANSMISSION_COLOR, in("transmission_color"), 3);
        store(UCR_SLOT_GEOMETRY_THIN_WALLED, Val::scalar(1.0f), 1);
        store(UCR_SLOT_GEOMETRY_OPACITY, in("opacity"), 1);
    }
    else if (cat == "standard_surface")
    {
        mx::ConstNodeDefPtr translation = _library->getNodeDef("ND_standard_surface_to_open_pbr_surface");
        if (!translation)
        {
            warn("ND_standard_surface_to_open_pbr_surface is missing from the libraries");
            return false;
        }
        // The translation leaves the inputs standard_surface has no counterpart for at their
        // defaults.
        for (const SlotInfo& s : kSlots)
            if (translation->getActiveOutput(std::string(s.name) + "_out"))
                store(s.slot, nodeOutput(translation, std::string(s.name) + "_out", in, "surface/translation"), s.width);
        geometryDirections(in, connected, "normal", "tangent", "coat_normal");
    }
    else
    {
        warn("unsupported surface " + cat);
        known = false;
    }

    allocateRegisters();
    const float opacity = _result->slots[UCR_SLOT_GEOMETRY_OPACITY];
    bool varyingOpacity = false;
    for (const UcrInstr& i : _result->code)
        if ((i.op & 0xffffu) == UCR_OP_STORE && i.imm == UCR_SLOT_GEOMETRY_OPACITY)
            varyingOpacity = true;
    if (opacity < 1.0f || varyingOpacity)
        _result->flags |= UCR_MATERIAL_HAS_OPACITY;
    bool varyingEmission = false;
    for (const UcrInstr& i : _result->code)
    {
        // A store covers slots [imm, imm + width).
        const uint32_t first = i.imm, last = i.imm + ((i.op >> 16) & 0xfu);
        const auto covers = [&](uint32_t slot, uint32_t n) { return first < slot + n && slot < last; };
        if ((i.op & 0xffffu) == UCR_OP_STORE &&
            (covers(UCR_SLOT_EMISSION_LUMINANCE, 1) || covers(UCR_SLOT_EMISSION_COLOR, 3)))
            varyingEmission = true;
    }
    const float* emissionColor = _result->slots + UCR_SLOT_EMISSION_COLOR;
    if (varyingEmission)
        _result->flags |= UCR_MATERIAL_EMISSIVE | UCR_MATERIAL_VARYING_EMISSION;
    else if (_result->slots[UCR_SLOT_EMISSION_LUMINANCE] > 0.0f &&
             (emissionColor[0] > 0.0f || emissionColor[1] > 0.0f || emissionColor[2] > 0.0f))
        _result->flags |= UCR_MATERIAL_EMISSIVE;

    // The OpenPBR features the material needs: a slot that is not zero, or that the program
    // writes.
    auto used = [this](int slot) {
        if (_result->slots[slot] != 0.0f)
            return true;
        for (const UcrInstr& i : _result->code)
            if ((i.op & 0xffffu) == UCR_OP_STORE && i.imm == uint32_t(slot))
                return true;
        return false;
    };
    uint32_t features = 0;
    if (used(UCR_SLOT_COAT_WEIGHT) || used(UCR_SLOT_FUZZ_WEIGHT))
        features |= UCR_FEATURE_COAT_FUZZ;
    if (used(UCR_SLOT_TRANSMISSION_WEIGHT) || used(UCR_SLOT_SUBSURFACE_WEIGHT))
        features |= UCR_FEATURE_TRANSLUCENCY;
    if ((features & UCR_FEATURE_TRANSLUCENCY) && used(UCR_SLOT_TRANSMISSION_DISPERSION_SCALE))
        features |= UCR_FEATURE_DISPERSION;
    if (used(UCR_SLOT_BASE_METALNESS))
        features |= UCR_FEATURE_METALLIC;
    _result->flags |= features << UCR_MATERIAL_FEATURE_SHIFT;
    return known;
}

}  // namespace

std::string disassemble(const CompiledMaterial& material)
{
    static const std::map<uint32_t, const char*> names = {
        {UCR_OP_CONST, "const"}, {UCR_OP_STORE, "store"}, {UCR_OP_SPLAT, "splat"},
        {UCR_OP_EXTRACT, "extract"}, {UCR_OP_COMBINE, "combine"}, {UCR_OP_MOVE, "move"},
        {UCR_OP_ADD, "add"}, {UCR_OP_SUB, "sub"}, {UCR_OP_MUL, "mul"}, {UCR_OP_DIV, "div"},
        {UCR_OP_MOD, "mod"}, {UCR_OP_POW, "pow"}, {UCR_OP_MIN, "min"}, {UCR_OP_MAX, "max"},
        {UCR_OP_ATAN2, "atan2"}, {UCR_OP_ABS, "abs"}, {UCR_OP_SIGN, "sign"},
        {UCR_OP_FLOOR, "floor"}, {UCR_OP_CEIL, "ceil"}, {UCR_OP_ROUND, "round"},
        {UCR_OP_FRACT, "fract"}, {UCR_OP_SQRT, "sqrt"}, {UCR_OP_EXP, "exp"}, {UCR_OP_LN, "ln"},
        {UCR_OP_SIN, "sin"}, {UCR_OP_COS, "cos"}, {UCR_OP_TAN, "tan"}, {UCR_OP_ASIN, "asin"},
        {UCR_OP_ACOS, "acos"}, {UCR_OP_CLAMP, "clamp"}, {UCR_OP_MIX, "mix"},
        {UCR_OP_SMOOTHSTEP, "smoothstep"}, {UCR_OP_SELECT_GT, "select_gt"},
        {UCR_OP_SELECT_GE, "select_ge"}, {UCR_OP_SELECT_EQ, "select_eq"}, {UCR_OP_AND, "and"},
        {UCR_OP_OR, "or"}, {UCR_OP_NOT, "not"}, {UCR_OP_XOR, "xor"}, {UCR_OP_DOT, "dot"},
        {UCR_OP_CROSS, "cross"}, {UCR_OP_LENGTH, "length"}, {UCR_OP_NORMALIZE, "normalize"},
        {UCR_OP_LUMINANCE, "luminance"}, {UCR_OP_RGB_TO_HSV, "rgbtohsv"},
        {UCR_OP_HSV_TO_RGB, "hsvtorgb"}, {UCR_OP_POSITION, "position"}, {UCR_OP_NORMAL, "normal"},
        {UCR_OP_TANGENT, "tangent"}, {UCR_OP_BITANGENT, "bitangent"}, {UCR_OP_PRIMVAR, "primvar"},
        {UCR_OP_TIME, "time"}, {UCR_OP_IMAGE, "image"}, {UCR_OP_NOISE, "noise"},
        {UCR_OP_FRACTAL, "fractal"}, {UCR_OP_CELLNOISE, "cellnoise"}, {UCR_OP_WORLEY, "worley"},
        {UCR_OP_BLACKBODY, "blackbody"}, {UCR_OP_TRANSFORM, "transform"}};
    std::ostringstream out;
    for (size_t pc = 0; pc < material.code.size(); ++pc)
    {
        const UcrInstr& i = material.code[pc];
        const uint32_t op = i.op & 0xffffu;
        auto name = names.find(op);
        out << "  " << pc << ": " << (name != names.end() ? name->second : "?") << "." << ((i.op >> 16) & 0xfu);
        if (op != UCR_OP_STORE)
            out << " r" << i.dst;
        for (int k = 0; k < 4; ++k)
        {
            const uint32_t a = (i.args >> (8 * k)) & 0xffu;
            if (a != 0 || k == 0)
                out << " r" << a;
        }
        out << " #" << i.imm;
        if (op == UCR_OP_CONST)
        {
            out << " (";
            for (uint32_t k = 0; k < ((i.op >> 16) & 0xfu); ++k)
                out << (k ? ", " : "") << material.constants[i.imm + k];
            out << ")";
        }
        out << "\n";
    }
    return out.str();
}

void defaultSlots(float* slots)
{
    ucr_material_set_defaults(slots);
}

MaterialCompiler::MaterialCompiler(mx::ConstDocumentPtr library)
    : _library(std::move(library))
{
}

bool MaterialCompiler::compile(const NetworkDesc& network, MaterialResources& resources,
                               CompiledMaterial* result) const
{
    *result = CompiledMaterial();
    Compilation compilation(_library, network, resources, result);
    return compilation.run();
}

bool MaterialCompiler::compileDisplacement(const NetworkDesc& network, MaterialResources& resources,
                                           CompiledMaterial* result) const
{
    *result = CompiledMaterial();
    if (network.displacementNode.empty())
        return false;
    Compilation compilation(_library, network, resources, result);
    return compilation.runDisplacement();
}

bool MaterialCompiler::compileVolume(const NetworkDesc& network, MaterialResources& resources,
                                     CompiledMaterial* result) const
{
    *result = CompiledMaterial();
    Compilation compilation(_library, network, resources, result);
    return compilation.runVolume();
}

std::string MaterialCompiler::nodeDefForShaderId(const std::string& id)
{
    static const std::map<std::string, std::string> ids = {
        {"UsdPreviewSurface", "ND_UsdPreviewSurface_surfaceshader"},
        {"UsdUVTexture", "ND_UsdUVTexture_23"},
        {"UsdTransform2d", "ND_UsdTransform2d"},
        {"UsdPrimvarReader_float", "ND_UsdPrimvarReader_float"},
        {"UsdPrimvarReader_float2", "ND_UsdPrimvarReader_vector2"},
        {"UsdPrimvarReader_float3", "ND_UsdPrimvarReader_vector3"},
        {"UsdPrimvarReader_float4", "ND_UsdPrimvarReader_vector4"},
        {"UsdPrimvarReader_int", "ND_UsdPrimvarReader_integer"},
        {"UsdPrimvarReader_normal", "ND_UsdPrimvarReader_vector3"},
        {"UsdPrimvarReader_point", "ND_UsdPrimvarReader_vector3"},
        {"UsdPrimvarReader_vector", "ND_UsdPrimvarReader_vector3"},
        {"UsdPrimvarReader_string", "ND_UsdPrimvarReader_string"},
    };
    auto found = ids.find(id);
    return found != ids.end() ? found->second : id;
}

}  // namespace ucr
