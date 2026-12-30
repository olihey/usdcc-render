#include "material/compiler.h"

#include "material/deep_stack.h"
#include "material/expand.h"

#include "kernel/material/material_eval.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Geom.h>
#include <MaterialXCore/Interface.h>
#include <MaterialXCore/Node.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <set>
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
    float uvScale[2] = {1.0f, 1.0f};
    bool hasUvScale = false;
    bool valid = false;  // false: unknown (no input, unsupported node)

    static Val constant(int width, std::initializer_list<float> v)
    {
        return constant(width, v.begin());
    }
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
    std::vector<Val> columns;  // of a matrix that varies
    bool isMatrix() const { return !matrix.empty() || !columns.empty(); }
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
    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
    bool primvar(uint32_t, float*) { return false; }
    void position(uint32_t, float* o) { o[0] = o[1] = o[2] = o[3] = 0.0f; }
    void normal(uint32_t, float* o) { o[0] = o[1] = o[3] = 0.0f; o[2] = 1.0f; }
    void tangent(uint32_t, float* o) { o[1] = o[2] = o[3] = 0.0f; o[0] = 1.0f; }
    void bitangent(uint32_t, float* o) { o[0] = o[2] = o[3] = 0.0f; o[1] = 1.0f; }
    void viewDirection(uint32_t, float* o) { o[0] = o[1] = o[3] = 0.0f; o[2] = -1.0f; }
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
        , _network(expandClosures(library, network))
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
    bool _ofVolume = false;  // which emits in all directions
    Val towardsViewer(const Val& normal);
    Val cone(const NetworkNode& node, const InputFn& in);
    Val profile(const NetworkNode& node, const InputFn& in);
    Medium addMedia(const Medium& a, const Medium& b);
    Medium scaleMedium(const Medium& m, const Val& by);
    // What a displacement shader moves a point by: along the normal, or a vector in the tangent space.
    bool displacement(const std::string& nodeName, Val* offset);
    // What a volume shader's medium and its emission come to.
    bool volume(const std::string& nodeName, Medium* vdf, Medium* edf);
    // Adds mix * fg to (1 - mix) * bg.
    Medium mixMedia(const Medium& fg, const Medium& bg, const Val& mix);
    // Reads the inputs of one of the network's own nodes.
    InputFn inputsOf(const NetworkNode& node, const mx::ConstNodeDefPtr& def);
    // Emission
    Val emit(uint32_t op, int width, std::initializer_list<Val> args, uint32_t imm = 0,
             uint32_t extraArgs = 0, uint32_t extraOp = 0);
    int materialise(const Val& v);
    Val broadcast(const Val& v, int width);
    Val resize(const Val& v, int width, bool alphaOne = false);
    Val constant(int width, std::initializer_list<float> values);
    // Sets an input of the surface that is being translated (_current).
    void store(int slot, const Val& v, int width);

    // Surfaces and closures as sums; see the head of their part below.
    struct Weight;
    struct Lobe;
    struct Term;
    struct Surface;
    struct Part;
    struct Mix;
    Val times(const Val& a, const Val& b);
    Val plus(const Val& a, const Val& b);
    Val over(const Val& a, const Val& b);  // a / b, for a b that is not negative
    Val rest(const Val& a);                // 1 - a
    Val unit(const Val& v);                // clamped to 0..1
    Val largest(const Val& color);
    Val blend(const Val& a, const Val& b, const Val& amount);
    Weight weighted(Weight w, const Val& amount, bool left);
    Weight product(Weight a, const Weight& b);
    Weight sum(const Weight& a, const Weight& b, Val* share);
    Weight total(std::vector<Weight> weights);
    Val value(const Weight& w);
    Val ratio(const Weight& a, const Weight& b);
    bool bsdf(const std::string& nodeName, std::vector<Term>* out);
    bool lobes(const NetworkNode& node, const InputFn& in, const std::string& cat, std::vector<Lobe>* out);
    void roughness(const Val& alphas, Lobe* lobe);
    void tint(Lobe* lobe, const Val& by);
    void fillWith(Lobe* lobe, const Medium& inside);
    void layer(const std::vector<Term>& top, const std::vector<Term>& base, std::vector<Term>* out);
    Val seenThrough(const Lobe& lobe);
    Val conductorFresnel(const Val& n, const Val& k, float c);
    void place(const std::vector<Lobe>& stack, const Weight& weight, std::vector<Part>* out);
    Val get(const Surface& s, int slot, int width) const;
    bool merge(const Surface& a, const Surface& b, const Val& share, bool force, Surface* out);
    bool scale(Surface* s, const Val& by);
    bool surface(const std::string& nodeName, Mix* out);
    void combine(const Mix& fg, const Mix& bg, const Val& amount, Mix* out);
    Val facing();
    void lightEmission(Mix* mix, const Val& less);
    void immerse(Surface* s);
    void finish(Mix* mix);
    void write(const Surface& s, CompiledMaterial* out);
    void describe(CompiledMaterial* material) const;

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
    void surfaceUsdPreview(const NetworkNode& surface, const InputFn& in,
                           const std::function<bool(const std::string&)>& connected);
    void surfaceGltfPbr(const InputFn& in, const std::function<bool(const std::string&)>& connected);
    void surfaceDisneyPrincipled(const InputFn& in);
    bool surfaceClosure(const NetworkNode& surface, const InputFn& in, Mix* out);
    void geometryDirections(const InputFn& in, const std::function<bool(const std::string&)>& connected,
                            const char* normal, const char* tangent, const char* coatNormal,
                            const char* coatTangent = nullptr);

    // Hextile helpers (MaterialX mx_hextile.glsl)
    struct HextileCoords
    {
        Val coords[3];
        Val weights;    // vector3
        Val rotations;  // vector3 (radians)
    };
    HextileCoords hextileCoord(const Val& coord, const Val& rotation, const Val& rotationRange,
                               const Val& scale, const Val& scaleRange, const Val& offset,
                               const Val& offsetRange);
    Val hextileBlendWeights(const Val& lumaWeights, const Val& tileWeights, const Val& falloff);
    Val diffuseColor(const Val& color, const Val& roughness, bool burley);
    Val charlieToFuzz(Val* roughness);
    Val fuzzMean(const Val& roughness);
    Val underFuzz(const Val& color, const Val& weight, const Val& roughness);
    std::vector<Val> columnsOf(const Val& m);
    Val inverse(const std::vector<Val>& m, std::vector<Val>* rows);
    bool varyingMatrix(const std::string& cat, int n, const InputFn& in, Val* result);
    Val rotateAroundAxis(const Val& v, const Val& axis, const Val& angleRad);
    std::string shiftTag() const;

    void warn(const std::string& message)
    {
        if (std::find(_result->warnings.begin(), _result->warnings.end(), message) ==
            _result->warnings.end())
            _result->warnings.push_back(message);
    }

    mx::ConstDocumentPtr _library;
    const NetworkDesc _network;
    MaterialResources& _resources;
    CompiledMaterial* _result;

    struct VInstr
    {
        UcrInstr instr = {0, 0, 0, 0};
        int dst = -1;     // virtual register written, -1 for stores
        int args[4] = {-1, -1, -1, -1};
    };
    std::vector<VInstr> _code;  // of all the surfaces, without what stores their inputs (write)
    std::vector<float> _constants;
    int _nextVreg = 0;
    std::vector<Val> _amounts;  // that weights have as factors
    Surface* _current = nullptr;
    std::map<std::string, Val> _networkMemo;
    std::map<std::string, Val> _graphMemo;
    // Common subexpressions: the register that already holds an instruction's result.
    std::map<std::string, int> _cse;
    std::map<std::string, int> _scopes;
    int _nextScope = 1;
    int _depth = 0;
    float _uvShift[2] = {0.0f, 0.0f};
    bool _hasUvShift = false;
};

std::string Compilation::shiftTag() const
{
    if (!_hasUvShift)
        return {};
    return "@s" + std::to_string(_uvShift[0]) + "," + std::to_string(_uvShift[1]);
}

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
    in.instr.imm = uint32_t(_constants.size());
    for (int k = 0; k < std::max(v.width, 1); ++k)
        _constants.push_back(v.c[k]);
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
                      uint32_t extraArgs, uint32_t extraOp)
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
        program[n++] = UcrInstr{encodeOp(op, width) | extraOp, 7, packed, imm};
        program[n++] = UcrInstr{encodeOp(UCR_OP_STORE, 4), 0, 7, 0};
        float out[UCR_SLOT_STORAGE] = {};
        NullEnv env;
        ucr_material_run(program, uint32_t(n), constants, out, env);
        return Val::constant(width, out);
    }

    // Propagate constant UV scale factors so UCR_OP_IMAGE carries an accurate mip LOD bias.
    bool outHasUvScale = false;
    float outUvScale[2] = {1.0f, 1.0f};
    if (args.size() >= 1)
    {
        const Val& a = *args.begin();
        if (op == UCR_OP_MOVE || op == UCR_OP_SPLAT)
        {
            outHasUvScale = a.hasUvScale;
            outUvScale[0] = a.uvScale[0];
            outUvScale[1] = a.uvScale[1];
        }
        else if (op == UCR_OP_EXTRACT && a.hasUvScale)
        {
            outHasUvScale = true;
            outUvScale[0] = outUvScale[1] = a.uvScale[imm & 1u];
        }
        else if (op == UCR_OP_COMBINE && width >= 2 && args.size() >= 2)
        {
            const Val& b = *(args.begin() + 1);
            if (a.hasUvScale || b.hasUvScale)
            {
                outHasUvScale = true;
                outUvScale[0] = a.hasUvScale ? a.uvScale[0] : 0.0f;
                outUvScale[1] = b.hasUvScale ? b.uvScale[0] : 0.0f;
            }
        }
        else if (args.size() == 2)
        {
            const Val& b = *(args.begin() + 1);
            if (op == UCR_OP_ADD || op == UCR_OP_SUB)
            {
                if (a.hasUvScale && b.isConst)
                {
                    outHasUvScale = true;
                    outUvScale[0] = a.uvScale[0];
                    outUvScale[1] = a.uvScale[1];
                }
                else if (b.hasUvScale && a.isConst)
                {
                    outHasUvScale = true;
                    outUvScale[0] = b.uvScale[0];
                    outUvScale[1] = b.uvScale[1];
                }
                else if (a.hasUvScale && b.hasUvScale)
                {
                    outHasUvScale = true;
                    outUvScale[0] = std::max(a.uvScale[0], b.uvScale[0]);
                    outUvScale[1] = std::max(a.uvScale[1], b.uvScale[1]);
                }
            }
            else if (op == UCR_OP_MUL)
            {
                if (a.hasUvScale && b.isConst)
                {
                    outHasUvScale = true;
                    outUvScale[0] = a.uvScale[0] * std::fabs(b.c[0]);
                    outUvScale[1] = a.uvScale[1] * std::fabs(b.c[b.width > 1 ? 1 : 0]);
                }
                else if (b.hasUvScale && a.isConst)
                {
                    outHasUvScale = true;
                    outUvScale[0] = b.uvScale[0] * std::fabs(a.c[0]);
                    outUvScale[1] = b.uvScale[1] * std::fabs(a.c[a.width > 1 ? 1 : 0]);
                }
            }
            else if (op == UCR_OP_DIV && a.hasUvScale && b.isConst)
            {
                const float bx = std::fabs(b.c[0]);
                const float by = std::fabs(b.c[b.width > 1 ? 1 : 0]);
                if (bx > 1e-6f && by > 1e-6f)
                {
                    outHasUvScale = true;
                    outUvScale[0] = a.uvScale[0] / bx;
                    outUvScale[1] = a.uvScale[1] / by;
                }
            }
        }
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
        // x * 0: what a layer without weight does to everything in it.
        const float zeros[4] = {};
        if (op == UCR_OP_MUL && (allEqual(a, width, 0.0f) || allEqual(b, width, 0.0f)))
            return Val::constant(width, zeros);
    }
    // A mix of two constants that are the same, whatever it goes by: a part neither side has.
    if (op == UCR_OP_MIX && args.size() == 3 && args.begin()[0].isConst && args.begin()[1].isConst)
    {
        const Val& a = args.begin()[0];
        const Val& b = args.begin()[1];
        bool same = a.valid && b.valid && a.width == width && b.width == width;
        for (int k = 0; same && k < width; ++k)
            same = a.c[k] == b.c[k];
        if (same)
            return a;
    }

    VInstr in;
    in.instr.op = encodeOp(op, width) | extraOp;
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
        r.hasUvScale = outHasUvScale;
        r.uvScale[0] = outUvScale[0];
        r.uvScale[1] = outUvScale[1];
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
    r.hasUvScale = outHasUvScale;
    r.uvScale[0] = outUvScale[0];
    r.uvScale[1] = outUvScale[1];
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

// Texture coordinate sets are primvars: set 0 is "st", as USD names it, set n "st<n>".
Val Compilation::texcoord(int set)
{
    const std::string name = set <= 0 ? "st" : "st" + std::to_string(set);
    Val uv = resize(emit(UCR_OP_PRIMVAR, 4, {constant(4, {0.0f})}, _resources.primvarId(name)), 2);
    uv.hasUvScale = true;
    uv.uvScale[0] = uv.uvScale[1] = 1.0f;
    if (_hasUvShift)
        uv = emit(UCR_OP_ADD, 2, {uv, constant(2, {_uvShift[0], _uvShift[1]})});
    return uv;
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
    {
        r = emit(UCR_OP_POSITION, 3, {}, space);
        if (_hasUvShift)
        {
            if (_uvShift[0] != 0.0f)
                r = emit(UCR_OP_ADD, 3,
                         {r, emit(UCR_OP_MUL, 3, {emit(UCR_OP_TANGENT, 3, {}, space), constant(3, {_uvShift[0]})})});
            if (_uvShift[1] != 0.0f)
                r = emit(UCR_OP_ADD, 3,
                         {r, emit(UCR_OP_MUL, 3, {emit(UCR_OP_BITANGENT, 3, {}, space), constant(3, {_uvShift[1]})})});
        }
    }
    else if (prop == "normal")
        r = emit(UCR_OP_NORMAL, 3, {}, space);
    else if (prop == "tangent")
        r = emit(UCR_OP_TANGENT, 3, {}, space);
    else if (prop == "bitangent")
        r = emit(UCR_OP_BITANGENT, 3, {}, space);
    else if (prop == "viewdirection")
        r = emit(UCR_OP_VIEWDIRECTION, 3, {}, space);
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
    const std::string key = nodeName + "." + output + shiftTag();
    auto memo = _networkMemo.find(key);
    if (memo != _networkMemo.end())
        return memo->second;

    auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end())
        return Val();
    const NetworkNode& node = found->second;
    mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
    if (def && def->getName() == "ND_UsdUVTexture_23" && output == "rgba")
        if (mx::ConstNodeDefPtr v22 = _library->getNodeDef("ND_UsdUVTexture"))
            def = v22;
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
            if (v.isString && v.colorSpace.empty())
                v.colorSpace = input.value.colorSpace;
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
    Val r = nodeOutput(def, outputName, in, "network/" + nodeName + shiftTag());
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
    const std::string key = std::to_string(scope) + "/" + node->getName() + "." + output + shiftTag();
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
    Val r = nodeOutput(def, output, in, std::to_string(scope) + "/" + node->getName() + shiftTag());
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

uint32_t encodeLodBias(const Val& uv)
{
    if (!uv.hasUvScale)
        return 0u;
    const float s = std::max(uv.uvScale[0], uv.uvScale[1]);
    if (!(s > 0.0f) || !std::isfinite(s))
        return 0u;
    const int q = std::clamp(int(std::lround(std::log2(s) * 16.0f)), -128, 127);
    return uint32_t(q & 0xff) << 20;
}

// The columns of a matrix, whether it varies or not.
std::vector<Val> Compilation::columnsOf(const Val& m)
{
    if (m.matrix.empty())
        return m.columns;
    const size_t n = m.matrix.size() == 9 ? 3 : 4;
    std::vector<Val> columns;
    for (size_t c = 0; c < n; ++c)
        columns.push_back(Val::constant(int(n), m.matrix.data() + c * n));
    return columns;
}

// The rows of a matrix's inverse, zeros where it has none; and its determinant. By cross products: those of
// a 4 x 4 matrix as in Lengyel's Foundations of Game Engine Development, 1.7.
Val Compilation::inverse(const std::vector<Val>& m, std::vector<Val>* rows)
{
    const auto cross = [&](const Val& a, const Val& b) { return emit(UCR_OP_CROSS, 3, {a, b}); };
    const auto dot = [&](const Val& a, const Val& b) { return emit(UCR_OP_DOT, 3, {a, b}); };
    const auto minus = [&](const Val& a, const Val& b) { return emit(UCR_OP_SUB, 3, {a, b}); };
    Val determinant;
    std::vector<Val> cofactors;
    if (m.size() == 3)
    {
        cofactors.push_back(cross(m[1], m[2]));
        determinant = dot(m[0], cofactors[0]);
        if (rows)
        {
            cofactors.push_back(cross(m[2], m[0]));
            cofactors.push_back(cross(m[0], m[1]));
        }
    }
    else
    {
        Val top[4], last[4];
        for (size_t c = 0; c < 4; ++c)
        {
            top[c] = resize(m[c], 3);
            last[c] = emit(UCR_OP_EXTRACT, 1, {m[c]}, 3);
        }
        const Val &a = top[0], &b = top[1], &c = top[2], &d = top[3];
        const Val s = cross(a, b), t = cross(c, d);
        const Val u = minus(times(a, last[1]), times(b, last[0])), v = minus(times(c, last[3]), times(d, last[2]));
        determinant = plus(dot(s, v), dot(t, u));
        if (rows)
        {
            const auto row = [&](const Val& xyz, const Val& w) {
                return emit(UCR_OP_COMBINE, 4, {emit(UCR_OP_EXTRACT, 1, {xyz}, 0), emit(UCR_OP_EXTRACT, 1, {xyz}, 1),
                                                emit(UCR_OP_EXTRACT, 1, {xyz}, 2), w});
            };
            const Val less = Val::scalar(-1.0f);
            cofactors = {row(plus(cross(b, v), times(t, last[1])), times(dot(b, t), less)),
                         row(minus(cross(v, a), times(t, last[0])), dot(a, t)),
                         row(plus(cross(d, u), times(s, last[3])), times(dot(d, s), less)),
                         row(minus(cross(u, c), times(s, last[2])), dot(c, s))};
        }
    }
    if (rows)
    {
        const Val none = Val::scalar(0.0f);
        const Val by = emit(UCR_OP_SELECT_EQ, 1, {determinant, none, none,
                                                  emit(UCR_OP_DIV, 1, {Val::scalar(1.0f), determinant})});
        for (const Val& cofactor : cofactors)
            rows->push_back(times(cofactor, by));
    }
    return determinant;
}

// A matrix node with anything at its inputs that varies: false for others, and those without a matrix.
bool Compilation::varyingMatrix(const std::string& cat, int n, const InputFn& in, Val* result)
{
    const auto varies = [](const Val& v) { return !v.columns.empty() || (v.valid && !v.isMatrix() && !v.isConst); };
    const auto made = [&](std::vector<Val> columns) {
        result->valid = true;
        result->isConst = false;
        result->columns = std::move(columns);
        return true;
    };
    const auto turned = [&](const std::vector<Val>& m) {
        std::vector<Val> out;
        for (uint32_t r = 0; r < uint32_t(n); ++r)
        {
            std::vector<Val> row;
            for (const Val& column : m)
                row.push_back(emit(UCR_OP_EXTRACT, 1, {column}, r));
            out.push_back(n == 3 ? emit(UCR_OP_COMBINE, 3, {row[0], row[1], row[2]})
                                 : emit(UCR_OP_COMBINE, 4, {row[0], row[1], row[2], row[3]}));
        }
        return out;
    };
    const auto product = [&](const std::vector<Val>& a, const std::vector<Val>& b) {
        std::vector<Val> out;
        for (const Val& column : b)
        {
            Val sum;
            for (uint32_t k = 0; k < uint32_t(n); ++k)
            {
                const Val term = times(a[k], emit(UCR_OP_EXTRACT, 1, {column}, k));
                sum = k == 0 ? term : plus(sum, term);
            }
            out.push_back(sum);
        }
        return out;
    };
    if (cat == "add" || cat == "subtract" || cat == "multiply" || cat == "divide")
    {
        const Val a = in("in1"), b = in("in2");
        if (!a.isMatrix() || !b.valid || !(varies(a) || varies(b)))
            return false;
        const std::vector<Val> left = columnsOf(a);
        if (b.isMatrix() && cat == "multiply")
            return made(product(columnsOf(b), left));  // as mx_matrix_mul(in2, in1)
        if (b.isMatrix() && cat == "divide")
        {
            std::vector<Val> rows;
            inverse(columnsOf(b), &rows);
            return made(product(turned(rows), left));
        }
        const uint32_t op = cat == "add" ? UCR_OP_ADD : cat == "subtract" ? UCR_OP_SUB : cat == "multiply" ? UCR_OP_MUL : UCR_OP_DIV;
        const std::vector<Val> right = b.isMatrix() ? columnsOf(b) : std::vector<Val>(size_t(n), broadcast(b, n));
        std::vector<Val> columns;
        for (size_t c = 0; c < size_t(n); ++c)
            columns.push_back(emit(op, n, {left[c], right[c]}));
        return made(columns);
    }
    if (cat == "transpose" || cat == "invertmatrix")
    {
        const Val a = in("in");
        if (!varies(a))
            return false;
        if (cat == "transpose")
            return made(turned(a.columns));
        std::vector<Val> rows;
        inverse(a.columns, &rows);
        return made(turned(rows));
    }
    if (cat == "creatematrix")
    {
        std::vector<Val> columns;
        bool some = false;
        for (int c = 0; c < n; ++c)
        {
            const Val column = in("in" + std::to_string(c + 1));
            if (!column.valid || column.width < 3)
                return false;
            some = some || varies(column);
            columns.push_back(column);
            if (n == 4 && column.width == 3)
                columns.back() = emit(UCR_OP_COMBINE, 4, {emit(UCR_OP_EXTRACT, 1, {column}, 0), emit(UCR_OP_EXTRACT, 1, {column}, 1),
                                                          emit(UCR_OP_EXTRACT, 1, {column}, 2), Val::scalar(c == 3 ? 1.0f : 0.0f)});
        }
        return some && made(columns);
    }
    if (cat == "ifgreater" || cat == "ifgreatereq" || cat == "ifequal")
    {
        const Val v1 = in("value1"), v2 = in("value2"), a = in("in1"), b = in("in2");
        if (!a.isMatrix() || !b.isMatrix() || !v1.valid || !v2.valid || !(varies(v1) || varies(v2) || varies(a) || varies(b)))
            return false;
        const uint32_t op = cat == "ifgreater" ? UCR_OP_SELECT_GT : cat == "ifgreatereq" ? UCR_OP_SELECT_GE : UCR_OP_SELECT_EQ;
        const Val take = emit(op, 1, {v1, v2, Val::scalar(1.0f), Val::scalar(0.0f)});
        if (take.isConst)
        {
            *result = take.c[0] != 0.0f ? a : b;
            return true;
        }
        const std::vector<Val> yes = columnsOf(a), no = columnsOf(b);
        std::vector<Val> columns;
        for (size_t c = 0; c < size_t(n); ++c)
            columns.push_back(emit(op, n, {v1, v2, yes[c], no[c]}));
        return made(columns);
    }
    return false;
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

        // Of what varies by the columns; what is constant stays exact to the last digit below.
        Val varying;
        if (varyingMatrix(cat, n, in, &varying))
            return out(varying);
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
        if (!m.isMatrix())
        {
            warn(def->getName() + " has no matrix");
            return out(Val());
        }
        const std::vector<Val> columns = columnsOf(m);
        const int n = int(columns.size());
        if (cat == "determinant")
        {
            if (m.matrix.empty())
                return out(inverse(columns, nullptr));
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
            const Val& c = columns[size_t(j)];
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

    if (isStringType(type) && (cat == "constant" || cat == "dot"))
        return out(in(cat == "constant" ? "value" : "in"));
    if (isStringType(type) && cat == "geompropvalueuniform")
    {
        Val r = in("default");
        ParamValue value;
        if (_resources.primvarString(in("geomprop").str, &value) && value.kind == ParamValue::Kind::String)
            r = Val::string(value.string, value.colorSpace.empty() ? r.colorSpace : value.colorSpace);
        return out(r);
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
        if (v.isMatrix())
        {
            const std::vector<Val> columns = columnsOf(v);
            return out(columns[std::min(size_t(i), columns.size() - 1)]);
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
    if (cat == "position" || cat == "normal" || cat == "tangent" || cat == "bitangent" || cat == "viewdirection")
    {
        const Val space = in("space");
        const uint32_t s = space.str == "object" || space.str == "model" ? UCR_SPACE_OBJECT : UCR_SPACE_WORLD;
        const uint32_t op = cat == "position" ? UCR_OP_POSITION
                            : cat == "normal" ? UCR_OP_NORMAL
                            : cat == "tangent" ? UCR_OP_TANGENT
                            : cat == "bitangent" ? UCR_OP_BITANGENT : UCR_OP_VIEWDIRECTION;
        Val r = emit(op, 3, {}, s);
        if (cat == "position" && _hasUvShift)
        {
            if (_uvShift[0] != 0.0f)
                r = emit(UCR_OP_ADD, 3,
                         {r, emit(UCR_OP_MUL, 3, {emit(UCR_OP_TANGENT, 3, {}, s), constant(3, {_uvShift[0]})})});
            if (_uvShift[1] != 0.0f)
                r = emit(UCR_OP_ADD, 3,
                         {r, emit(UCR_OP_MUL, 3, {emit(UCR_OP_BITANGENT, 3, {}, s), constant(3, {_uvShift[1]})})});
        }
        return out(resize(r, w));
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
        Val r = resize(emit(UCR_OP_PRIMVAR, 4, {fallback}, id), w);
        if (name.str == "st" || name.str == "uv")
        {
            r.hasUvScale = true;
            r.uvScale[0] = r.uvScale[1] = 1.0f;
        }
        // Two floats are texture coordinates, whatever their name: they move with heighttonormal's steps,
        // as those of a texcoord node do.
        if (_hasUvShift && cat == "geompropvalue" && w == 2)
            r = emit(UCR_OP_ADD, 2, {r, constant(2, {_uvShift[0], _uvShift[1]})});
        return out(r);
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
        Val r = emit(UCR_OP_IMAGE, 4, {uv, fallback}, id, modes, encodeLodBias(uv));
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
        Val r = emit(UCR_OP_COMBINE, 2, {nx, ny});
        if (v.hasUvScale)
        {
            r.hasUvScale = true;
            r.uvScale[0] = r.uvScale[1] = std::max(v.uvScale[0], v.uvScale[1]);
        }
        return out(r);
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
    if (cat == "deon_hair_absorption_from_melanin")
    {
        // pbrlib/genglsl/mx_chiang_hair_bsdf.glsl
        Val conc = in("melanin_concentration");
        Val red = in("melanin_redness");
        Val melanin = emit(UCR_OP_SUB, 1,
                           {Val::scalar(0.0f),
                            emit(UCR_OP_LN, 1,
                                 {emit(UCR_OP_MAX, 1,
                                       {emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), conc}), Val::scalar(0.0001f)})})});
        Val eu = emit(UCR_OP_MUL, 1, {melanin, emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), red})});
        Val pheo = emit(UCR_OP_MUL, 1, {melanin, red});
        Val euAbs = emit(UCR_OP_SUB, 3, {constant(3, {0.0f}), emit(UCR_OP_LN, 3, {resize(in("eumelanin_color"), 3)})});
        Val pheoAbs =
            emit(UCR_OP_SUB, 3, {constant(3, {0.0f}), emit(UCR_OP_LN, 3, {resize(in("pheomelanin_color"), 3)})});
        Val sum = emit(UCR_OP_ADD, 3,
                       {emit(UCR_OP_MUL, 3, {broadcast(eu, 3), euAbs}),
                        emit(UCR_OP_MUL, 3, {broadcast(pheo, 3), pheoAbs})});
        return out(emit(UCR_OP_MAX, 3, {sum, constant(3, {0.0f})}));
    }
    if (cat == "chiang_hair_absorption_from_color")
    {
        Val bn = in("azimuthal_roughness");
        Val b2 = emit(UCR_OP_MUL, 1, {bn, bn});
        Val b4 = emit(UCR_OP_MUL, 1, {b2, b2});
        Val b3 = emit(UCR_OP_MUL, 1, {b2, bn});
        Val b5 = emit(UCR_OP_MUL, 1, {b4, bn});
        Val bfac = Val::scalar(5.969f);
        bfac = emit(UCR_OP_ADD, 1, {bfac, emit(UCR_OP_MUL, 1, {Val::scalar(-0.215f), bn})});
        bfac = emit(UCR_OP_ADD, 1, {bfac, emit(UCR_OP_MUL, 1, {Val::scalar(2.532f), b2})});
        bfac = emit(UCR_OP_ADD, 1, {bfac, emit(UCR_OP_MUL, 1, {Val::scalar(-10.73f), b3})});
        bfac = emit(UCR_OP_ADD, 1, {bfac, emit(UCR_OP_MUL, 1, {Val::scalar(5.574f), b4})});
        bfac = emit(UCR_OP_ADD, 1, {bfac, emit(UCR_OP_MUL, 1, {Val::scalar(0.245f), b5})});
        Val c = emit(UCR_OP_CLAMP, 3, {resize(in("color"), 3), constant(3, {0.001f}), constant(3, {1.0f})});
        Val sigma = emit(UCR_OP_DIV, 3, {emit(UCR_OP_LN, 3, {c}), broadcast(bfac, 3)});
        return out(emit(UCR_OP_MUL, 3, {sigma, sigma}));
    }
    if (cat == "chiang_hair_roughness")
    {
        Val lr = emit(UCR_OP_CLAMP, 1, {in("longitudinal"), Val::scalar(0.001f), Val::scalar(1.0f)});
        Val ar = emit(UCR_OP_CLAMP, 1, {in("azimuthal"), Val::scalar(0.001f), Val::scalar(1.0f)});
        Val lr2 = emit(UCR_OP_MUL, 1, {lr, lr});
        Val lr20 = emit(UCR_OP_POW, 1, {lr, Val::scalar(20.0f)});
        Val vRoot = emit(UCR_OP_ADD, 1,
                         {emit(UCR_OP_ADD, 1,
                               {emit(UCR_OP_MUL, 1, {Val::scalar(0.726f), lr}),
                                emit(UCR_OP_MUL, 1, {Val::scalar(0.812f), lr2})}),
                          emit(UCR_OP_MUL, 1, {Val::scalar(3.7f), lr20})});
        Val v = emit(UCR_OP_MUL, 1, {vRoot, vRoot});
        Val ar2 = emit(UCR_OP_MUL, 1, {ar, ar});
        Val ar22 = emit(UCR_OP_POW, 1, {ar, Val::scalar(22.0f)});
        Val s = emit(UCR_OP_ADD, 1,
                     {emit(UCR_OP_ADD, 1,
                           {emit(UCR_OP_MUL, 1, {Val::scalar(0.265f), ar}),
                            emit(UCR_OP_MUL, 1, {Val::scalar(1.194f), ar2})}),
                      emit(UCR_OP_MUL, 1, {Val::scalar(5.372f), ar22})});
        if (output == "roughness_TT")
        {
            Val st = in("scale_TT");
            v = emit(UCR_OP_MUL, 1, {v, emit(UCR_OP_MUL, 1, {st, st})});
        }
        else if (output == "roughness_TRT")
        {
            Val st = in("scale_TRT");
            v = emit(UCR_OP_MUL, 1, {v, emit(UCR_OP_MUL, 1, {st, st})});
        }
        return out(emit(UCR_OP_COMBINE, 2, {v, s}));
    }
    if (cat == "flake2d" || cat == "flake3d")
    {
        Val pos;
        if (cat == "flake2d")
        {
            Val tc = resize(in("texcoord"), 2);
            pos = emit(UCR_OP_COMBINE, 3,
                       {emit(UCR_OP_EXTRACT, 1, {tc}, 0), emit(UCR_OP_EXTRACT, 1, {tc}, 1), Val::scalar(0.0f)});
        }
        else
            pos = resize(in("position"), 3);
        Val params = emit(UCR_OP_COMBINE, 3, {in("size"), in("roughness"), in("coverage")});
        if (output == "flakenormal")
        {
            Val ln = emit(UCR_OP_FLAKE, 4, {pos, params}, 1u);
            Val lx = emit(UCR_OP_EXTRACT, 1, {ln}, 0);
            Val ly = emit(UCR_OP_EXTRACT, 1, {ln}, 1);
            Val lz = emit(UCR_OP_EXTRACT, 1, {ln}, 2);
            Val pres = emit(UCR_OP_EXTRACT, 1, {ln}, 3);
            Val T = resize(in("tangent"), 3);
            Val B = resize(in("bitangent"), 3);
            Val N = resize(in("normal"), 3);
            Val fn = emit(UCR_OP_NORMALIZE, 3,
                          {emit(UCR_OP_ADD, 3,
                                {emit(UCR_OP_ADD, 3,
                                      {emit(UCR_OP_MUL, 3, {T, broadcast(lx, 3)}),
                                       emit(UCR_OP_MUL, 3, {B, broadcast(ly, 3)})}),
                                 emit(UCR_OP_MUL, 3, {N, broadcast(lz, 3)})})});
            return out(emit(UCR_OP_SELECT_GT, 3, {pres, Val::scalar(0.0f), fn, N}));
        }
        Val res = emit(UCR_OP_FLAKE, 4, {pos, params}, 0u);
        const uint32_t idx = output == "rand" ? 1u : (output == "presence" ? 2u : 0u);
        return out(emit(UCR_OP_EXTRACT, 1, {res}, idx));
    }
    if (cat == "hextiledimage")
    {
        const Val file = in("file");
        Val fallback = resize(in("default"), 4);
        if (!file.valid || file.str.empty())
            return out(resize(fallback, w));
        Val coord = emit(UCR_OP_MUL, 2, {resize(in("texcoord"), 2), resize(in("tiling"), 2)});
        HextileCoords hc = hextileCoord(coord, in("rotation"), resize(in("rotationrange"), 2),
                                        in("scale"), resize(in("scalerange"), 2),
                                        in("offset"), resize(in("offsetrange"), 2));
        const uint32_t id = _resources.textureId(file.str, file.colorSpace);
        const uint32_t modes = (UCR_ADDRESS_PERIODIC << 16) | (UCR_ADDRESS_PERIODIC << 24);
        const uint32_t lodBias = encodeLodBias(coord);
        Val c[3];
        for (int i = 0; i < 3; ++i)
            c[i] = emit(UCR_OP_IMAGE, 4, {hc.coords[i], fallback}, id, modes, lodBias);
        Val luma = resize(in("lumacoeffs"), 3);
        Val cw = emit(UCR_OP_COMBINE, 3,
                      {emit(UCR_OP_DOT, 3, {resize(c[0], 3), luma}),
                       emit(UCR_OP_DOT, 3, {resize(c[1], 3), luma}),
                       emit(UCR_OP_DOT, 3, {resize(c[2], 3), luma})});
        cw = emit(UCR_OP_MIX, 3, {constant(3, {1.0f}), cw, broadcast(in("falloffcontrast"), 3)});
        Val falloff = in("falloff");
        Val bw = hextileBlendWeights(cw, hc.weights, falloff);
        Val rgb = emit(UCR_OP_ADD, 3,
                       {emit(UCR_OP_ADD, 3,
                             {emit(UCR_OP_MUL, 3, {resize(c[0], 3), broadcast(emit(UCR_OP_EXTRACT, 1, {bw}, 0), 3)}),
                              emit(UCR_OP_MUL, 3, {resize(c[1], 3), broadcast(emit(UCR_OP_EXTRACT, 1, {bw}, 1), 3)})}),
                        emit(UCR_OP_MUL, 3, {resize(c[2], 3), broadcast(emit(UCR_OP_EXTRACT, 1, {bw}, 2), 3)})});
        if (w == 3)
            return out(rgb);
        Val aw = hextileBlendWeights(constant(3, {1.0f}), hc.weights, falloff);
        Val a = emit(UCR_OP_ADD, 1,
                     {emit(UCR_OP_ADD, 1,
                           {emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {c[0]}, 3), emit(UCR_OP_EXTRACT, 1, {aw}, 0)}),
                            emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {c[1]}, 3), emit(UCR_OP_EXTRACT, 1, {aw}, 1)})}),
                      emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {c[2]}, 3), emit(UCR_OP_EXTRACT, 1, {aw}, 2)})});
        return out(emit(UCR_OP_COMBINE, 4,
                        {emit(UCR_OP_EXTRACT, 1, {rgb}, 0), emit(UCR_OP_EXTRACT, 1, {rgb}, 1),
                         emit(UCR_OP_EXTRACT, 1, {rgb}, 2), a}));
    }
    if (cat == "hextilednormalmap")
    {
        const Val file = in("file");
        Val fallback = resize(in("default"), 4);
        Val N = resize(in("normal"), 3);
        Val T = resize(in("tangent"), 3);
        Val B = resize(in("bitangent"), 3);
        if (!file.valid || file.str.empty())
            return out(emit(UCR_OP_NORMALIZE, 3, {N}));
        Val coord = emit(UCR_OP_MUL, 2, {resize(in("texcoord"), 2), resize(in("tiling"), 2)});
        HextileCoords hc = hextileCoord(coord, in("rotation"), resize(in("rotationrange"), 2),
                                        in("scale"), resize(in("scalerange"), 2),
                                        in("offset"), resize(in("offsetrange"), 2));
        Val bw = hextileBlendWeights(constant(3, {1.0f}), hc.weights, in("falloff"));
        Val strength = in("strength");
        Val flipG = in("flip_g");
        const uint32_t id = _resources.textureId(file.str, file.colorSpace);
        const uint32_t modes = (UCR_ADDRESS_PERIODIC << 16) | (UCR_ADDRESS_PERIODIC << 24);
        const uint32_t lodBias = encodeLodBias(coord);
        Val gg = constant(3, {0.0f});
        for (int i = 0; i < 3; ++i)
        {
            Val nm = resize(emit(UCR_OP_IMAGE, 4, {hc.coords[i], fallback}, id, modes, lodBias), 3);
            Val ny = emit(UCR_OP_EXTRACT, 1, {nm}, 1);
            Val nyFlipped = emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), ny});
            ny = emit(UCR_OP_SELECT_GT, 1, {flipG, Val::scalar(0.5f), nyFlipped, ny});
            nm = emit(UCR_OP_COMBINE, 3, {emit(UCR_OP_EXTRACT, 1, {nm}, 0), ny, emit(UCR_OP_EXTRACT, 1, {nm}, 2)});
            nm = emit(UCR_OP_SUB, 3, {emit(UCR_OP_MUL, 3, {nm, constant(3, {2.0f})}), constant(3, {1.0f})});
            Val rot = emit(UCR_OP_EXTRACT, 1, {hc.rotations}, uint32_t(i));
            Val Ti = emit(UCR_OP_MUL, 3, {rotateAroundAxis(T, N, rot), broadcast(strength, 3)});
            Val Bi = emit(UCR_OP_MUL, 3, {rotateAroundAxis(B, N, rot), broadcast(strength, 3)});
            Val Ni = emit(UCR_OP_NORMALIZE, 3,
                          {emit(UCR_OP_ADD, 3,
                                {emit(UCR_OP_ADD, 3,
                                      {emit(UCR_OP_MUL, 3, {Ti, broadcast(emit(UCR_OP_EXTRACT, 1, {nm}, 0), 3)}),
                                       emit(UCR_OP_MUL, 3, {Bi, broadcast(emit(UCR_OP_EXTRACT, 1, {nm}, 1), 3)})}),
                                 emit(UCR_OP_MUL, 3, {N, broadcast(emit(UCR_OP_EXTRACT, 1, {nm}, 2), 3)})})});
            Val d = emit(UCR_OP_DOT, 3, {N, Ni});
            Val denom = emit(UCR_OP_MAX, 1, {emit(UCR_OP_ABS, 1, {d}), Val::scalar(1.1920929e-7f)});
            Val gi = emit(UCR_OP_DIV, 3,
                          {emit(UCR_OP_SUB, 3, {emit(UCR_OP_MUL, 3, {N, broadcast(d, 3)}), Ni}),
                           broadcast(denom, 3)});
            Val wi = emit(UCR_OP_CLAMP, 1, {emit(UCR_OP_EXTRACT, 1, {bw}, uint32_t(i)), Val::scalar(0.0f), Val::scalar(1.0f)});
            gg = emit(UCR_OP_ADD, 3, {gg, emit(UCR_OP_MUL, 3, {gi, broadcast(wi, 3)})});
        }
        return out(emit(UCR_OP_NORMALIZE, 3, {emit(UCR_OP_SUB, 3, {N, gg})}));
    }
    if (cat == "heighttonormal")
    {
        // Guard against nested finite-difference evaluation.
        if (_hasUvShift)
            return out(constant(3, {0.5f, 0.5f, 1.0f}));
        Val h0 = in("in");
        if (h0.isConst)
            return out(constant(3, {0.5f, 0.5f, 1.0f}));
        Val scale = in("scale");
        Val tc0 = resize(in("texcoord"), 2);
        const float eps = 1e-3f;
        const float invEps = 1.0f / eps;
        _hasUvShift = true;
        _uvShift[0] = eps;
        _uvShift[1] = 0.0f;
        Val hx = in("in");
        Val tcx = resize(in("texcoord"), 2);
        _uvShift[0] = 0.0f;
        _uvShift[1] = eps;
        Val hy = in("in");
        Val tcy = resize(in("texcoord"), 2);
        _hasUvShift = false;
        _uvShift[0] = 0.0f;
        _uvShift[1] = 0.0f;

        // MaterialX mx_heighttonormal_vector3: Sobel parity scale 1/16.
        Val k = emit(UCR_OP_MUL, 1, {scale, Val::scalar(invEps / 16.0f)});
        Val dhx = emit(UCR_OP_MUL, 1, {emit(UCR_OP_SUB, 1, {hx, h0}), k});
        Val dhy = emit(UCR_OP_MUL, 1, {emit(UCR_OP_SUB, 1, {hy, h0}), k});
        Val dtx = emit(UCR_OP_MUL, 2, {emit(UCR_OP_SUB, 2, {tcx, tc0}), constant(2, {invEps})});
        Val dty = emit(UCR_OP_MUL, 2, {emit(UCR_OP_SUB, 2, {tcy, tc0}), constant(2, {invEps})});
        Val tangent = emit(UCR_OP_COMBINE, 3,
                           {emit(UCR_OP_EXTRACT, 1, {dtx}, 0), emit(UCR_OP_EXTRACT, 1, {dtx}, 1), dhx});
        Val bitangent = emit(UCR_OP_COMBINE, 3,
                             {emit(UCR_OP_EXTRACT, 1, {dty}, 0), emit(UCR_OP_EXTRACT, 1, {dty}, 1), dhy});
        Val n = emit(UCR_OP_CROSS, 3, {tangent, bitangent});
        Val len2 = emit(UCR_OP_DOT, 3, {n, n});
        Val nz = emit(UCR_OP_EXTRACT, 1, {n}, 2);
        Val negN = emit(UCR_OP_SUB, 3, {constant(3, {0.0f}), n});
        n = emit(UCR_OP_SELECT_GT, 3, {Val::scalar(0.0f), nz, negN, n});
        n = emit(UCR_OP_SELECT_GT, 3, {len2, Val::scalar(1e-12f), emit(UCR_OP_NORMALIZE, 3, {n}),
                                       constant(3, {0.0f, 0.0f, 1.0f})});
        return out(emit(UCR_OP_ADD, 3, {emit(UCR_OP_MUL, 3, {n, constant(3, {0.5f})}), constant(3, {0.5f})}));
    }
    return false;
}

Val Compilation::rotateAroundAxis(const Val& v, const Val& axis, const Val& angleRad)
{
    Val a = emit(UCR_OP_NORMALIZE, 3, {axis});
    Val cs = emit(UCR_OP_COS, 1, {angleRad});
    Val sn = emit(UCR_OP_SIN, 1, {angleRad});
    Val oc = emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), cs});
    Val d = emit(UCR_OP_MUL, 1, {emit(UCR_OP_DOT, 3, {a, v}), oc});
    Val r = emit(UCR_OP_ADD, 3,
                 {emit(UCR_OP_MUL, 3, {v, broadcast(cs, 3)}),
                  emit(UCR_OP_MUL, 3, {emit(UCR_OP_CROSS, 3, {a, v}), broadcast(sn, 3)})});
    return emit(UCR_OP_ADD, 3, {r, emit(UCR_OP_MUL, 3, {a, broadcast(d, 3)})});
}

Compilation::HextileCoords Compilation::hextileCoord(const Val& coord, const Val& rotation,
                                                     const Val& rotationRange, const Val& scale,
                                                     const Val& scaleRange, const Val& offset,
                                                     const Val& offsetRange)
{
    const float sqrt3_2 = 3.4641016151377544f;
    Val st = emit(UCR_OP_MUL, 2, {coord, constant(2, {sqrt3_2})});
    Val stX = emit(UCR_OP_EXTRACT, 1, {st}, 0);
    Val stY = emit(UCR_OP_EXTRACT, 1, {st}, 1);
    // to_skewed = mat2(1.0, 0.0, -0.57735027, 1.15470054) (column-major)
    Val skX = emit(UCR_OP_ADD, 1, {stX, emit(UCR_OP_MUL, 1, {Val::scalar(-0.57735027f), stY})});
    Val skY = emit(UCR_OP_MUL, 1, {Val::scalar(1.15470054f), stY});
    Val stSkewed = emit(UCR_OP_COMBINE, 2, {skX, skY});

    Val stFrac = emit(UCR_OP_FRACT, 2, {stSkewed});
    Val fx = emit(UCR_OP_EXTRACT, 1, {stFrac}, 0);
    Val fy = emit(UCR_OP_EXTRACT, 1, {stFrac}, 1);
    Val fz = emit(UCR_OP_SUB, 1, {emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), fx}), fy});
    Val negFz = emit(UCR_OP_SUB, 1, {Val::scalar(0.0f), fz});
    Val s = emit(UCR_OP_SELECT_GE, 1, {negFz, Val::scalar(0.0f), Val::scalar(1.0f), Val::scalar(0.0f)});
    Val s2 = emit(UCR_OP_SUB, 1, {emit(UCR_OP_MUL, 1, {Val::scalar(2.0f), s}), Val::scalar(1.0f)});
    Val w1 = emit(UCR_OP_MUL, 1, {negFz, s2});
    Val w2 = emit(UCR_OP_SUB, 1, {s, emit(UCR_OP_MUL, 1, {fy, s2})});
    Val w3 = emit(UCR_OP_SUB, 1, {s, emit(UCR_OP_MUL, 1, {fx, s2})});

    Val baseId = emit(UCR_OP_FLOOR, 2, {stSkewed});
    Val bx = emit(UCR_OP_EXTRACT, 1, {baseId}, 0);
    Val by = emit(UCR_OP_EXTRACT, 1, {baseId}, 1);
    Val oneMinusS = emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), s});
    Val ids[3] = {
        emit(UCR_OP_COMBINE, 2, {emit(UCR_OP_ADD, 1, {bx, s}), emit(UCR_OP_ADD, 1, {by, s})}),
        emit(UCR_OP_COMBINE, 2, {emit(UCR_OP_ADD, 1, {bx, s}), emit(UCR_OP_ADD, 1, {by, oneMinusS})}),
        emit(UCR_OP_COMBINE, 2, {emit(UCR_OP_ADD, 1, {bx, oneMinusS}), emit(UCR_OP_ADD, 1, {by, s})}),
    };

    auto hash2 = [&](const Val& p) {
        Val px = emit(UCR_OP_EXTRACT, 1, {p}, 0);
        Val py = emit(UCR_OP_EXTRACT, 1, {p}, 1);
        Val p3 = emit(UCR_OP_FRACT, 3,
                      {emit(UCR_OP_MUL, 3,
                            {emit(UCR_OP_COMBINE, 3, {px, py, px}),
                             constant(3, {0.1031f, 0.1030f, 0.0973f})})});
        Val a = emit(UCR_OP_EXTRACT, 1, {p3}, 0);
        Val b = emit(UCR_OP_EXTRACT, 1, {p3}, 1);
        Val c = emit(UCR_OP_EXTRACT, 1, {p3}, 2);
        Val yzx = emit(UCR_OP_ADD, 3, {emit(UCR_OP_COMBINE, 3, {b, c, a}), constant(3, {33.33f})});
        Val d = emit(UCR_OP_DOT, 3, {p3, yzx});
        p3 = emit(UCR_OP_ADD, 3, {p3, broadcast(d, 3)});
        Val q0 = emit(UCR_OP_EXTRACT, 1, {p3}, 0);
        Val q1 = emit(UCR_OP_EXTRACT, 1, {p3}, 1);
        Val q2 = emit(UCR_OP_EXTRACT, 1, {p3}, 2);
        return emit(UCR_OP_FRACT, 2,
                    {emit(UCR_OP_COMBINE, 2,
                          {emit(UCR_OP_MUL, 1, {emit(UCR_OP_ADD, 1, {q0, q1}), q2}),
                           emit(UCR_OP_MUL, 1, {emit(UCR_OP_ADD, 1, {q0, q2}), q1})})});
    };

    Val rrx = emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {rotationRange}, 0), Val::scalar(UCR_MAT_PI / 180.0f)});
    Val rry = emit(UCR_OP_MUL, 1, {emit(UCR_OP_EXTRACT, 1, {rotationRange}, 1), Val::scalar(UCR_MAT_PI / 180.0f)});
    Val srx = emit(UCR_OP_EXTRACT, 1, {scaleRange}, 0);
    Val sry = emit(UCR_OP_EXTRACT, 1, {scaleRange}, 1);
    Val orx = emit(UCR_OP_EXTRACT, 1, {offsetRange}, 0);
    Val ory = emit(UCR_OP_EXTRACT, 1, {offsetRange}, 1);

    HextileCoords out;
    out.weights = emit(UCR_OP_COMBINE, 3, {w1, w2, w3});
    Val rotList[3];
    for (int i = 0; i < 3; ++i)
    {
        Val ix = emit(UCR_OP_DIV, 1, {emit(UCR_OP_EXTRACT, 1, {ids[i]}, 0), Val::scalar(sqrt3_2)});
        Val iy = emit(UCR_OP_DIV, 1, {emit(UCR_OP_EXTRACT, 1, {ids[i]}, 1), Val::scalar(sqrt3_2)});
        // inv_skewed = mat2(1.0, 0.0, 0.5, 1.0 / 1.15470054)
        Val ctr = emit(UCR_OP_COMBINE, 2,
                       {emit(UCR_OP_ADD, 1, {ix, emit(UCR_OP_MUL, 1, {Val::scalar(0.5f), iy})}),
                        emit(UCR_OP_MUL, 1, {Val::scalar(1.0f / 1.15470054f), iy})});
        Val rand = hash2(emit(UCR_OP_ADD, 2, {ids[i], constant(2, {0.12345f})}));
        Val rx = emit(UCR_OP_EXTRACT, 1, {rand}, 0);
        Val ry = emit(UCR_OP_EXTRACT, 1, {rand}, 1);
        Val rot = emit(UCR_OP_MIX, 1, {rrx, rry, emit(UCR_OP_MUL, 1, {rx, rotation})});
        rotList[i] = rot;
        Val sn = emit(UCR_OP_SIN, 1, {rot});
        Val cs = emit(UCR_OP_COS, 1, {rot});
        Val sc = emit(UCR_OP_MIX, 1, {Val::scalar(1.0f), emit(UCR_OP_MIX, 1, {srx, sry, ry}), scale});
        Val off = emit(UCR_OP_MIX, 2,
                       {broadcast(orx, 2), broadcast(ory, 2), emit(UCR_OP_MUL, 2, {rand, broadcast(offset, 2)})});
        Val d = emit(UCR_OP_SUB, 2, {coord, ctr});
        Val dx = emit(UCR_OP_EXTRACT, 1, {d}, 0);
        Val dy = emit(UCR_OP_EXTRACT, 1, {d}, 1);
        // mx_matrix_mul(d, mat2(cs, -sn, sn, cs))
        Val rotated = emit(UCR_OP_COMBINE, 2,
                           {emit(UCR_OP_SUB, 1, {emit(UCR_OP_MUL, 1, {dx, cs}), emit(UCR_OP_MUL, 1, {dy, sn})}),
                            emit(UCR_OP_ADD, 1, {emit(UCR_OP_MUL, 1, {dx, sn}), emit(UCR_OP_MUL, 1, {dy, cs})})});
        out.coords[i] = emit(UCR_OP_ADD, 2,
                             {emit(UCR_OP_ADD, 2, {emit(UCR_OP_DIV, 2, {rotated, broadcast(sc, 2)}), ctr}), off});
    }
    out.rotations = emit(UCR_OP_COMBINE, 3, {rotList[0], rotList[1], rotList[2]});
    return out;
}

Val Compilation::hextileBlendWeights(const Val& lumaWeights, const Val& tileWeights, const Val& falloff)
{
    Val twPow = emit(UCR_OP_POW, 3, {tileWeights, constant(3, {7.0f})});
    Val w = emit(UCR_OP_MUL, 3, {lumaWeights, twPow});
    Val sum = emit(UCR_OP_DOT, 3, {w, constant(3, {1.0f})});
    Val safeSum = emit(UCR_OP_MAX, 1, {sum, Val::scalar(1e-6f)});
    Val twSum = emit(UCR_OP_MAX, 1, {emit(UCR_OP_DOT, 3, {twPow, constant(3, {1.0f})}), Val::scalar(1e-6f)});
    Val fallbackW = emit(UCR_OP_DIV, 3, {twPow, broadcast(twSum, 3)});
    w = emit(UCR_OP_SELECT_GT, 3, {sum, Val::scalar(1e-6f), emit(UCR_OP_DIV, 3, {w, broadcast(safeSum, 3)}), fallbackW});
    if (falloff.isConst && falloff.c[0] == 0.5f)
        return w;
    Val rr = emit(UCR_OP_CLAMP, 1, {falloff, Val::scalar(0.001f), Val::scalar(0.999f)});
    Val k = emit(UCR_OP_SUB, 1, {emit(UCR_OP_DIV, 1, {Val::scalar(1.0f), rr}), Val::scalar(2.0f)});
    Val gain[3];
    for (int i = 0; i < 3; ++i)
    {
        Val x = emit(UCR_OP_EXTRACT, 1, {w}, uint32_t(i));
        Val a = emit(UCR_OP_MUL, 1, {k, emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), emit(UCR_OP_MUL, 1, {Val::scalar(2.0f), x})})});
        Val lo = emit(UCR_OP_DIV, 1, {x, emit(UCR_OP_ADD, 1, {a, Val::scalar(1.0f)})});
        Val hi = emit(UCR_OP_DIV, 1, {emit(UCR_OP_SUB, 1, {a, x}), emit(UCR_OP_SUB, 1, {a, Val::scalar(1.0f)})});
        gain[i] = emit(UCR_OP_SELECT_GT, 1, {Val::scalar(0.5f), x, lo, hi});
    }
    Val gw = emit(UCR_OP_COMBINE, 3, {gain[0], gain[1], gain[2]});
    Val gsum = emit(UCR_OP_MAX, 1, {emit(UCR_OP_DOT, 3, {gw, constant(3, {1.0f})}), Val::scalar(1e-6f)});
    gw = emit(UCR_OP_DIV, 3, {gw, broadcast(gsum, 3)});
    return emit(UCR_OP_SELECT_EQ, 3, {falloff, Val::scalar(0.5f), w, gw});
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
void Compilation::surfaceUsdPreview(const NetworkNode& surface, const InputFn& in,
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

    // opacityThreshold > 0 makes opacity a cut-out mask. Explicit opacityMode == "transparent"
    // (0) with threshold <= 0 uses thin-walled transmission so specular highlights remain intact;
    // unauthored opacityMode or "presence" (1) uses stochastic cut-out geometry_opacity.
    const Val opacity = in("opacity");
    const Val threshold = in("opacityThreshold");
    bool explicitTransparent = false;
    if (auto it = surface.inputs.find("opacityMode"); it != surface.inputs.end())
    {
        const Val mode = in("opacityMode");
        if (mode.isString)
            explicitTransparent = (mode.str == "transparent");
        else if (mode.isConst)
            explicitTransparent = (int(std::lround(mode.c[0])) == 0);
    }
    if (explicitTransparent && threshold.isConst && threshold.c[0] <= 0.0f)
    {
        Val clamped = emit(UCR_OP_CLAMP, 1, {opacity, Val::scalar(0.0f), Val::scalar(1.0f)});
        Val trans = emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), clamped});
        store(UCR_SLOT_GEOMETRY_THIN_WALLED, Val::scalar(1.0f), 1);
        store(UCR_SLOT_TRANSMISSION_WEIGHT, trans, 1);
        store(UCR_SLOT_TRANSMISSION_COLOR, constant(3, {1.0f}), 3);
        store(UCR_SLOT_GEOMETRY_OPACITY, Val::scalar(1.0f), 1);
    }
    else if (threshold.isConst && threshold.c[0] <= 0.0f)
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
        // Conty and Kulla's, with the square of glTF's roughness, as in the graph of MaterialX's libraries.
        Val roughness = times(in("sheen_roughness"), in("sheen_roughness"));
        const Val weight = times(unit(sheenMax), charlieToFuzz(&roughness));
        store(UCR_SLOT_FUZZ_WEIGHT, weight, 1);
        store(UCR_SLOT_FUZZ_COLOR, emit(UCR_OP_DIV, 3, {sheen, broadcast(denom, 3)}), 3);
        store(UCR_SLOT_FUZZ_ROUGHNESS, roughness, 1);
        store(UCR_SLOT_BASE_COLOR, underFuzz(baseColor, weight, roughness), 3);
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

    const Val anisoRot = in("anisotropy_rotation");
    if (!anisoRot.isConst || anisoRot.c[0] != 0.0f)
    {
        Val N = connected("normal") ? resize(in("normal"), 3) : geomProp("Nworld", 3);
        Val T = connected("tangent") ? resize(in("tangent"), 3) : geomProp("Tworld", 3);
        store(UCR_SLOT_GEOMETRY_TANGENT, emit(UCR_OP_NORMALIZE, 3, {rotateAroundAxis(T, N, anisoRot)}), 3);
        geometryDirections(in, connected, "normal", nullptr, "clearcoat_normal");
    }
    else
    {
        geometryDirections(in, connected, "normal", "tangent", "clearcoat_normal");
    }
}

// Disney Principled BSDF (ND_disney_principled) onto OpenPBR 1.1.
void Compilation::surfaceDisneyPrincipled(const InputFn& in)
{
    const Val baseColor = resize(in("baseColor"), 3);
    const Val roughness = in("roughness");
    store(UCR_SLOT_BASE_WEIGHT, Val::scalar(1.0f), 1);
    store(UCR_SLOT_BASE_COLOR, baseColor, 3);
    store(UCR_SLOT_BASE_DIFFUSE_ROUGHNESS, roughness, 1);
    store(UCR_SLOT_BASE_METALNESS, in("metallic"), 1);

    // Dielectric F0 = 0.08 * specular (at default ior 1.5, OpenPBR F0 = 0.04 * specular_weight).
    store(UCR_SLOT_SPECULAR_WEIGHT, emit(UCR_OP_MAX, 1, {emit(UCR_OP_MUL, 1, {in("specular"), Val::scalar(2.0f)}), Val::scalar(0.0f)}), 1);
    store(UCR_SLOT_SPECULAR_COLOR,
          emit(UCR_OP_MIX, 3, {constant(3, {1.0f}), baseColor, broadcast(in("specularTint"), 3)}), 3);
    store(UCR_SLOT_SPECULAR_ROUGHNESS, roughness, 1);
    store(UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY, in("anisotropic"), 1);
    store(UCR_SLOT_SPECULAR_IOR, in("ior"), 1);

    // Subsurface.
    store(UCR_SLOT_SUBSURFACE_WEIGHT, in("subsurface"), 1);
    store(UCR_SLOT_SUBSURFACE_COLOR, baseColor, 3);
    store(UCR_SLOT_SUBSURFACE_RADIUS, Val::scalar(1.0f), 1);
    store(UCR_SLOT_SUBSURFACE_RADIUS_SCALE, resize(in("subsurfaceDistance"), 3), 3);

    // Sheen -> fuzz.
    store(UCR_SLOT_FUZZ_WEIGHT, in("sheen"), 1);
    store(UCR_SLOT_FUZZ_COLOR,
          emit(UCR_OP_MIX, 3, {constant(3, {1.0f}), baseColor, broadcast(in("sheenTint"), 3)}), 3);
    store(UCR_SLOT_FUZZ_ROUGHNESS, Val::scalar(0.5f), 1);

    // Clearcoat (clearcoatGloss = 1 -> smooth, 0 -> rough).
    store(UCR_SLOT_COAT_WEIGHT, in("clearcoat"), 1);
    store(UCR_SLOT_COAT_ROUGHNESS,
          emit(UCR_OP_CLAMP, 1, {emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), in("clearcoatGloss")}),
                                 Val::scalar(0.0f), Val::scalar(1.0f)}),
          1);
    store(UCR_SLOT_COAT_IOR, Val::scalar(1.5f), 1);
    store(UCR_SLOT_COAT_DARKENING, Val::scalar(0.0f), 1);

    // Specular transmission.
    store(UCR_SLOT_TRANSMISSION_WEIGHT, in("specTrans"), 1);
    store(UCR_SLOT_TRANSMISSION_COLOR, baseColor, 3);
}

// The node an input is connected to, or nothing.
std::string upstream(const NetworkNode& node, const char* input)
{
    const auto found = node.inputs.find(input);
    return found == node.inputs.end() ? std::string() : found->second.upstreamNode;
}

// ---------------------------------------------------------------------------------------------------
// Closures as sums (docs/MATERIALX_COVERAGE_PLAN.md §2.2). MaterialX's add, mix and multiply scale and add
// what BSDFs reflect, and layer is its top plus what the top lets through of its base. So a tree of them
// is a sum of stacks of lobes with weights. Each stack becomes the inputs of one OpenPBR surface or hair,
// stacks OpenPBR can mix itself are merged, and what is then more than one is a composite.

// A weight: a constant times amounts of mixes, or what those leave (1 - amount). Kept as factors so that
// m and 1 - m are known to add up to one.
struct Compilation::Weight
{
    float constant = 1.0f;
    std::vector<std::pair<int, bool>> factors;  // index into _amounts, and whether it is what is left

    bool one() const { return factors.empty() && constant == 1.0f; }
    bool operator==(const Weight& w) const { return constant == w.constant && factors == w.factors; }
};

struct Compilation::Lobe
{
    enum class Kind
    {
        Diffuse,
        Subsurface,
        Translucent,   // diffuse transmission
        Dielectric,    // reflection that lets the rest through
        Transmission,  // refraction, with the reflection of `reflected`
        Metal,
        Sheen,
        ThinFilm,
        Hair,
    };
    Kind kind = Kind::Diffuse;
    Val weight = Val::scalar(1.0f);
    Val color = Val::constant(3, {1.0f, 1.0f, 1.0f});
    Val edge = Val::constant(3, {1.0f, 1.0f, 1.0f});       // Metal: specular_color
    Val reflected = Val::constant(3, {0.0f, 0.0f, 0.0f});  // Transmission: the tint of its reflection
    Val roughness = Val::scalar(0.0f), anisotropy = Val::scalar(0.0f), ior = Val::scalar(1.5f);
    Val radius = Val::constant(3, {1.0f, 0.5f, 0.25f}), scatterAnisotropy = Val::scalar(0.0f);
    // The medium behind a Transmission: none where the depth is 0.
    Val depth = Val::scalar(0.0f), scatter = Val::constant(3, {0.0f, 0.0f, 0.0f});
    Val filmThickness = Val::scalar(0.0f), filmIor = Val::scalar(1.5f);  // in micrometres
    Val normal, tangent;  // not valid: the surface's own
    bool passes = false;  // Metal: a Schlick curve, which MaterialX lets a base show through
    // Metal that passes light: its reflection at a grazing angle and how steeply it gets there, for the base.
    Val grazing = Val::constant(3, {1.0f, 1.0f, 1.0f}), exponent = Val::scalar(5.0f);
    bool retro = false;  // reflects back to where light comes from
    std::array<Val, 9> hair;  // by kHairSlots

    // Lets nothing through to what is below, whatever its weight.
    bool opaque() const
    {
        return kind != Kind::Dielectric && kind != Kind::Sheen && kind != Kind::ThinFilm &&
               !(kind == Kind::Metal && passes);
    }
};

// A stack of lobes from the top down, with its weight. An empty stack lets everything through.
struct Compilation::Term
{
    Weight weight;
    std::vector<Lobe> stack;
    bool opaque = false;
};

// The inputs of one OpenPBR surface or hair, by slot: the value and its width.
struct Compilation::Surface
{
    enum class Base
    {
        Defaults,  // open_pbr_surface's, where nothing is set
        Nothing,   // zeros: hair, and programs that are not of surfaces
    };
    Base base = Base::Defaults;
    bool hair = false;
    bool retro = false;    // seen from the mirrored direction (UCR_MATERIAL_RETROREFLECTIVE)
    bool stacked = false;  // of BSDFs in layers (place), each with an index of refraction against air
    std::map<int, std::pair<Val, int>> slots;

    void set(int slot, const Val& v, int width)
    {
        if (v.valid && !v.isString)
            slots[slot] = {v, width};
    }
};

struct Compilation::Part
{
    Weight weight;
    Surface surface;  // but for its opacity
    Val opacity = Val::scalar(1.0f);
};

// A surface shader: its parts, and how much of what is behind it they cover, as opacities with weights.
struct Compilation::Mix
{
    std::vector<Part> parts;
    std::vector<std::pair<Weight, Val>> cover;
};

namespace {

// (6 / 7)^5: how far Schlick's curve has gone from the reflection at 0 degrees to white at 82.
constexpr float kRise = 0.462664f;

const std::array<std::pair<int, int>, 9> kHairSlots = {{{UCR_HAIR_SLOT_TINT_R, 3},
                                                        {UCR_HAIR_SLOT_TINT_TT, 3},
                                                        {UCR_HAIR_SLOT_TINT_TRT, 3},
                                                        {UCR_HAIR_SLOT_IOR, 1},
                                                        {UCR_HAIR_SLOT_ROUGHNESS_R, 2},
                                                        {UCR_HAIR_SLOT_ROUGHNESS_TT, 2},
                                                        {UCR_HAIR_SLOT_ROUGHNESS_TRT, 2},
                                                        {UCR_HAIR_SLOT_CUTICLE_ANGLE, 1},
                                                        {UCR_HAIR_SLOT_ABSORPTION, 3}}};

// Whether two values are the same everywhere.
bool same(const Val& a, const Val& b)
{
    if (a.valid != b.valid || a.isConst != b.isConst)
        return false;
    if (!a.valid)
        return true;
    if (!a.isConst)
        return a.vreg == b.vreg;
    for (int k = 0; k < std::max(a.width, b.width); ++k)
        if (a.c[a.width == 1 ? 0 : k] != b.c[b.width == 1 ? 0 : k])
            return false;
    return true;
}

bool isAll(const Val& v, float x)
{
    return allEqual(v, std::max(v.width, 1), x);
}

}  // namespace

Val Compilation::times(const Val& a, const Val& b)
{
    const int width = std::max(a.width, b.width);
    return emit(UCR_OP_MUL, width, {broadcast(a, width), broadcast(b, width)});
}

Val Compilation::plus(const Val& a, const Val& b)
{
    const int width = std::max(a.width, b.width);
    return emit(UCR_OP_ADD, width, {broadcast(a, width), broadcast(b, width)});
}

Val Compilation::over(const Val& a, const Val& b)
{
    if (isAll(b, 1.0f) || isAll(a, 0.0f))
        return a;
    const int width = std::max(a.width, b.width);
    return emit(UCR_OP_DIV, width,
                {broadcast(a, width), broadcast(emit(UCR_OP_MAX, 1, {b, Val::scalar(1e-6f)}), width)});
}

Val Compilation::rest(const Val& a)
{
    return emit(UCR_OP_SUB, a.width, {constant(a.width, {1.0f}), a});
}

Val Compilation::blend(const Val& a, const Val& b, const Val& amount)
{
    if (same(a, b))
        return a;
    const int width = std::max(a.width, b.width);
    return emit(UCR_OP_MIX, width, {broadcast(a, width), broadcast(b, width), broadcast(amount, width)});
}

Val Compilation::largest(const Val& color)
{
    return emit(UCR_OP_MAX, 1, {emit(UCR_OP_EXTRACT, 1, {color}, 0),
                                emit(UCR_OP_MAX, 1, {emit(UCR_OP_EXTRACT, 1, {color}, 1),
                                                     emit(UCR_OP_EXTRACT, 1, {color}, 2)})});
}

Val Compilation::unit(const Val& v)
{
    return emit(UCR_OP_CLAMP, v.width, {v, constant(v.width, {0.0f}), constant(v.width, {1.0f})});
}

// The weight times an amount of a mix, or times what it leaves.
Compilation::Weight Compilation::weighted(Weight w, const Val& amount, bool left)
{
    if (amount.isConst)
    {
        w.constant *= left ? 1.0f - amount.c[0] : amount.c[0];
        if (w.constant == 0.0f)
            w.factors.clear();
        return w;
    }
    size_t index = 0;
    while (index < _amounts.size() && !same(_amounts[index], amount))
        ++index;
    if (index == _amounts.size())
        _amounts.push_back(amount);
    w.factors.push_back({int(index), left});
    std::sort(w.factors.begin(), w.factors.end());
    return w;
}

Compilation::Weight Compilation::product(Weight a, const Weight& b)
{
    a.constant *= b.constant;
    a.factors.insert(a.factors.end(), b.factors.begin(), b.factors.end());
    std::sort(a.factors.begin(), a.factors.end());
    return a;
}

Val Compilation::value(const Weight& w)
{
    Val v = Val::scalar(w.constant);
    for (const auto& [index, left] : w.factors)
        v = times(v, left ? rest(_amounts[size_t(index)]) : _amounts[size_t(index)]);
    return v;
}

// a + b as one weight, and b's share of it.
Compilation::Weight Compilation::sum(const Weight& a, const Weight& b, Val* share)
{
    if (a.factors == b.factors)
    {
        Weight w = a;
        w.constant += b.constant;
        *share = Val::scalar(w.constant != 0.0f ? b.constant / w.constant : 0.0f);
        return w;
    }
    if (a.constant == b.constant && a.factors.size() == b.factors.size())
    {
        // Alike but for m in one and 1 - m in the other.
        std::vector<std::pair<int, bool>> common, onlyA, onlyB;
        std::set_intersection(a.factors.begin(), a.factors.end(), b.factors.begin(), b.factors.end(),
                              std::back_inserter(common));
        std::set_difference(a.factors.begin(), a.factors.end(), b.factors.begin(), b.factors.end(),
                            std::back_inserter(onlyA));
        std::set_difference(b.factors.begin(), b.factors.end(), a.factors.begin(), a.factors.end(),
                            std::back_inserter(onlyB));
        if (onlyA.size() == 1 && onlyB.size() == 1 && onlyA[0].first == onlyB[0].first)
        {
            const Val amount = _amounts[size_t(onlyB[0].first)];
            *share = onlyB[0].second ? rest(amount) : amount;
            Weight w;
            w.constant = a.constant;
            w.factors = common;
            return w;
        }
    }
    const Val vb = value(b), total = plus(value(a), vb);
    *share = over(vb, total);
    return weighted(Weight(), total, false);
}

// a / b.
Val Compilation::ratio(const Weight& a, const Weight& b)
{
    if (a.factors == b.factors && b.constant != 0.0f)
        return Val::scalar(a.constant / b.constant);
    return over(value(a), value(b));
}

Compilation::Weight Compilation::total(std::vector<Weight> weights)
{
    Weight none;
    none.constant = 0.0f;
    weights.erase(std::remove_if(weights.begin(), weights.end(), [](const Weight& w) { return w.constant == 0.0f; }),
                  weights.end());
    if (weights.empty())
        return none;
    // First what adds up without an instruction.
    Val share;
    for (bool again = true; again;)
    {
        again = false;
        for (size_t i = 0; i < weights.size() && !again; ++i)
            for (size_t k = i + 1; k < weights.size() && !again; ++k)
            {
                const auto& a = weights[i];
                const auto& b = weights[k];
                size_t different = 0;
                for (size_t f = 0; f < std::min(a.factors.size(), b.factors.size()); ++f)
                    different += a.factors[f] != b.factors[f] ? 1u : 0u;
                if (a.factors != b.factors && !(a.constant == b.constant && a.factors.size() == b.factors.size() &&
                                                different == 1))
                    continue;
                const size_t code = _code.size();
                const Weight w = sum(a, b, &share);
                again = w.factors.size() < a.factors.size() || a.factors == b.factors || code == _code.size();
                if (again)
                {
                    weights[i] = w;
                    weights.erase(weights.begin() + long(k));
                }
            }
    }
    Weight w = weights[0];
    for (size_t i = 1; i < weights.size(); ++i)
        w = sum(w, weights[i], &share);
    return w;
}

// Scales what a lobe scatters. What it lets through stays, as MaterialX's multiply has it.
void Compilation::tint(Lobe* lobe, const Val& by)
{
    if (isAll(by, 1.0f))
        return;
    switch (lobe->kind)
    {
    case Lobe::Kind::Hair:
        for (int k = 0; k < 3; ++k)
            lobe->hair[size_t(k)] = times(lobe->hair[size_t(k)], by);
        return;
    case Lobe::Kind::ThinFilm:
        return;
    case Lobe::Kind::Metal:
        // Fresnel's curve goes to white at grazing angles, whatever the colour: the brightness scales all of it.
        if (by.width == 1)
            lobe->weight = times(lobe->weight, by);
        else
        {
            const Val most = largest(by), hue = over(by, most);
            lobe->weight = times(lobe->weight, most);
            // OpenPBR's curve goes to white at grazing angles all the same, but for what the colour of the
            // edge takes from it: as much as makes it right at 75 degrees (Fresnel's F of the tinted metal
            // is the tint's part of the metal's, solved for specular_color).
            const auto edge = [&](const Val& f0) { return plus(f0, times(rest(f0), Val::scalar(kRise))); };
            const Val taken = plus(times(rest(hue), Val::scalar(0.302148f)),
                                   times(times(hue, edge(lobe->color)), rest(lobe->edge)));
            lobe->color = times(lobe->color, hue);
            lobe->grazing = times(lobe->grazing, hue);
            lobe->edge = unit(rest(emit(UCR_OP_DIV, 3, {taken, edge(lobe->color)})));
        }
        return;
    case Lobe::Kind::Transmission:
        lobe->reflected = times(lobe->reflected, by);
        break;
    default:
        break;
    }
    lobe->color = times(lobe->color, by);
}

// A BSDF node as a sum of stacks.
bool Compilation::bsdf(const std::string& nodeName, std::vector<Term>* out)
{
    out->clear();
    if (nodeName.empty())
    {
        out->push_back(Term());  // nothing connected: scatters nothing and lets everything through
        return true;
    }
    const auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end() || _depth > 128)
        return false;
    const NetworkNode& node = found->second;
    const mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
    const std::string cat = def ? def->getNodeString() : std::string();
    ++_depth;
    const InputFn in = def ? inputsOf(node, def) : InputFn();
    const auto child = [&](const char* name, std::vector<Term>* terms) { return bsdf(upstream(node, name), terms); };
    bool ok = true;
    if (cat == "mix")
    {
        const Val amount = unit(in("mix"));
        std::vector<Term> fg, bg;
        if (!isAll(amount, 0.0f))
            ok = child("fg", &fg);
        if (!isAll(amount, 1.0f))
            ok = child("bg", &bg) && ok;
        for (Term& t : fg)
            t.weight = weighted(t.weight, amount, false);
        for (Term& t : bg)
            t.weight = weighted(t.weight, amount, true);
        *out = std::move(fg);
        out->insert(out->end(), bg.begin(), bg.end());
    }
    else if (cat == "multiply")
    {
        ok = child("in1", out);
        const Val by = unit(in("in2"));
        for (Term& t : *out)
            for (Lobe& l : t.stack)
                tint(&l, by);
    }
    else if (cat == "add")
    {
        std::vector<Term> a, b;
        ok = child("in1", &a);
        ok = child("in2", &b) && ok;
        const auto hides = [](const std::vector<Term>& terms) {
            return std::all_of(terms.begin(), terms.end(), [](const Term& t) { return t.opaque; });
        };
        const bool opaque = hides(a) || hides(b);
        *out = std::move(a);
        out->insert(out->end(), b.begin(), b.end());
        if (opaque)
        {
            out->erase(std::remove_if(out->begin(), out->end(), [](const Term& t) { return t.stack.empty(); }),
                       out->end());
            for (Term& t : *out)
                t.opaque = true;
        }
        else
        {
            // What both let through is t1 + t2 - 1.
            const auto whole = std::find_if(out->begin(), out->end(),
                                            [](const Term& t) { return t.stack.empty() && t.weight.one(); });
            if (whole != out->end())
                out->erase(whole);
            else
            {
                Term less;
                less.weight.constant = -1.0f;
                out->push_back(less);
            }
        }
    }
    else if (cat == "layer" && def->getActiveInput("base") && def->getActiveInput("base")->getType() == "VDF")
    {
        ok = child("top", out);
        Medium inside;
        if (const std::string from = upstream(node, "base"); ok && !from.empty())
        {
            ok = medium(from, &inside);
            for (Term& t : *out)
                for (Lobe& l : t.stack)
                    fillWith(&l, inside);
        }
    }
    else if (cat == "layer")
    {
        std::vector<Term> top, base;
        ok = child("top", &top);
        ok = child("base", &base) && ok;
        layer(top, base, out);
    }
    else
    {
        std::vector<Lobe> stack;
        ok = def && lobes(node, in, cat, &stack);
        if (ok)
        {
            Term t;
            t.stack = stack;
            t.opaque = stack.back().opaque();
            // What lets light in lets the base be seen where it is not: its weight is a coverage.
            if (stack.back().kind == Lobe::Kind::Transmission && !isAll(stack.back().weight, 1.0f))
            {
                const Val amount = unit(stack.back().weight);
                t.stack.back().weight = Val::scalar(1.0f);
                Term open;
                open.weight = weighted(open.weight, amount, true);
                t.weight = weighted(t.weight, amount, false);
                out->push_back(open);
            }
            out->push_back(t);
        }
        else
            warn("unsupported BSDF " + node.nodeDef);
    }
    --_depth;
    return ok;
}

// The medium behind a lobe that transmits, as OpenPBR has it: the colour light keeps over a depth, which
// is chosen so that no channel comes near the darkest OpenPBR can tell from black. The tint of the
// surface, which OpenPBR leaves out where there is a depth, goes the same way. Nothing gets past another
// lobe to its medium.
void Compilation::fillWith(Lobe* lobe, const Medium& inside)
{
    if (lobe->kind != Lobe::Kind::Transmission)
        return;
    const Val extinction = plus(inside.first, inside.second);
    const Val most = largest(extinction);
    lobe->depth = emit(UCR_OP_SELECT_GT, 1,
                       {most, Val::scalar(1e-9f),
                        emit(UCR_OP_DIV, 1, {Val::scalar(1.0f), emit(UCR_OP_MAX, 1, {most, Val::scalar(1e-9f)})}),
                        Val::scalar(0.0f)});
    const Val depths = broadcast(lobe->depth, 3);
    lobe->color = times(lobe->color, emit(UCR_OP_EXP, 3, {times(times(extinction, depths), Val::scalar(-1.0f))}));
    lobe->scatter = times(inside.second, depths);
    lobe->scatterAnisotropy = inside.anisotropy;
}

// top.response + top.throughput * base, for every stack of the top over every one of the base.
void Compilation::layer(const std::vector<Term>& top, const std::vector<Term>& base, std::vector<Term>* out)
{
    out->clear();
    const auto totalOf = [&](const std::vector<Term>& terms, bool positive) {
        std::vector<Weight> weights;
        for (const Term& t : terms)
            if (t.weight.constant > 0.0f || !positive)
                weights.push_back(t.weight);
        return total(weights);
    };
    // Every stack of the top is there once for each of the base, and has to count once.
    const Weight baseTotal = totalOf(base, true);
    // An add of full lobes lets through less than each: t1 + t2 - 1 of the t1 + t2 that its stacks would.
    const bool less = std::any_of(top.begin(), top.end(), [](const Term& t) { return t.weight.constant < 0.0f; });
    Val share = Val::scalar(1.0f);
    if (less)
        share = unit(over(value(totalOf(top, false)), value(totalOf(top, true))));
    for (const Term& t : top)
    {
        if (t.weight.constant < 0.0f)
            continue;
        if (t.opaque)
        {
            out->push_back(t);
            continue;
        }
        Term above = t;
        if (!baseTotal.one())
            for (Lobe& l : above.stack)
                tint(&l, over(Val::scalar(1.0f), value(baseTotal)));
        for (const Term& b : base)
        {
            if (b.weight.constant < 0.0f)
                continue;
            Term both = above;
            both.weight = product(t.weight, b.weight);
            both.opaque = b.opaque;
            for (Lobe l : b.stack)
            {
                tint(&l, share);
                both.stack.push_back(l);
            }
            out->push_back(both);
        }
    }
}

// MaterialX's roughness is alpha along the tangent and across, ours its root and an anisotropy.
void Compilation::roughness(const Val& alphas, Lobe* lobe)
{
    Val x = alphas, y = alphas;
    if (alphas.width >= 2)
    {
        x = emit(UCR_OP_EXTRACT, 1, {alphas}, 0);
        y = emit(UCR_OP_EXTRACT, 1, {alphas}, 1);
    }
    x = unit(x);
    y = unit(y);
    lobe->roughness = emit(UCR_OP_SQRT, 1, {emit(UCR_OP_SQRT, 1, {times(x, y)})});
    const Val most = emit(UCR_OP_MAX, 1, {emit(UCR_OP_MAX, 1, {x, y}), Val::scalar(1e-6f)});
    lobe->anisotropy = same(x, y) ? Val::scalar(0.0f)
                                  : unit(rest(emit(UCR_OP_DIV, 1, {emit(UCR_OP_MIN, 1, {x, y}), most})));
}

// The colour with which OpenPBR's diffuse reflects as much light, over all directions, as MaterialX's
// Oren-Nayar without compensation or its Burley do with this one.
Val Compilation::diffuseColor(const Val& color, const Val& roughness, bool burley)
{
    if (!burley && roughness.isConst && roughness.c[0] <= 0.0f)
        return color;
    const Val r = unit(roughness), one = Val::scalar(1.0f);
    const auto plusTimes = [&](float a, float b, const Val& x) { return plus(Val::scalar(a), times(Val::scalar(b), x)); };
    Val wanted;
    if (burley)
        wanted = plusTimes(0.95295f, 0.11289f, r);  // the mean of mx_burley_diffuse_dir_albedo
    else
    {
        // A + B x of Oren and Nayar, with the mean of what they multiply B by.
        const Val r2 = times(r, r);
        const Val a = emit(UCR_OP_DIV, 1, {r2, plus(r2, Val::scalar(0.33f))});
        const Val b = emit(UCR_OP_DIV, 1, {r2, plus(r2, Val::scalar(0.09f))});
        wanted = plus(plusTimes(1.0f, -0.5f, a), times(b, Val::scalar(0.45f * 0.214257f)));
    }
    // OpenPBR's (Fujii's, with what is scattered more than once) comes to E c / (1 - c (1 - E)).
    constexpr float kF1 = 0.5f - 2.0f / (3.0f * float(M_PI)), kF2 = 2.0f / 3.0f - 28.0f / (15.0f * float(M_PI));
    const Val e = emit(UCR_OP_DIV, 1, {plusTimes(1.0f, kF2, r), plusTimes(1.0f, kF1, r)});
    const Val t = times(color, wanted);
    return unit(emit(UCR_OP_DIV, 3, {t, plus(e, times(t, emit(UCR_OP_SUB, 1, {one, e})))}));
}

// Conty and Kulla's sheen as OpenPBR's fuzz, which is Zeltner's: the roughness and the weight with which that
// reflects about as much at every angle (docs/MATERIALX_COVERAGE_PLAN.md, phase 6). The weight stays within
// 1, for light not to be made.
Val Compilation::charlieToFuzz(Val* roughness)
{
    const Val log = emit(UCR_OP_LN, 1, {emit(UCR_OP_CLAMP, 1, {*roughness, Val::scalar(0.005f), Val::scalar(1.0f)})});
    const auto line = [&](float a, float b) { return plus(Val::scalar(a), times(Val::scalar(b), log)); };
    *roughness = emit(UCR_OP_MAX, 1, {line(0.82f, 0.19f), line(0.703f, 0.0813f)});
    return emit(UCR_OP_MIN, 1, {line(0.74f, -0.22f), Val::scalar(1.0f)});
}

// What OpenPBR's fuzz reflects of light from everywhere, over all angles it is seen at.
Val Compilation::fuzzMean(const Val& roughness)
{
    return plus(Val::scalar(0.0163f), times(Val::scalar(0.4638f), emit(UCR_OP_POW, 1, {unit(roughness), Val::scalar(1.9f)})));
}

// The colour of what is below a sheen. OpenPBR's fuzz takes what it reflects from the light on its way in and
// on its way out, and MaterialX's layer on its way out alone: the one on its way in is made up for, as far as
// a colour goes.
Val Compilation::underFuzz(const Val& color, const Val& weight, const Val& roughness)
{
    return unit(emit(UCR_OP_DIV, 3, {color, broadcast(rest(times(unit(weight), fuzzMean(roughness))), 3)}));
}

// The lobes of one BSDF node, from the top down.
bool Compilation::lobes(const NetworkNode& node, const InputFn& in, const std::string& cat, std::vector<Lobe>* out)
{
    const auto connected = [&node](const char* name) { return !upstream(node, name).empty(); };
    Lobe l;
    if (connected("normal"))
        l.normal = resize(in("normal"), 3);
    if (connected("tangent"))
        l.tangent = resize(in("tangent"), 3);
    if (cat != "chiang_hair_bsdf" && cat != "thin_film_bsdf")
        l.weight = in("weight");
    const auto color = [&](const char* name) { return resize(in(name), 3); };
    if (cat == "dielectric_bsdf" || cat == "conductor_bsdf" || cat == "generalized_schlick_bsdf")
    {
        l.filmThickness = times(in("thinfilm_thickness"), Val::scalar(0.001f));
        l.filmIor = in("thinfilm_ior");
        const Val back = in("retroreflective");
        l.retro = back.isConst && back.c[0] != 0.0f;
    }
    // Light that gets in, under a reflection of its own: MaterialX turns that around alone.
    const auto passOn = [&](const Lobe& above) {
        Lobe under = above;
        under.kind = Lobe::Kind::Transmission;
        under.reflected = constant(3, {0.0f});
        under.retro = false;
        out->push_back(above);
        return under;
    };

    if (cat == "oren_nayar_diffuse_bsdf" || cat == "burley_diffuse_bsdf")
    {
        l.kind = Lobe::Kind::Diffuse;
        l.color = color("color");
        l.roughness = in("roughness");
        // OpenPBR's diffuse makes up for the light a rough surface loses, which these two do not, or not to
        // the same amount.
        const Val compensated = in("energy_compensation");
        if (!(compensated.isConst && compensated.valid && compensated.c[0] != 0.0f))
            l.color = diffuseColor(l.color, l.roughness, cat == "burley_diffuse_bsdf");
    }
    else if (cat == "translucent_bsdf")
    {
        l.kind = Lobe::Kind::Translucent;
        l.color = color("color");
    }
    else if (cat == "subsurface_bsdf")
    {
        l.kind = Lobe::Kind::Subsurface;
        l.color = color("color");
        l.radius = color("radius");
        l.scatterAnisotropy = in("anisotropy");
    }
    else if (cat == "sheen_bsdf")
    {
        l.kind = Lobe::Kind::Sheen;
        l.color = color("color");
        l.roughness = in("roughness");
        if (in("mode").str != "zeltner")
            l.weight = times(l.weight, charlieToFuzz(&l.roughness));
    }
    else if (cat == "thin_film_bsdf")
    {
        l.kind = Lobe::Kind::ThinFilm;
        l.filmThickness = times(in("thickness"), Val::scalar(0.001f));
        l.filmIor = in("ior");
    }
    else if (cat == "dielectric_bsdf")
    {
        roughness(in("roughness"), &l);
        l.ior = in("ior");
        l.color = color("tint");
        const std::string mode = in("scatter_mode").str;
        l.kind = mode == "T" || mode == "RT" ? Lobe::Kind::Transmission : Lobe::Kind::Dielectric;
        if (mode == "RT" && l.retro)
        {
            l.kind = Lobe::Kind::Dielectric;
            l = passOn(l);
        }
        else if (mode == "RT")
            l.reflected = l.color;
        l.retro = l.retro && l.kind == Lobe::Kind::Dielectric;
    }
    else if (cat == "conductor_bsdf")
    {
        l.kind = Lobe::Kind::Metal;
        roughness(in("roughness"), &l);
        const Val n = color("ior"), k = color("extinction");
        l.color = conductorFresnel(n, k, 1.0f);
        // OpenPBR's specular_color is what the metal has at 82 degrees of what Schlick's curve has there.
        l.edge = unit(emit(UCR_OP_DIV, 3, {conductorFresnel(n, k, 1.0f / 7.0f),
                                           plus(l.color, times(rest(l.color), Val::scalar(kRise)))}));
    }
    else if (cat == "generalized_schlick_bsdf")
    {
        roughness(in("roughness"), &l);
        const std::string mode = in("scatter_mode").str;
        const bool transmits = mode == "T" || mode == "RT";
        const Val c0 = color("color0"), c82 = color("color82"), c90 = color("color90"), exponent = in("exponent");
        const Val most = largest(c0);
        const Val f0 = emit(UCR_OP_CLAMP, 1, {transmits ? emit(UCR_OP_DOT, 3, {c0, constant(3, {1.0f / 3.0f})}) : most,
                                              Val::scalar(1e-4f), Val::scalar(0.98f)});
        const Val root = emit(UCR_OP_SQRT, 1, {f0});
        l.ior = emit(UCR_OP_DIV, 1, {plus(Val::scalar(1.0f), root), rest(root)});
        // The curve of a dielectric, or any other: OpenPBR's metal, right at 0, at 82 and, going to white, at 90
        // degrees.
        const bool dielectric = !(most.isConst && most.c[0] >= 0.5f) && isAll(c82, 1.0f) && isAll(c90, 1.0f) &&
                                isAll(exponent, 5.0f);
        l.kind = dielectric ? Lobe::Kind::Dielectric : Lobe::Kind::Metal;
        if (dielectric)
            l.color = emit(UCR_OP_DIV, 3, {c0, broadcast(f0, 3)});
        else
        {
            // All of it scaled by the brightest there is, what goes to white goes to that.
            const Val whole = emit(UCR_OP_CLAMP, 1, {emit(UCR_OP_MAX, 1, {most, largest(c90)}), Val::scalar(1e-6f),
                                                     Val::scalar(1.0f)});
            l.passes = true;
            l.weight = times(l.weight, whole);
            l.color = over(c0, whole);
            l.grazing = over(c90, whole);
            l.exponent = exponent;
            const Val rise = emit(UCR_OP_POW, 1, {Val::scalar(6.0f / 7.0f), exponent});
            l.edge = unit(emit(UCR_OP_DIV, 3, {times(blend(l.color, l.grazing, rise), c82),
                                               emit(UCR_OP_MAX, 3, {plus(l.color, times(rest(l.color), Val::scalar(kRise))),
                                                                    constant(3, {1e-6f})})}));
        }
        if (transmits)
        {
            const Val white = constant(3, {1.0f});
            if (mode == "RT" && (!dielectric || l.retro))
                l = passOn(l);
            l.kind = Lobe::Kind::Transmission;
            l.passes = l.retro = false;
            l.reflected = mode == "RT" && dielectric && out->empty() ? l.color : constant(3, {0.0f});
            l.color = white;
        }
    }
    else if (cat == "chiang_hair_bsdf")
    {
        l.kind = Lobe::Kind::Hair;
        static const char* const inputs[] = {"tint_R", "tint_TT", "tint_TRT", "ior", "roughness_R", "roughness_TT",
                                             "roughness_TRT", "cuticle_angle", "absorption_coefficient"};
        for (size_t k = 0; k < kHairSlots.size(); ++k)
            l.hair[k] = resize(in(inputs[k]), kHairSlots[k].second);
        if (connected("curve_direction"))
            l.tangent = resize(in("curve_direction"), 3);
    }
    else
        return false;
    // Without anisotropy the tangent says nothing.
    if (l.kind != Lobe::Kind::Hair && isAll(l.anisotropy, 0.0f))
        l.tangent = Val();
    out->push_back(l);
    return true;
}

// How much of what is below a lobe is seen through it, by the angle it is seen at: Schlick's curve.
Val Compilation::seenThrough(const Lobe& l)
{
    Val reflected;
    if (isAll(l.weight, 0.0f))
        return Val::scalar(1.0f);
    if (l.kind == Lobe::Kind::Dielectric || l.kind == Lobe::Kind::Metal)
    {
        const Val normal = l.normal.valid ? l.normal : emit(UCR_OP_NORMAL, 3, {}, UCR_SPACE_WORLD);
        const Val along = emit(UCR_OP_DOT, 3, {normal, emit(UCR_OP_VIEWDIRECTION, 3, {}, UCR_SPACE_WORLD)});
        const Val x = unit(rest(emit(UCR_OP_ABS, 1, {along})));
        const Val mean = constant(3, {1.0f / 3.0f});
        Val straight, grazing = Val::scalar(1.0f);
        if (l.kind == Lobe::Kind::Dielectric)
        {
            const Val r = emit(UCR_OP_DIV, 1, {emit(UCR_OP_SUB, 1, {l.ior, Val::scalar(1.0f)}),
                                               plus(l.ior, Val::scalar(1.0f))});
            straight = times(r, r);
        }
        else
        {
            straight = emit(UCR_OP_DOT, 3, {l.color, mean});
            grazing = emit(UCR_OP_DOT, 3, {l.grazing, mean});
        }
        reflected = blend(straight, grazing, emit(UCR_OP_POW, 1, {x, l.exponent}));
    }
    else
        reflected = l.kind == Lobe::Kind::Sheen ? fuzzMean(l.roughness) : Val::scalar(0.0f);
    return unit(rest(times(reflected, l.weight)));
}

// What a metal reflects at an angle with a cosine of c, as mx_fresnel_conductor.
Val Compilation::conductorFresnel(const Val& n, const Val& k, float c)
{
    const auto minus = [&](const Val& a, const Val& b) { return emit(UCR_OP_SUB, 3, {a, b}); };
    const auto by = [&](const Val& a, const Val& b) {
        return emit(UCR_OP_DIV, 3, {a, emit(UCR_OP_MAX, 3, {b, constant(3, {1e-6f})})});
    };
    const Val c2 = constant(3, {c * c}), s2 = constant(3, {1.0f - c * c});
    const Val n2 = times(n, n), k2 = times(k, k);
    const Val t0 = minus(minus(n2, k2), s2);
    const Val ab = emit(UCR_OP_SQRT, 3, {plus(times(t0, t0), times(times(n2, k2), constant(3, {4.0f})))});
    const Val a = emit(UCR_OP_SQRT, 3, {emit(UCR_OP_MAX, 3, {times(plus(ab, t0), constant(3, {0.5f})), constant(3, {0.0f})})});
    const Val t1 = plus(ab, c2), t2 = times(a, constant(3, {2.0f * c}));
    const Val rs = by(minus(t1, t2), plus(t1, t2));
    const Val t3 = plus(times(c2, ab), times(s2, s2)), t4 = times(t2, s2);
    const Val rp = times(rs, by(minus(t3, t4), plus(t3, t4)));
    return unit(times(plus(rp, rs), constant(3, {0.5f})));
}

// A stack as OpenPBR surfaces: one, or where its lobes have no place in one, the top by itself beside what
// is seen through it of the rest.
void Compilation::place(const std::vector<Lobe>& stack, const Weight& weight, std::vector<Part>* out)
{
    using Kind = Lobe::Kind;
    const auto apart = [&](size_t at) {
        const auto film = [](const Lobe& l) { return l.kind == Kind::ThinFilm; };
        at = std::max(at, size_t(1));
        while (at + 1 < stack.size() && std::all_of(stack.begin(), stack.begin() + long(at), film))
            ++at;
        Weight below = weight;
        for (size_t i = 0; i < at; ++i)
            below = weighted(below, seenThrough(stack[i]), false);
        place({stack.begin(), stack.begin() + long(at)}, weight, out);
        place({stack.begin() + long(at), stack.end()}, below, out);
    };
    const Lobe& last = stack.back();
    Part part;
    part.weight = weight;
    Surface& s = part.surface;
    s.stacked = true;
    if (last.kind == Kind::Hair)
    {
        if (stack.size() > 1)
            return apart(stack.size() - 1);
        s.base = Surface::Base::Nothing;
        s.hair = true;
        for (size_t k = 0; k < kHairSlots.size(); ++k)
            s.set(kHairSlots[k].first, last.hair[k], kHairSlots[k].second);
        s.set(UCR_SLOT_GEOMETRY_NORMAL, last.normal, 3);
        s.set(UCR_SLOT_GEOMETRY_TANGENT, last.tangent, 3);
        out->push_back(part);
        return;
    }

    // A view turned around is one of a whole surface: of what the diffuse base looks the same to.
    for (size_t i = 0; i + 1 < stack.size(); ++i)
    {
        const auto plain = [](const Lobe& l) {
            return l.kind == Kind::Subsurface || (l.kind == Kind::Diffuse && isAll(l.roughness, 0.0f)) ||
                   l.kind == Kind::ThinFilm;
        };
        if (stack[i].retro != stack[i + 1].retro && !plain(stack[i]) && !(plain(stack[i + 1]) && i + 2 == stack.size()))
            return apart(i + 1);
    }
    for (const Lobe& l : stack)
        s.retro = s.retro || l.retro;
    const auto hasFilm = [](const Lobe& l) { return l.kind != Kind::ThinFilm && !isAll(l.filmThickness, 0.0f); };

    // Whether the interface of the base is asked for by what is below.
    const auto wantsInterface = [&](size_t from, const Lobe& above) {
        for (size_t i = from; i < stack.size(); ++i)
        {
            const Lobe& l = stack[i];
            if (l.kind == Kind::Dielectric || l.kind == Kind::Metal)
                return true;
            if (l.kind == Kind::Transmission &&
                !(isAll(l.reflected, 0.0f) && same(l.roughness, above.roughness) && same(l.ior, above.ior) &&
                  same(l.anisotropy, above.anisotropy) && same(l.normal, above.normal) &&
                  same(l.tangent, above.tangent) && same(l.filmThickness, above.filmThickness) &&
                  same(l.filmIor, above.filmIor)))
                return true;
            if (l.kind != Kind::Sheen && !same(l.normal, above.normal))
                return true;
        }
        return false;
    };

    for (const int slot : {UCR_SLOT_BASE_WEIGHT, UCR_SLOT_SPECULAR_WEIGHT, UCR_SLOT_SPECULAR_ROUGHNESS,
                           UCR_SLOT_COAT_DARKENING})
        s.set(slot, Val::scalar(0.0f), 1);
    const Lobe* fuzz = nullptr;
    const Lobe* coat = nullptr;
    const Lobe* interface = nullptr;
    const auto surfaceOf = [&](const Lobe& l) {
        s.set(UCR_SLOT_SPECULAR_ROUGHNESS, l.roughness, 1);
        s.set(UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY, l.anisotropy, 1);
        s.set(UCR_SLOT_SPECULAR_IOR, l.ior, 1);
        s.set(UCR_SLOT_GEOMETRY_NORMAL, l.normal, 3);
        s.set(UCR_SLOT_GEOMETRY_TANGENT, l.tangent, 3);
        if (hasFilm(l))
        {
            s.set(UCR_SLOT_THIN_FILM_WEIGHT,
                  emit(UCR_OP_SELECT_GT, 1, {l.filmThickness, Val::scalar(0.0f), Val::scalar(1.0f), Val::scalar(0.0f)}), 1);
            s.set(UCR_SLOT_THIN_FILM_THICKNESS, l.filmThickness, 1);
            s.set(UCR_SLOT_THIN_FILM_IOR, l.filmIor, 1);
        }
    };
    const auto below = [&](const Val& color) { return fuzz ? underFuzz(color, fuzz->weight, fuzz->roughness) : color; };
    for (size_t i = 0; i < stack.size(); ++i)
    {
        const Lobe& l = stack[i];
        switch (l.kind)
        {
        case Kind::Sheen:
            // OpenPBR has it on top, wherever it is here.
            if (fuzz)
                return apart(i);
            fuzz = &l;
            s.set(UCR_SLOT_FUZZ_WEIGHT, l.weight, 1);
            s.set(UCR_SLOT_FUZZ_COLOR, l.color, 3);
            s.set(UCR_SLOT_FUZZ_ROUGHNESS, l.roughness, 1);
            break;
        case Kind::ThinFilm:
            s.set(UCR_SLOT_THIN_FILM_WEIGHT, Val::scalar(1.0f), 1);
            s.set(UCR_SLOT_THIN_FILM_THICKNESS, l.filmThickness, 1);
            s.set(UCR_SLOT_THIN_FILM_IOR, l.filmIor, 1);
            break;
        case Kind::Dielectric:
        {
            // OpenPBR's coat has a weight as MaterialX has it, how much of it is there; that of its interface
            // is one of the reflection at normal incidence. So one that is there in part is a coat, or if there
            // is a coat already, two surfaces: with it and without.
            const bool inPart = i + 1 < stack.size() && stack.back().kind != Kind::Transmission && !isAll(l.weight, 1.0f);
            if (inPart && !wantsInterface(i + 1, l) && (coat || hasFilm(l) || !isAll(l.color, 1.0f)))
            {
                std::vector<Lobe> with = stack, without = stack;
                with[i].weight = Val::scalar(1.0f);
                without.erase(without.begin() + long(i));
                const Val amount = unit(l.weight);
                place(with, weighted(weight, amount, false), out);
                place(without, weighted(weight, amount, true), out);
                return;
            }
            if (!inPart && !wantsInterface(i + 1, l))
            {
                // Where nothing is below, that the reflection is scaled is all there is to a weight.
                interface = &l;
                const bool alone = i + 1 == stack.size();
                s.set(UCR_SLOT_SPECULAR_WEIGHT, alone ? Val::scalar(1.0f) : l.weight, 1);
                s.set(UCR_SLOT_SPECULAR_COLOR, alone ? times(l.color, l.weight) : l.color, 3);
                surfaceOf(l);
            }
            else if (!coat && !hasFilm(l) && isAll(l.color, 1.0f))
            {
                coat = &l;
                s.set(UCR_SLOT_COAT_WEIGHT, l.weight, 1);
                s.set(UCR_SLOT_COAT_ROUGHNESS, l.roughness, 1);
                s.set(UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY, l.anisotropy, 1);
                s.set(UCR_SLOT_COAT_IOR, l.ior, 1);
                s.set(UCR_SLOT_GEOMETRY_COAT_NORMAL, l.normal, 3);
                s.set(UCR_SLOT_GEOMETRY_COAT_TANGENT, l.tangent, 3);
            }
            else
                return apart(i);
            break;
        }
        case Kind::Metal:
            if (i + 1 < stack.size())
                return apart(i + 1);  // a Schlick curve over something
            s.set(UCR_SLOT_BASE_WEIGHT, Val::scalar(1.0f), 1);
            s.set(UCR_SLOT_BASE_COLOR, below(l.color), 3);
            s.set(UCR_SLOT_BASE_METALNESS, Val::scalar(1.0f), 1);
            s.set(UCR_SLOT_SPECULAR_WEIGHT, l.weight, 1);
            s.set(UCR_SLOT_SPECULAR_COLOR, l.edge, 3);
            surfaceOf(l);
            break;
        case Kind::Transmission:
            s.set(UCR_SLOT_TRANSMISSION_WEIGHT, Val::scalar(1.0f), 1);
            s.set(UCR_SLOT_TRANSMISSION_COLOR, l.color, 3);
            s.set(UCR_SLOT_TRANSMISSION_DEPTH, l.depth, 1);
            s.set(UCR_SLOT_TRANSMISSION_SCATTER, l.scatter, 3);
            s.set(UCR_SLOT_TRANSMISSION_SCATTER_ANISOTROPY, l.scatterAnisotropy, 1);
            // The weight of the interface bends less light, so all of it is in the colour.
            s.set(UCR_SLOT_SPECULAR_COLOR, interface ? times(interface->color, interface->weight) : l.reflected, 3);
            s.set(UCR_SLOT_SPECULAR_WEIGHT, Val::scalar(1.0f), 1);
            if (!interface)
                surfaceOf(l);
            break;
        case Kind::Diffuse:
            s.set(UCR_SLOT_BASE_WEIGHT, l.weight, 1);
            s.set(UCR_SLOT_BASE_COLOR, below(l.color), 3);
            s.set(UCR_SLOT_BASE_DIFFUSE_ROUGHNESS, l.roughness, 1);
            break;
        case Kind::Subsurface:
        case Kind::Translucent:
            s.set(UCR_SLOT_SUBSURFACE_WEIGHT, l.weight, 1);
            s.set(UCR_SLOT_SUBSURFACE_COLOR, below(l.color), 3);
            s.set(UCR_SLOT_SUBSURFACE_RADIUS_SCALE, l.radius, 3);
            // Thin walls make a diffuse lobe of what scatters inside, and all forward is all through.
            s.set(UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY,
                  l.kind == Kind::Translucent ? Val::scalar(1.0f) : l.scatterAnisotropy, 1);
            if (l.kind == Kind::Translucent)
                s.set(UCR_SLOT_GEOMETRY_THIN_WALLED, Val::scalar(1.0f), 1);
            break;
        case Kind::Hair:
            break;
        }
        if (i + 1 == stack.size() && !interface && l.normal.valid)
            s.set(UCR_SLOT_GEOMETRY_NORMAL, l.normal, 3);
    }
    out->push_back(part);
}

// ---------------------------------------------------------------------------------------------------
// Surfaces, and their mixes.

Val Compilation::get(const Surface& s, int slot, int width) const
{
    const auto found = s.slots.find(slot);
    if (found != s.slots.end())
        return found->second.first;
    float defaults[UCR_SLOT_STORAGE] = {};
    if (s.base == Surface::Base::Defaults)
        defaultSlots(defaults);
    return Val::constant(width, defaults + slot);
}

// Two surfaces as one with b's share, where OpenPBR has that mix itself (§2.3 of the plan): false where not. With force, by
// mixing whatever inputs are different.
bool Compilation::merge(const Surface& a, const Surface& b, const Val& share, bool force, Surface* out)
{
    if (a.hair != b.hair || a.retro != b.retro)
        return false;
    if (a.hair)
    {
        *out = a;
        for (const auto& [slot, stored] : a.slots)
            if (!same(stored.first, get(b, slot, stored.second)))
                return false;
        return a.slots.size() == b.slots.size();
    }
    // What a surface has at all: a slot of a lobe without weight says nothing.
    const auto counts = [&](const Surface& s, int slot) {
        const auto at = [&](int weight) { return get(s, weight, 1); };
        const auto none = [&](int weight) { return isAll(at(weight), 0.0f); };
        const auto whole = [&](int weight) { return isAll(at(weight), 1.0f); };
        const bool metal = !none(UCR_SLOT_BASE_METALNESS), dielectric = !whole(UCR_SLOT_BASE_METALNESS);
        const bool transmits = dielectric && !none(UCR_SLOT_TRANSMISSION_WEIGHT);
        const bool opaque = dielectric && !whole(UCR_SLOT_TRANSMISSION_WEIGHT);
        const bool scatters = opaque && !none(UCR_SLOT_SUBSURFACE_WEIGHT);
        const bool diffuse = opaque && !whole(UCR_SLOT_SUBSURFACE_WEIGHT) && !none(UCR_SLOT_BASE_WEIGHT);
        const bool interface = !none(UCR_SLOT_SPECULAR_WEIGHT);
        if (slot == UCR_SLOT_BASE_COLOR)
            return metal || diffuse;
        if (slot == UCR_SLOT_BASE_WEIGHT)
            return metal || (opaque && !whole(UCR_SLOT_SUBSURFACE_WEIGHT));
        if (slot == UCR_SLOT_BASE_DIFFUSE_ROUGHNESS)
            return diffuse;
        if (slot == UCR_SLOT_SPECULAR_COLOR || slot == UCR_SLOT_SPECULAR_ROUGHNESS ||
            slot == UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY)
            return interface;
        if (slot == UCR_SLOT_SPECULAR_IOR)
            return interface && dielectric;
        if (slot == UCR_SLOT_TRANSMISSION_WEIGHT)
            return dielectric;
        if (slot > UCR_SLOT_TRANSMISSION_WEIGHT && slot <= UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER)
            return transmits;
        if (slot == UCR_SLOT_SUBSURFACE_WEIGHT)
            return opaque;
        if (slot > UCR_SLOT_SUBSURFACE_WEIGHT && slot <= UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY)
            return scatters;
        if (slot > UCR_SLOT_FUZZ_WEIGHT && slot <= UCR_SLOT_FUZZ_ROUGHNESS)
            return !none(UCR_SLOT_FUZZ_WEIGHT);
        if ((slot > UCR_SLOT_COAT_WEIGHT && slot <= UCR_SLOT_COAT_DARKENING) ||
            slot == UCR_SLOT_GEOMETRY_COAT_NORMAL || slot == UCR_SLOT_GEOMETRY_COAT_TANGENT)
            return !none(UCR_SLOT_COAT_WEIGHT);
        if (slot > UCR_SLOT_THIN_FILM_WEIGHT && slot <= UCR_SLOT_THIN_FILM_IOR)
            return !none(UCR_SLOT_THIN_FILM_WEIGHT);
        if (slot == UCR_SLOT_GEOMETRY_THIN_WALLED)
            return transmits || scatters;
        if (slot == UCR_SLOT_GEOMETRY_TANGENT)
            return !none(UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY);
        return true;
    };
    std::map<int, int> widths;
    for (const Surface* s : {&a, &b})
        for (const auto& [slot, stored] : s->slots)
            widths[slot] = stored.second;
    for (const SlotInfo& s : kSlots)
        widths[s.slot] = s.width;

    *out = a;
    out->stacked = a.stacked && b.stacked;
    std::set<int> different;
    for (const auto& [slot, width] : widths)
    {
        if (slot == UCR_SLOT_EMISSION_LUMINANCE || slot == UCR_SLOT_EMISSION_COLOR)
            continue;
        const bool inA = counts(a, slot), inB = counts(b, slot);
        const Val va = get(a, slot, width), vb = get(b, slot, width);
        if (inA && inB && !same(va, vb))
            different.insert(slot);
        else if (inB && !inA)
            out->set(slot, vb, width);
        if (slot >= UCR_SLOT_GEOMETRY_NORMAL && inB && !inA && b.slots.count(slot) == 0)
            out->slots.erase(slot);  // the surface's own direction
    }
    const auto only = [&](std::initializer_list<int> slots) {
        return std::all_of(different.begin(), different.end(),
                           [&](int slot) { return std::find(slots.begin(), slots.end(), slot) != slots.end(); });
    };
    const auto weight = [&](const Surface& s, int slot) { return get(s, slot, 1); };
    // The base darkens under a coat by its own brightness, unless that is off.
    const bool darkens = !isAll(weight(*out, UCR_SLOT_COAT_WEIGHT), 0.0f) &&
                         !isAll(weight(*out, UCR_SLOT_COAT_DARKENING), 0.0f);
    // Colours with weights add up as their products.
    const auto products = [&](int weightSlot, int colorSlot, const Val& partA, const Val& partB) {
        const Val wa = times(weight(a, weightSlot), partA), wb = times(weight(b, weightSlot), partB);
        const Val w = blend(wa, wb, share);
        const Val ca = get(a, colorSlot, 3), cb = get(b, colorSlot, 3);
        out->set(weightSlot, w, 1);
        out->set(colorSlot, same(ca, cb) ? ca
                            : isAll(wa, 0.0f) ? cb
                            : isAll(wb, 0.0f) ? ca
                                              : over(blend(times(ca, wa), times(cb, wb), share), w),
                 3);
    };
    const Val one = Val::scalar(1.0f);
    const bool noMetal = isAll(weight(a, UCR_SLOT_BASE_METALNESS), 0.0f) &&
                         isAll(weight(b, UCR_SLOT_BASE_METALNESS), 0.0f);
    if (different.empty())
        ;
    else if (force)
        for (const int slot : different)
            out->set(slot, blend(get(a, slot, widths[slot]), get(b, slot, widths[slot]), share), widths[slot]);
    else if (darkens)
        return false;
    else if (only({UCR_SLOT_BASE_WEIGHT, UCR_SLOT_BASE_COLOR}) &&
             (noMetal || (isAll(weight(a, UCR_SLOT_BASE_METALNESS), 1.0f) &&
                          isAll(weight(b, UCR_SLOT_BASE_METALNESS), 1.0f))))
        products(UCR_SLOT_BASE_WEIGHT, UCR_SLOT_BASE_COLOR, one, one);
    else if (noMetal && only({UCR_SLOT_BASE_WEIGHT, UCR_SLOT_BASE_COLOR, UCR_SLOT_TRANSMISSION_WEIGHT,
                              UCR_SLOT_SUBSURFACE_WEIGHT}))
    {
        // Shares of the light that enters: transmitted, scattered inside, and left to the diffuse.
        const Val ta = weight(a, UCR_SLOT_TRANSMISSION_WEIGHT), tb = weight(b, UCR_SLOT_TRANSMISSION_WEIGHT);
        const Val sa = weight(a, UCR_SLOT_SUBSURFACE_WEIGHT), sb = weight(b, UCR_SLOT_SUBSURFACE_WEIGHT);
        const Val t = blend(ta, tb, share), left = rest(t);
        const Val s = over(blend(times(rest(ta), sa), times(rest(tb), sb), share), left);
        const Val da = times(rest(ta), rest(sa)), db = times(rest(tb), rest(sb));
        const Val d = blend(da, db, share);
        products(UCR_SLOT_BASE_WEIGHT, UCR_SLOT_BASE_COLOR, da, db);
        out->set(UCR_SLOT_BASE_WEIGHT, over(weight(*out, UCR_SLOT_BASE_WEIGHT), d), 1);
        out->set(UCR_SLOT_TRANSMISSION_WEIGHT, t, 1);
        out->set(UCR_SLOT_SUBSURFACE_WEIGHT, unit(s), 1);
    }
    else if (only({UCR_SLOT_BASE_METALNESS}) || only({UCR_SLOT_THIN_FILM_WEIGHT}))
        out->set(*different.begin(),
                 blend(weight(a, *different.begin()), weight(b, *different.begin()), share), 1);
    else if ((only({UCR_SLOT_COAT_WEIGHT}) || only({UCR_SLOT_FUZZ_WEIGHT})) &&
             (isAll(weight(a, *different.begin()), 0.0f) || isAll(weight(b, *different.begin()), 0.0f)))
        out->set(*different.begin(),
                 blend(weight(a, *different.begin()), weight(b, *different.begin()), share), 1);
    else if (noMetal && only({UCR_SLOT_SPECULAR_COLOR}) &&
             isAll(weight(*out, UCR_SLOT_BASE_WEIGHT), 0.0f) && isAll(weight(*out, UCR_SLOT_TRANSMISSION_WEIGHT), 0.0f) &&
             isAll(weight(*out, UCR_SLOT_SUBSURFACE_WEIGHT), 0.0f))
        out->set(UCR_SLOT_SPECULAR_COLOR, blend(get(a, UCR_SLOT_SPECULAR_COLOR, 3), get(b, UCR_SLOT_SPECULAR_COLOR, 3), share), 3);
    else
        return false;
    products(UCR_SLOT_EMISSION_LUMINANCE, UCR_SLOT_EMISSION_COLOR, one, one);
    return true;
}

// A surface that scatters and emits by as much, where its inputs can say so.
bool Compilation::scale(Surface* s, const Val& by)
{
    if (s->hair)
        return false;
    const auto none = [&](int slot) { return isAll(get(*s, slot, 1), 0.0f); };
    if (!none(UCR_SLOT_COAT_WEIGHT) || !none(UCR_SLOT_FUZZ_WEIGHT) || !none(UCR_SLOT_TRANSMISSION_WEIGHT) ||
        !none(UCR_SLOT_SUBSURFACE_WEIGHT))
        return false;
    if (isAll(get(*s, UCR_SLOT_BASE_METALNESS, 1), 1.0f))
    {
        if (!by.isConst || by.c[0] > 1.0f)
            return false;
        s->set(UCR_SLOT_SPECULAR_WEIGHT, times(get(*s, UCR_SLOT_SPECULAR_WEIGHT, 1), by), 1);
    }
    else if (!none(UCR_SLOT_BASE_METALNESS))
        return false;
    else if (none(UCR_SLOT_BASE_WEIGHT))
        s->set(UCR_SLOT_SPECULAR_COLOR, times(get(*s, UCR_SLOT_SPECULAR_COLOR, 3), by), 3);
    else if (none(UCR_SLOT_SPECULAR_WEIGHT))
    {
        // The product of the weight and the colour counts; the weight goes up to 1.
        const Val weight = get(*s, UCR_SLOT_BASE_WEIGHT, 1);
        const float whole = by.isConst && weight.isConst ? by.c[0] * weight.c[0] : 0.0f;
        const float some = std::min(whole, 1.0f);
        if (some > 0.0f)
        {
            s->set(UCR_SLOT_BASE_WEIGHT, Val::scalar(some), 1);
            s->set(UCR_SLOT_BASE_COLOR, times(get(*s, UCR_SLOT_BASE_COLOR, 3), Val::scalar(whole / some)), 3);
        }
        else
            s->set(UCR_SLOT_BASE_COLOR, times(get(*s, UCR_SLOT_BASE_COLOR, 3), by), 3);
    }
    else
        return false;
    s->set(UCR_SLOT_EMISSION_LUMINANCE, times(get(*s, UCR_SLOT_EMISSION_LUMINANCE, 1), by), 1);
    return true;
}

namespace {

// One that reflects nothing.
template <typename Surface>
Surface blackSurface()
{
    Surface s;
    s.stacked = true;
    for (const int slot : {UCR_SLOT_BASE_WEIGHT, UCR_SLOT_SPECULAR_WEIGHT, UCR_SLOT_SPECULAR_ROUGHNESS,
                           UCR_SLOT_COAT_DARKENING})
        s.set(slot, Val::scalar(0.0f), 1);
    return s;
}

}  // namespace

// ND_surface: a BSDF, what it emits, and its opacity.
bool Compilation::surfaceClosure(const NetworkNode& surface, const InputFn& in, Mix* out)
{
    std::vector<Term> terms;
    const bool ok = bsdf(upstream(surface, "bsdf"), &terms);
    Medium edf;
    edf.first = constant(3, {0.0f});
    if (const std::string from = upstream(surface, "edf"); !from.empty() && !medium(from, &edf))
        edf.first = constant(3, {0.0f});  // it has said so, and the surface reflects what it does all the same
    const bool glows = !isAll(edf.first, 0.0f);
    const Surface black = blackSurface<Surface>();

    std::vector<Part> parts;
    for (const Term& t : terms)
        if (!t.stack.empty())
            place(t.stack, t.weight, &parts);
        else if (glows && t.weight.constant > 0.0f)
        {
            // Where there is no BSDF it glows as well.
            parts.push_back({t.weight, black, Val::scalar(1.0f)});
        }
    if (parts.empty())
        parts.push_back({Weight(), black, Val::scalar(1.0f)});
    std::vector<Weight> weights;
    for (const Part& p : parts)
        weights.push_back(p.weight);
    const Weight all = glows ? total(weights) : Weight();
    const Val opacity = unit(in("opacity")), thinWalled = in("thin_walled");
    for (Part& p : parts)
    {
        if (glows)
        {
            // Each part glows, by as much less as there is more than one of them.
            p.surface.set(UCR_SLOT_EMISSION_LUMINANCE, Val::scalar(1.0f), 1);
            p.surface.set(UCR_SLOT_EMISSION_COLOR, over(edf.first, value(all)), 3);
        }
        if (!p.surface.slots.count(UCR_SLOT_GEOMETRY_THIN_WALLED))
            p.surface.set(UCR_SLOT_GEOMETRY_THIN_WALLED, thinWalled, 1);
        p.opacity = opacity;
        out->parts.push_back(p);
    }
    out->cover.push_back({Weight(), opacity});
    return ok;
}

void Compilation::store(int slot, const Val& value, int width)
{
    if (value.valid && !value.isString)
        _current->set(slot, value.width == 1 && width > 1 ? broadcast(value, width) : resize(value, width), width);
}

// 1 where a ray meets the side the geometric normal points to, else 0. The surface's normal in world space
// faces the viewer, that in object space is the mesh's.
Val Compilation::facing()
{
    const uint32_t toWorld = UCR_TRANSFORM_NORMAL | (UCR_SPACE_OBJECT << 4) | (UCR_SPACE_WORLD << 8);
    const Val own = emit(UCR_OP_TRANSFORM, 3, {emit(UCR_OP_NORMAL, 3, {}, UCR_SPACE_OBJECT)}, toWorld);
    const Val along = emit(UCR_OP_DOT, 3, {emit(UCR_OP_NORMAL, 3, {}, UCR_SPACE_WORLD), own});
    return emit(UCR_OP_SELECT_GT, 1, {along, Val::scalar(0.0f), Val::scalar(1.0f), Val::scalar(0.0f)});
}

// amount * fg + (1 - amount) * bg, of what they reflect, emit and let through.
void Compilation::combine(const Mix& fg, const Mix& bg, const Val& amount, Mix* out)
{
    *out = Mix();
    for (const bool left : {false, true})
    {
        const Mix& from = left ? bg : fg;
        for (Part p : from.parts)
        {
            p.weight = weighted(p.weight, amount, left);
            p.opacity = unit(p.opacity);
            out->parts.push_back(p);
        }
        for (const auto& [weight, opacity] : from.cover)
            out->cover.push_back({weighted(weight, amount, left), unit(opacity)});
    }
}

// A surface shader. False where part of it is of a kind the compiler does not know.
bool Compilation::surface(const std::string& nodeName, Mix* out)
{
    *out = Mix();
    const auto single = [&](const Surface& s, const Val& opacity) {
        out->parts.push_back({Weight(), s, opacity});
        out->cover.push_back({Weight(), opacity});
    };
    const auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end() || _depth > 128)
    {
        single(blackSurface<Surface>(), Val::scalar(1.0f));  // MaterialX's shader where there is none
        return nodeName.empty();
    }
    const NetworkNode& node = found->second;
    const mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
    if (!def)
    {
        warn("unknown surface " + node.nodeDef);
        single(Surface(), Val::scalar(1.0f));
        return false;
    }
    const std::string cat = def->getNodeString();
    const InputFn in = inputsOf(node, def);
    if (cat == "surface")
        return surfaceClosure(node, in, out);
    if (cat == "mix")
    {
        const Val amount = unit(in("mix"));
        Mix fg, bg;
        ++_depth;
        const bool known = (isAll(amount, 0.0f) || surface(upstream(node, "fg"), &fg)) &
                           (isAll(amount, 1.0f) || surface(upstream(node, "bg"), &bg));
        --_depth;
        combine(fg, bg, amount, out);
        return known;
    }
    if (cat == "surfacematerial")
    {
        // The other side has a surface of its own, but where that is one without anything in it.
        const auto back = _network.nodes.find(upstream(node, "backsurfaceshader"));
        const bool twoSides = back != _network.nodes.end() &&
                              (back->second.nodeDef != "ND_surface" || !upstream(back->second, "bsdf").empty() ||
                               !upstream(back->second, "edf").empty());
        ++_depth;
        bool known = true;
        if (!twoSides)
            known = surface(upstream(node, "surfaceshader"), out);
        else
        {
            Mix sides[2];
            known = surface(upstream(node, "surfaceshader"), &sides[0]);
            known = surface(back->first, &sides[1]) && known;
            combine(sides[0], sides[1], facing(), out);
        }
        --_depth;
        return known;
    }

    Surface s;
    _current = &s;
    const auto connected = [&node](const std::string& name) { return !upstream(node, name.c_str()).empty(); };
    bool known = true;
    if (cat == "open_pbr_surface")
        surfaceOpenPbr(in, connected);
    else if (cat == "UsdPreviewSurface")
        surfaceUsdPreview(node, in, connected);
    else if (cat == "gltf_pbr")
        surfaceGltfPbr(in, connected);
    else if (cat == "disney_principled")
        surfaceDisneyPrincipled(in);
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
        if (const mx::ConstNodeDefPtr translation = _library->getNodeDef("ND_standard_surface_to_open_pbr_surface"))
        {
            // Under a coat, the colours of what is diffuse get as much deeper.
            const Val metalness = unit(in("metalness")), coated = unit(in("coat"));
            const Val deeper = times(times(coated, in("coat_affect_color")), rest(metalness));
            const InputFn seen = [&](const std::string& name) {
                const Val v = in(name);
                if ((name != "base_color" && name != "subsurface_color") || isAll(deeper, 0.0f))
                    return v;
                return emit(UCR_OP_POW, 3, {emit(UCR_OP_MAX, 3, {v, constant(3, {0.0f})}),
                                            broadcast(plus(deeper, Val::scalar(1.0f)), 3)});
            };
            for (const SlotInfo& slot : kSlots)
                if (translation->getActiveOutput(std::string(slot.name) + "_out"))
                    store(slot.slot, nodeOutput(translation, std::string(slot.name) + "_out", seen, nodeName + "/translation"),
                          slot.width);
            geometryDirections(in, connected, "normal", "tangent", "coat_normal");
            const auto turned = [&](const char* rotation, const char* anisotropy, const char* normal, int slot) {
                const Val turns = in(rotation);
                if (isAll(turns, 0.0f) || isAll(in(anisotropy), 0.0f))
                    return;
                const Val axis = connected(normal) ? resize(in(normal), 3) : geomProp("Nworld", 3);
                const Val along = connected("tangent") ? resize(in("tangent"), 3) : geomProp("Tworld", 3);
                store(slot, emit(UCR_OP_NORMALIZE, 3, {rotateAroundAxis(along, axis, times(turns, Val::scalar(-2.0f * UCR_MAT_PI)))}), 3);
            };
            turned("specular_rotation", "specular_anisotropy", "normal", UCR_SLOT_GEOMETRY_TANGENT);
            turned("coat_rotation", "coat_anisotropy", "coat_normal", UCR_SLOT_GEOMETRY_COAT_TANGENT);
        }
        else
        {
            warn("ND_standard_surface_to_open_pbr_surface is missing from the libraries");
            known = false;
        }
    }
    else
    {
        warn("unsupported surface " + cat);
        known = false;
    }
    _current = nullptr;
    const Val opacity = get(s, UCR_SLOT_GEOMETRY_OPACITY, 1);
    s.slots.erase(UCR_SLOT_GEOMETRY_OPACITY);
    if (cat == "standard_surface" && !isAll(in("transmission_extra_roughness"), 0.0f) &&
        !isAll(get(s, UCR_SLOT_TRANSMISSION_WEIGHT, 1), 0.0f) && !isAll(get(s, UCR_SLOT_BASE_METALNESS, 1), 1.0f))
    {
        // What transmits is a surface of its own, with its reflection on it as a coat. Under a coat there is
        // no place for that, and it reflects as roughly as it transmits.
        const Val share = times(unit(get(s, UCR_SLOT_TRANSMISSION_WEIGHT, 1)), rest(unit(get(s, UCR_SLOT_BASE_METALNESS, 1))));
        Part solid, clear;
        solid.surface = clear.surface = s;
        solid.opacity = clear.opacity = opacity;
        solid.weight = weighted(Weight(), share, true);
        clear.weight = weighted(Weight(), share, false);
        solid.surface.set(UCR_SLOT_TRANSMISSION_WEIGHT, Val::scalar(0.0f), 1);
        Surface& c = clear.surface;
        const Val rough = get(s, UCR_SLOT_SPECULAR_ROUGHNESS, 1);
        if (isAll(get(s, UCR_SLOT_COAT_WEIGHT, 1), 0.0f) && isAll(get(s, UCR_SLOT_SPECULAR_COLOR, 3), 1.0f))
        {
            c.set(UCR_SLOT_COAT_WEIGHT, get(s, UCR_SLOT_SPECULAR_WEIGHT, 1), 1);
            c.set(UCR_SLOT_COAT_COLOR, constant(3, {1.0f}), 3);
            c.set(UCR_SLOT_COAT_ROUGHNESS, rough, 1);
            c.set(UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY, get(s, UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY, 1), 1);
            c.set(UCR_SLOT_COAT_IOR, get(s, UCR_SLOT_SPECULAR_IOR, 1), 1);
            c.set(UCR_SLOT_COAT_DARKENING, Val::scalar(0.0f), 1);
            for (const auto& [from, to] : {std::pair(UCR_SLOT_GEOMETRY_NORMAL, UCR_SLOT_GEOMETRY_COAT_NORMAL),
                                           std::pair(UCR_SLOT_GEOMETRY_TANGENT, UCR_SLOT_GEOMETRY_COAT_TANGENT)})
                if (s.slots.count(from) != 0)
                    c.set(to, s.slots.at(from).first, 3);
            c.set(UCR_SLOT_SPECULAR_COLOR, constant(3, {0.0f}), 3);
        }
        c.set(UCR_SLOT_BASE_METALNESS, Val::scalar(0.0f), 1);
        c.set(UCR_SLOT_TRANSMISSION_WEIGHT, Val::scalar(1.0f), 1);
        c.set(UCR_SLOT_SPECULAR_WEIGHT, Val::scalar(1.0f), 1);
        c.set(UCR_SLOT_SPECULAR_ROUGHNESS, unit(plus(rough, in("transmission_extra_roughness"))), 1);
        out->parts = {solid, clear};
        out->cover.push_back({Weight(), opacity});
        return known;
    }
    single(s, opacity);
    return known;
}

// The emission of a surface that is a light as well: the light's radiance in the colour the surface
// emits, which is what UsdLux's materialGlowTintsLight asks for, or beside what it emits. A surface
// that emits nothing has the light's alone. less: what the parts' weights lack of the surface's opacity.
void Compilation::lightEmission(Mix* mix, const Val& less)
{
    if (_network.light == NetworkDesc::Light::None)
        return;
    const float* radiance = _network.lightRadiance;
    const float most = std::max({radiance[0], radiance[1], radiance[2], 0.0f});
    const auto glows = [&](const Part& p) {
        return !isAll(get(p.surface, UCR_SLOT_EMISSION_LUMINANCE, 1), 0.0f) &&
               !isAll(get(p.surface, UCR_SLOT_EMISSION_COLOR, 3), 0.0f);
    };
    const bool some = std::any_of(mix->parts.begin(), mix->parts.end(), glows);
    for (Part& p : mix->parts)
    {
        const Val luminance = get(p.surface, UCR_SLOT_EMISSION_LUMINANCE, 1);
        const Val color = get(p.surface, UCR_SLOT_EMISSION_COLOR, 3);
        Val outLuminance = times(Val::scalar(most), less), outColor = color;
        if (some && _network.light == NetworkDesc::Light::Add)
        {
            outColor = plus(times(color, luminance),
                            times(constant(3, {radiance[0], radiance[1], radiance[2]}), less));
            outLuminance = Val::scalar(1.0f);
        }
        else if (most > 0.0f)
        {
            const Val hue = constant(3, {radiance[0] / most, radiance[1] / most, radiance[2] / most});
            outColor = some ? times(color, hue) : hue;
            if (some)
                outLuminance = Val::scalar(glows(p) ? most : 0.0f);
        }
        p.surface.set(UCR_SLOT_EMISSION_LUMINANCE, outLuminance, 1);
        p.surface.set(UCR_SLOT_EMISSION_COLOR, outColor, 3);
    }
}

// OpenPBR's base is seen from inside its coat, so that a base whose index is the coat's reflects nothing and
// one without an interface reflects what goes from the coat to air. MaterialX's layers know nothing of each
// other: the base's index becomes one against the coat, as OpenPBR mixes that by the coat's weight.
void Compilation::immerse(Surface* s)
{
    if (!s->stacked || s->hair || isAll(get(*s, UCR_SLOT_COAT_WEIGHT, 1), 0.0f) ||
        !isAll(get(*s, UCR_SLOT_TRANSMISSION_WEIGHT, 1), 0.0f))
        return;  // the index bends what is transmitted as well
    const Val coat = blend(Val::scalar(1.0f), get(*s, UCR_SLOT_COAT_IOR, 1), get(*s, UCR_SLOT_COAT_WEIGHT, 1));
    if (isAll(get(*s, UCR_SLOT_SPECULAR_WEIGHT, 1), 0.0f))
    {
        s->set(UCR_SLOT_SPECULAR_WEIGHT, Val::scalar(1.0f), 1);
        s->set(UCR_SLOT_SPECULAR_IOR, coat, 1);
    }
    else
        s->set(UCR_SLOT_SPECULAR_IOR, times(get(*s, UCR_SLOT_SPECULAR_IOR, 1), coat), 1);
}

// Writes what a surface shader comes to: one surface where that will do, else a composite of several.
void Compilation::finish(Mix* mix)
{
    std::vector<Weight> covers;
    for (const auto& [weight, opacity] : mix->cover)
        covers.push_back(weighted(weight, opacity, false));
    const Weight cover = total(covers);
    std::vector<Part> parts;
    for (Part& p : mix->parts)
    {
        p.weight = weighted(p.weight, p.opacity, false);
        if (p.weight.constant != 0.0f)
            parts.push_back(p);
    }
    for (int i = 0; i < int(parts.size()); ++i)
        for (int k = i + 1; k < int(parts.size()); ++k)
        {
            Part& a = parts[size_t(i)];
            const Part& b = parts[size_t(k)];
            Val share;
            const Weight both = sum(a.weight, b.weight, &share);
            Surface merged;
            if (!merge(a.surface, b.surface, share, false, &merged))
                continue;
            a.weight = both;
            a.surface = merged;
            parts.erase(parts.begin() + k);
            i = -1;  // and from the start: it may now be one with what it was not before
            break;
        }
    while (parts.size() > UCR_COMPOSITE_MAX)
    {
        warn("a surface of more than " + std::to_string(UCR_COMPOSITE_MAX) + " parts: some are averaged");
        size_t k = parts.size() - 1;
        while (k > 1 && parts[k].surface.hair)
            --k;
        size_t i = k - 1;
        while (i > 0 && parts[i].surface.hair)
            --i;
        Val share;
        Surface merged;
        const Weight both = sum(parts[i].weight, parts[k].weight, &share);
        if (merge(parts[i].surface, parts[k].surface, share, true, &merged))
        {
            parts[i].weight = both;
            parts[i].surface = merged;
        }
        parts.erase(parts.begin() + long(k));
    }
    if (parts.empty())  // it scatters nothing, or is not there
        parts.push_back({cover, mix->parts.empty() ? blackSurface<Surface>() : mix->parts[0].surface, Val::scalar(1.0f)});
    for (Part& p : parts)
        immerse(&p.surface);
    mix->parts = parts;

    std::vector<Weight> weights;
    for (const Part& p : parts)
        weights.push_back(p.weight);
    lightEmission(mix, ratio(cover, total(weights)));
    Part& first = mix->parts[0];
    if (mix->parts.size() == 1 &&
        (first.weight == cover || cover.constant == 0.0f || scale(&first.surface, ratio(first.weight, cover))))
    {
        first.surface.set(UCR_SLOT_GEOMETRY_OPACITY, value(cover), 1);
        write(first.surface, _result);
        describe(_result);
        return;
    }

    Surface composite;
    composite.base = Surface::Base::Nothing;
    composite.set(UCR_SLOT_GEOMETRY_OPACITY, value(cover), 1);
    Val emission = constant(3, {0.0f});
    uint32_t insides = 0u;
    for (size_t i = 0; i < mix->parts.size(); ++i)
    {
        const Part& p = mix->parts[i];
        const Val weight = value(p.weight);
        composite.set(UCR_COMPOSITE_SLOT_WEIGHTS + int(i), weight, 1);
        emission = plus(emission, times(times(get(p.surface, UCR_SLOT_EMISSION_COLOR, 3),
                                              get(p.surface, UCR_SLOT_EMISSION_LUMINANCE, 1)), weight));
        CompiledMaterial child;
        write(p.surface, &child);
        child.slots[UCR_SLOT_GEOMETRY_OPACITY] = 1.0f;
        describe(&child);
        const bool translucent = ((child.flags >> UCR_MATERIAL_FEATURE_SHIFT) & UCR_FEATURE_TRANSLUCENCY) != 0u;
        if (translucent && !isAll(get(p.surface, UCR_SLOT_GEOMETRY_THIN_WALLED, 1), 1.0f))
            insides |= 1u << i;
        _result->children.push_back(child);
    }
    emission = over(emission, value(cover));
    composite.set(UCR_COMPOSITE_SLOT_COUNT, Val::scalar(float(mix->parts.size())), 1);
    composite.set(UCR_COMPOSITE_SLOT_INSIDES, Val::scalar(float(insides)), 1);
    if (emission.isConst)
    {
        composite.set(UCR_SLOT_EMISSION_LUMINANCE, Val::scalar(1.0f), 1);
        composite.set(UCR_SLOT_EMISSION_COLOR, emission, 3);
    }
    write(composite, _result);
    _result->flags |= UCR_MATERIAL_COMPOSITE;
    describe(_result);
    if (!emission.isConst)
        _result->flags |= UCR_MATERIAL_EMISSIVE | UCR_MATERIAL_VARYING_EMISSION;
    // What matters to light sampling is whether one of them has it.
    for (const CompiledMaterial& child : _result->children)
        _result->flags |= child.flags & (UCR_FEATURE_MATERIAL_ALL << UCR_MATERIAL_FEATURE_SHIFT);
}

// Writes a surface as a material of its own: what is constant into its slots, and for the rest a program of
// the instructions that it takes, each value stored as soon as it is there.
void Compilation::write(const Surface& s, CompiledMaterial* out)
{
    std::fill(out->slots, out->slots + UCR_SLOT_STORAGE, 0.0f);
    if (s.base == Surface::Base::Defaults)
        defaultSlots(out->slots);
    out->flags = s.hair ? UCR_MATERIAL_HAIR : s.retro ? UCR_MATERIAL_RETROREFLECTIVE : 0u;
    std::multimap<int, VInstr> stores;  // by the register they store
    for (const auto& [slot, stored] : s.slots)
    {
        const auto& [value, width] = stored;
        const Val v = value.width == 1 && width > 1 ? broadcast(value, width) : resize(value, width);
        if (v.isConst)
        {
            std::copy(v.c, v.c + width, out->slots + slot);
            continue;
        }
        VInstr in;
        in.instr.op = encodeOp(UCR_OP_STORE, width);
        in.instr.imm = uint32_t(slot);
        in.args[0] = v.vreg;
        stores.emplace(v.vreg, in);
    }

    std::vector<bool> read(size_t(_nextVreg), false);
    for (const auto& [vreg, in] : stores)
        read[size_t(vreg)] = true;
    std::vector<VInstr> code;
    for (auto in = _code.rbegin(); in != _code.rend(); ++in)
    {
        if (!read[size_t(in->dst)])
            continue;
        const auto [first, last] = stores.equal_range(in->dst);
        for (auto store = first; store != last; ++store)
            code.push_back(store->second);
        code.push_back(*in);
        for (const int a : in->args)
            if (a >= 0)
                read[size_t(a)] = true;
    }
    std::reverse(code.begin(), code.end());

    // Linear scan over the straight-line program: a register is free after its last read.
    std::vector<int> lastUse(size_t(_nextVreg), -1);
    for (size_t i = 0; i < code.size(); ++i)
        for (const int a : code[i].args)
            if (a >= 0)
                lastUse[size_t(a)] = int(i);
    std::vector<int> physical(size_t(_nextVreg), -1);
    std::vector<int> freeList;
    for (int r = UCR_MAT_MAX_REGISTERS - 1; r >= 0; --r)
        freeList.push_back(r);
    for (size_t i = 0; i < code.size(); ++i)
    {
        const VInstr& v = code[i];
        UcrInstr in = v.instr;
        // Address modes and other small operands already sit in the argument bytes.
        for (int k = 0; k < 4; ++k)
            if (v.args[k] >= 0)
            {
                in.args &= ~(0xffu << (8 * k));
                in.args |= uint32_t(physical[size_t(v.args[k])]) << (8 * k);
            }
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
            if (freeList.empty())
            {
                warn("program needs more than " + std::to_string(UCR_MAT_MAX_REGISTERS) +
                     " registers; varying inputs dropped");
                out->code.clear();
                out->constants.clear();
                return;
            }
            physical[size_t(v.dst)] = freeList.back();
            in.dst = uint32_t(freeList.back());
            freeList.pop_back();
        }
        if ((in.op & 0xffffu) == UCR_OP_CONST)
        {
            const auto from = _constants.begin() + long(in.imm);
            in.imm = uint32_t(out->constants.size());
            out->constants.insert(out->constants.end(), from, from + long((in.op >> 16) & 0xfu));
        }
        out->code.push_back(in);
    }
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
            return v.valid ? (v.isString ? v : resize(v, width ? width : v.width)) : inputDefault(def, name);
        }
        if (i->second.value.kind == ParamValue::Kind::String)
            return Val::string(i->second.value.string, i->second.value.colorSpace);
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

bool Compilation::displacement(const std::string& nodeName, Val* offset)
{
    *offset = Val::scalar(0.0f);
    const auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end())
        return nodeName.empty();  // nothing connected moves nothing
    const mx::ConstNodeDefPtr def = _library->getNodeDef(found->second.nodeDef);
    if (!def)
    {
        warn("unknown displacement " + found->second.nodeDef);
        return false;
    }
    const std::string cat = def->getNodeString();
    const InputFn in = inputsOf(found->second, def);
    if (cat == "displacement" || cat == "UsdPreviewSurface")
    {
        *offset = in("displacement");
        if (cat == "displacement")
            *offset = emit(UCR_OP_MUL, offset->width, {*offset, broadcast(in("scale"), offset->width)});
        return true;
    }
    if (cat != "mix" || ++_depth > 128)
    {
        warn("unsupported displacement " + cat);
        return false;
    }
    Val fg, bg;
    const bool known = displacement(upstream(found->second, "fg"), &fg) &&
                       displacement(upstream(found->second, "bg"), &bg);
    --_depth;
    if (fg.width != bg.width)
        for (Val* v : {&fg, &bg})
            if (v->width == 1)  // along the normal
                *v = emit(UCR_OP_COMBINE, 3, {Val::scalar(0.0f), Val::scalar(0.0f), *v});
    *offset = emit(UCR_OP_MIX, fg.width, {bg, fg, broadcast(in("mix"), fg.width)});
    return known;
}

bool Compilation::runDisplacement()
{
    Val amount;
    if (_network.displacementNode.empty() || !displacement(_network.displacementNode, &amount))
        return false;
    Surface moved;
    moved.base = Surface::Base::Nothing;
    _current = &moved;
    if (amount.width == 1)
        store(2, amount, 1);  // along the normal
    else
        store(0, amount, 3);
    write(moved, _result);
    return !_result->code.empty() || _result->slots[0] != 0.0f || _result->slots[1] != 0.0f ||
           _result->slots[2] != 0.0f;
}

Compilation::Medium Compilation::scaleMedium(const Medium& m, const Val& by)
{
    const Val w = broadcast(by, 3);
    return {emit(UCR_OP_MUL, 3, {m.first, w}), emit(UCR_OP_MUL, 3, {m.second, w}), m.anisotropy};
}

Compilation::Medium Compilation::addMedia(const Medium& a, const Medium& b)
{
    // One phase function stands for both: each as much as it scatters.
    const Val third = constant(3, {1.0f / 3.0f});
    const Val wa = emit(UCR_OP_DOT, 3, {a.second, third}), wb = emit(UCR_OP_DOT, 3, {b.second, third});
    const Val sum = emit(UCR_OP_MAX, 1, {emit(UCR_OP_ADD, 1, {wa, wb}), Val::scalar(1e-20f)});
    return {emit(UCR_OP_ADD, 3, {a.first, b.first}), emit(UCR_OP_ADD, 3, {a.second, b.second}),
            emit(UCR_OP_DIV, 1, {emit(UCR_OP_ADD, 1, {emit(UCR_OP_MUL, 1, {a.anisotropy, wa}),
                                                      emit(UCR_OP_MUL, 1, {b.anisotropy, wb})}), sum})};
}

Compilation::Medium Compilation::mixMedia(const Medium& fg, const Medium& bg, const Val& mix)
{
    return addMedia(scaleMedium(fg, mix), scaleMedium(bg, emit(UCR_OP_SUB, 1, {Val::scalar(1.0f), mix})));
}

// The cosine of the angle between a normal and the way to the viewer: the surface's own where it is not valid.
Val Compilation::towardsViewer(const Val& normal)
{
    const Val n = normal.valid ? normal : emit(UCR_OP_NORMAL, 3, {}, UCR_SPACE_WORLD);
    return times(emit(UCR_OP_DOT, 3, {n, emit(UCR_OP_VIEWDIRECTION, 3, {}, UCR_SPACE_WORLD)}), Val::scalar(-1.0f));
}

// conical_edf: all of the light in the inner cone, none out of the outer one, and a smooth step of the cosine
// between them. The angles are those of whole cones, as MDL's spot_edf has them, which MaterialX's own
// implementation is; an outer cone that is no wider has no step.
Val Compilation::cone(const NetworkNode& node, const InputFn& in)
{
    const auto edge = [&](const Val& degrees) {
        const Val half = emit(UCR_OP_CLAMP, 1, {times(degrees, Val::scalar(0.5f)), Val::scalar(0.0f), Val::scalar(90.0f)});
        return emit(UCR_OP_COS, 1, {times(half, Val::scalar(UCR_MAT_PI / 180.0f))});
    };
    const Val along = towardsViewer(upstream(node, "normal").empty() ? Val() : resize(in("normal"), 3));
    const Val inner = edge(in("inner_angle")), outer = edge(in("outer_angle"));
    const Val one = Val::scalar(1.0f), none = Val::scalar(0.0f);
    const Val inside = emit(UCR_OP_SELECT_GE, 1, {along, inner, one, none});
    return emit(UCR_OP_SELECT_GT, 1, {inner, outer, emit(UCR_OP_SMOOTHSTEP, 1, {along, outer, inner}), inside});
}

// measured_edf: as much light in all as a uniform_edf of the colour, spread as the profile's candela are: 0
// degrees along the normal and the horizontal angles from the tangent. The texture of a profile
// (hydra/textureLoader.h) has them over what a uniform one would have.
Val Compilation::profile(const NetworkNode& node, const InputFn& in)
{
    const Val file = in("file");
    if (file.str.empty())
    {
        warn("measured_edf without a file");
        return Val::scalar(0.0f);
    }
    const Val along = towardsViewer(upstream(node, "normal").empty() ? Val() : resize(in("normal"), 3));
    const Val way = emit(UCR_OP_VIEWDIRECTION, 3, {}, UCR_SPACE_WORLD);
    const auto against = [&](const Val& axis) { return times(emit(UCR_OP_DOT, 3, {axis, way}), Val::scalar(-1.0f)); };
    const Val x = against(geomProp("Tworld", 3)), y = against(geomProp("Bworld", 3));
    const Val turn = times(emit(UCR_OP_ATAN2, 1, {y, x}), Val::scalar(0.5f / UCR_MAT_PI));
    const Val down = times(emit(UCR_OP_ACOS, 1, {unit(along)}), Val::scalar(2.0f / UCR_MAT_PI));
    // The texture's finest level: a footprint on the surface says nothing of one in angles.
    const Val candela = emit(UCR_OP_IMAGE, 4, {emit(UCR_OP_COMBINE, 2, {turn, down}), constant(4, {0.0f})},
                             _resources.textureId(file.str, ""), UCR_ADDRESS_CLAMP << 24, 0x80u << 20);
    const Val radiance = over(emit(UCR_OP_EXTRACT, 1, {candela}, 0), emit(UCR_OP_MAX, 1, {along, Val::scalar(0.01f)}));
    return emit(UCR_OP_SELECT_GT, 1, {along, Val::scalar(0.0f), radiance, Val::scalar(0.0f)});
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
        else if (cat == "uniform_edf" || cat == "conical_edf" || cat == "measured_edf")
        {
            result->first = in("color");
            if (cat == "conical_edf" && !_ofVolume)
                result->first = times(result->first, cone(node, in));
            else if (cat == "measured_edf" && !_ofVolume)
                result->first = times(result->first, profile(node, in));
        }
        else if (cat == "generalized_schlick_edf")
        {
            *result = operand("base");
            if (!_ofVolume)
            {
                const Val x = unit(rest(emit(UCR_OP_ABS, 1, {towardsViewer(Val())})));
                const Val curve = emit(UCR_OP_POW, 1, {x, in("exponent")});
                *result = scaleMedium(*result, blend(resize(in("color0"), 3), resize(in("color90"), 3), curve));
            }
        }
        else if (cat == "add")
        {
            const Medium a = operand("in1"), b = operand("in2");
            *result = addMedia(a, b);
        }
        else if (cat == "mix")
        {
            const Medium fg = operand("fg"), bg = operand("bg");
            *result = mixMedia(fg, bg, in("mix"));
        }
        else if (cat == "multiply")
            *result = scaleMedium(operand("in1"), in("in2"));
        else
            known = false;
    }
    if (!known)
        warn("unsupported medium " + node.nodeDef);
    --_depth;
    return known;
}

bool Compilation::volume(const std::string& nodeName, Medium* vdf, Medium* edf)
{
    vdf->first = vdf->second = edf->first = edf->second = constant(3, {0.0f});
    vdf->anisotropy = edf->anisotropy = Val::scalar(0.0f);
    const auto found = _network.nodes.find(nodeName);
    if (found == _network.nodes.end())
        return nodeName.empty();
    const NetworkNode& node = found->second;
    const mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
    const std::string cat = def ? def->getNodeString() : std::string();
    if (cat == "volume")
    {
        bool known = true;
        if (const std::string from = upstream(node, "vdf"); !from.empty())
            known = medium(from, vdf);
        if (const std::string from = upstream(node, "edf"); !from.empty())
            known = medium(from, edf) && known;
        return known;
    }
    if (cat != "mix" || ++_depth > 128)
    {
        warn("unsupported volume " + node.nodeDef);
        return false;
    }
    Medium vdfs[2], edfs[2];
    const bool fg = volume(upstream(node, "fg"), &vdfs[0], &edfs[0]);
    const bool bg = volume(upstream(node, "bg"), &vdfs[1], &edfs[1]);
    --_depth;
    const Val mix = inputsOf(node, def)("mix");
    *vdf = mixMedia(vdfs[0], vdfs[1], mix);
    *edf = mixMedia(edfs[0], edfs[1], mix);
    return fg && bg;
}

bool Compilation::runVolume()
{
    if (_network.volumeNode.empty())
        return false;
    Surface medium;
    medium.base = Surface::Base::Nothing;
    _current = &medium;
    Medium vdf, edf;
    _ofVolume = true;
    const bool known = volume(_network.volumeNode, &vdf, &edf);
    store(UCR_VOLUME_SLOT_ABSORPTION, vdf.first, 3);
    store(UCR_VOLUME_SLOT_SCATTERING, vdf.second, 3);
    store(UCR_VOLUME_SLOT_ANISOTROPY, vdf.anisotropy, 1);
    store(UCR_VOLUME_SLOT_EMISSION, edf.first, 3);
    write(medium, _result);
    return known;
}

bool Compilation::run()
{
    defaultSlots(_result->slots);
    if (_network.nodes.count(_network.surfaceNode) == 0)
        return false;
    Mix mix;
    const bool known = surface(_network.surfaceNode, &mix);
    finish(&mix);
    return known;
}

// The flags of a material, by its slots and what its program writes.
void Compilation::describe(CompiledMaterial* material) const
{
    const float opacity = material->slots[UCR_SLOT_GEOMETRY_OPACITY];
    bool varyingOpacity = false;
    for (const UcrInstr& i : material->code)
        if ((i.op & 0xffffu) == UCR_OP_STORE && i.imm == UCR_SLOT_GEOMETRY_OPACITY)
            varyingOpacity = true;
    if (opacity < 1.0f || varyingOpacity)
        material->flags |= UCR_MATERIAL_HAS_OPACITY;
    bool varyingEmission = false;
    for (const UcrInstr& i : material->code)
    {
        // A store covers slots [imm, imm + width).
        const uint32_t first = i.imm, last = i.imm + ((i.op >> 16) & 0xfu);
        const auto covers = [&](uint32_t slot, uint32_t n) { return first < slot + n && slot < last; };
        if ((i.op & 0xffffu) == UCR_OP_STORE &&
            (covers(UCR_SLOT_EMISSION_LUMINANCE, 1) || covers(UCR_SLOT_EMISSION_COLOR, 3)))
            varyingEmission = true;
    }
    const float* emissionColor = material->slots + UCR_SLOT_EMISSION_COLOR;
    if (varyingEmission)
        material->flags |= UCR_MATERIAL_EMISSIVE | UCR_MATERIAL_VARYING_EMISSION;
    else if (material->slots[UCR_SLOT_EMISSION_LUMINANCE] > 0.0f &&
             (emissionColor[0] > 0.0f || emissionColor[1] > 0.0f || emissionColor[2] > 0.0f))
        material->flags |= UCR_MATERIAL_EMISSIVE | (varyingOpacity ? UCR_MATERIAL_VARYING_EMISSION : 0u);

    // The OpenPBR features the material needs: a slot that is not zero, or that the program
    // writes.
    auto used = [material](int slot) {
        if (material->slots[slot] != 0.0f)
            return true;
        for (const UcrInstr& i : material->code)
            if ((i.op & 0xffffu) == UCR_OP_STORE && i.imm == uint32_t(slot))
                return true;
        return false;
    };
    uint32_t features = 0;
    if ((material->flags & (UCR_MATERIAL_HAIR | UCR_MATERIAL_COMPOSITE)) == 0u)
    {
        if (used(UCR_SLOT_COAT_WEIGHT) || used(UCR_SLOT_FUZZ_WEIGHT))
            features |= UCR_FEATURE_COAT_FUZZ;
        if (used(UCR_SLOT_TRANSMISSION_WEIGHT) || used(UCR_SLOT_SUBSURFACE_WEIGHT))
            features |= UCR_FEATURE_TRANSLUCENCY;
        // Without a depth, what passes through is tinted at the surface and the inside is empty.
        if (used(UCR_SLOT_SUBSURFACE_WEIGHT) ||
            (used(UCR_SLOT_TRANSMISSION_WEIGHT) && used(UCR_SLOT_TRANSMISSION_DEPTH)))
            material->flags |= UCR_MATERIAL_HAS_MEDIUM;
        if (used(UCR_SLOT_TRANSMISSION_DISPERSION_SCALE))  // also of what an opaque surface reflects
            features |= UCR_FEATURE_DISPERSION;
        if (used(UCR_SLOT_BASE_METALNESS))
            features |= UCR_FEATURE_METALLIC;
        if (used(UCR_SLOT_THIN_FILM_WEIGHT))
            material->flags |= UCR_MATERIAL_HAS_THIN_FILM;
        if (used(UCR_SLOT_GEOMETRY_THIN_WALLED))
            material->flags |= UCR_MATERIAL_THIN_WALLED;
        if (used(UCR_SLOT_COAT_WEIGHT))
            material->flags |= UCR_MATERIAL_HAS_COAT;
        if (used(UCR_SLOT_FUZZ_WEIGHT))
            material->flags |= UCR_MATERIAL_HAS_FUZZ;
    }
    material->flags |= features << UCR_MATERIAL_FEATURE_SHIFT;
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
        {UCR_OP_TANGENT, "tangent"}, {UCR_OP_BITANGENT, "bitangent"},
        {UCR_OP_VIEWDIRECTION, "viewdirection"}, {UCR_OP_PRIMVAR, "primvar"},
        {UCR_OP_TIME, "time"}, {UCR_OP_IMAGE, "image"}, {UCR_OP_NOISE, "noise"},
        {UCR_OP_FRACTAL, "fractal"}, {UCR_OP_CELLNOISE, "cellnoise"}, {UCR_OP_WORLEY, "worley"},
        {UCR_OP_BLACKBODY, "blackbody"}, {UCR_OP_FLAKE, "flake"}, {UCR_OP_TRANSFORM, "transform"}};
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
    return runOnDeepStack([&] { return compilation.run(); });
}

bool MaterialCompiler::compileDisplacement(const NetworkDesc& network, MaterialResources& resources,
                                           CompiledMaterial* result) const
{
    *result = CompiledMaterial();
    if (network.displacementNode.empty())
        return false;
    Compilation compilation(_library, network, resources, result);
    return runOnDeepStack([&] { return compilation.runDisplacement(); });
}

bool MaterialCompiler::compileVolume(const NetworkDesc& network, MaterialResources& resources,
                                     CompiledMaterial* result) const
{
    *result = CompiledMaterial();
    Compilation compilation(_library, network, resources, result);
    return runOnDeepStack([&] { return compilation.runVolume(); });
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
