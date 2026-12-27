#include "device/optix/material_programs.h"

#include <algorithm>
#include <cstdio>
#include <map>

namespace ucr::optix {
namespace {

// What may be compiled of a scene, beyond which its other materials are interpreted: a kernel's
// compile grows with every function, 32 of them by about 5 seconds.
constexpr size_t kMaxPrograms = 128;
constexpr size_t kMaxCost = 24000;
// Up to this much, noise is part of the programs that use it, where they are part of the hit: a third
// faster with six programs. Beyond, and where the programs are called, it is called (ucr_device_noise_fn):
// with eight programs of two noises each that was a third faster, and four times as fast to compile.
constexpr size_t kInlineCost = 500;

size_t cost(const UcrMaterialGpu& material, const std::vector<UcrInstr>& code)
{
    size_t sum = 0;
    for (uint32_t i = 0; i < material.codeCount; ++i)
        switch (ucr_instr_opcode(code[material.codeOffset + i]))
        {
        case UCR_OP_NOISE: case UCR_OP_CELLNOISE: sum += 40; break;
        case UCR_OP_FRACTAL: case UCR_OP_WORLEY: case UCR_OP_FLAKE: sum += 100; break;
        case UCR_OP_IMAGE: sum += 10; break;
        default: ++sum; break;
        }
    return sum;
}

std::string body(const UcrMaterialGpu& material, const std::vector<UcrInstr>& code)
{
    std::string steps;
    uint32_t registers = 1;
    char line[160];
    for (uint32_t i = 0; i < material.codeCount; ++i)
    {
        const UcrInstr& in = code[material.codeOffset + i];
        const uint32_t op = ucr_instr_opcode(in);
        if (op != UCR_OP_STORE)
            registers = std::max(registers, in.dst + 1);
        // Which texture and which primvar are the material's own.
        const std::string imm = op == UCR_OP_IMAGE || op == UCR_OP_PRIMVAR ? "code[" + std::to_string(i) + "].imm"
                                                                           : std::to_string(in.imm) + "u";
        std::snprintf(line, sizeof(line), "    UCR_STEP(%u, %u, %u, %u, %u, %u, %u, %s, %.4ff)\n", op,
                      ucr_instr_width(in), in.dst, ucr_instr_arg(in, 0), ucr_instr_arg(in, 1), ucr_instr_arg(in, 2),
                      ucr_instr_arg(in, 3), imm.c_str(), double(ucr_instr_lod_bias(in)));
        steps += line;
    }
    return "    float r[" + std::to_string(registers) + "][4];\n" + steps;
}

}  // namespace

std::string MaterialPrograms::source() const
{
    if (bodies.empty())
        return {};
    std::string text = std::string(noiseCalled ? "#define ucr_device_noise_fn ucr_device_call_fn\n" : "") +
                       "#include \"kernel/material/material_eval.h\"\n"
                       "#define UCR_STEP(op, w, d, a, b, c, e, imm, lodBias) "
                       "ucr_material_step(op, w, d, a, b, c, e, imm, lodBias, constants, r, slots, env);\n";
    std::string cases;
    for (size_t i = 0; i < bodies.size(); ++i)
    {
        const std::string name = "ucr_scene_program_" + std::to_string(i + 1);
        text += "template <typename Env>\nucr_device_fn void " + name +
                "(const UcrInstr* code, const float* constants, float* slots, Env& env)\n{\n" + bodies[i] + "}\n";
        cases += "    case " + std::to_string(i + 1) + "u: " + name + "(code, constants, slots, env); return;\n";
    }
    text += "struct UcrScenePrograms\n{\ntemplate <typename Env>\nstatic ucr_device_fn void run(uint32_t flags, const "
            "UcrInstr* code, uint32_t, const float* constants, float* slots, Env& env)\n{\n    switch (flags >> "
            "UCR_MATERIAL_PROGRAM_SHIFT)\n    {\n" +
            cases + "    default: return;\n    }\n}\n};\n#undef UCR_STEP\n";
    text += "#define UCR_SCENE_INTERPRETER " + std::string(interpreter ? "1\n" : "0\n");
    // What the kernels leave out where no program reads a texture.
    return text + "#define UCR_SCENE_IMAGES " + (images ? "1\n" : "0\n");
}

MaterialPrograms materialPrograms(const std::vector<UcrMaterialGpu>& materials, const std::vector<UcrInstr>& code,
                                  bool called)
{
    struct Found
    {
        size_t materials = 0;
        size_t cost = 0;
    };
    std::map<std::string, Found> found;
    bool images = false;
    for (const UcrMaterialGpu& m : materials)
        if (m.codeCount > 0u)
        {
            for (uint32_t i = 0; i < m.codeCount; ++i)
                images = images || ucr_instr_opcode(code[m.codeOffset + i]) == UCR_OP_IMAGE;
            Found& f = found[body(m, code)];
            ++f.materials;
            f.cost = cost(m, code);
        }
    // Those of the most materials first, while there is room; map's order between equals.
    std::vector<std::pair<const std::string*, Found>> order;
    for (const auto& [text, f] : found)
        order.emplace_back(&text, f);
    std::stable_sort(order.begin(), order.end(),
                     [](const auto& a, const auto& b) { return a.second.materials > b.second.materials; });
    MaterialPrograms programs;
    programs.images = images;
    programs.interpreter = called;
    size_t total = 0;
    for (const auto& [text, f] : order)
        if (programs.bodies.size() < kMaxPrograms && total + f.cost <= kMaxCost)
        {
            programs.bodies.push_back(*text);
            total += f.cost;
        }
        else
            programs.interpreter = true;
    programs.noiseCalled = called || total > kInlineCost;
    std::sort(programs.bodies.begin(), programs.bodies.end());
    return programs;
}

void numberPrograms(const MaterialPrograms& programs, const std::vector<UcrInstr>& code,
                    std::vector<UcrMaterialGpu>* materials)
{
    for (UcrMaterialGpu& m : *materials)
    {
        m.flags &= (1u << UCR_MATERIAL_PROGRAM_SHIFT) - 1u;
        if (m.codeCount == 0u)
            continue;
        const std::string text = programs.bodies.empty() ? std::string() : body(m, code);
        const auto at = std::lower_bound(programs.bodies.begin(), programs.bodies.end(), text);
        if (at != programs.bodies.end() && *at == text)
            m.flags |= uint32_t(at - programs.bodies.begin() + 1) << UCR_MATERIAL_PROGRAM_SHIFT;
    }
}

bool programsCover(const MaterialPrograms& programs, const MaterialPrograms& wanted)
{
    if (programs.bodies.empty())
        return true;
    return (programs.images || !wanted.images) &&
           (programs.interpreter ||
            (!wanted.interpreter && std::includes(programs.bodies.begin(), programs.bodies.end(), wanted.bodies.begin(),
                                                  wanted.bodies.end())));
}

}  // namespace ucr::optix
