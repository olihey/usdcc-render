// The code OptiX compiles for a scene's materials (device/optix/material_programs.h): which functions a
// scene has, which of them is a material's, and which kernels do for which scene. That a function does
// what the interpreter does is material_edit_test's and parity_test's.
#include "device/optix/material_programs.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += ok ? 0 : 1;
}

UcrInstr instruction(uint32_t op, uint32_t width, uint32_t dst, uint32_t a, uint32_t b, uint32_t imm)
{
    UcrInstr in{};
    in.op = op | (width << 16);
    in.dst = dst;
    in.args = a | (b << 8);
    in.imm = imm;
    return in;
}

struct Scene
{
    std::vector<UcrMaterialGpu> materials;
    std::vector<UcrInstr> code;

    void add(const std::vector<UcrInstr>& program, uint32_t flags = 0u)
    {
        UcrMaterialGpu m{};
        m.flags = flags;
        m.codeOffset = uint32_t(code.size());
        m.codeCount = uint32_t(program.size());
        m.constOffset = uint32_t(materials.size()) * 100u;  // each its own constants
        code.insert(code.end(), program.begin(), program.end());
        materials.push_back(m);
    }
    ucr::optix::MaterialPrograms programs(bool called = false) const
    {
        return ucr::optix::materialPrograms(materials, code, called);
    }
    std::vector<uint32_t> numbers(const ucr::optix::MaterialPrograms& of)
    {
        numberPrograms(of, code, &materials);
        std::vector<uint32_t> n;
        for (const UcrMaterialGpu& m : materials)
            n.push_back(m.flags >> UCR_MATERIAL_PROGRAM_SHIFT);
        return n;
    }
};

// Reads texture id, multiplies, stores in slot.
std::vector<UcrInstr> textured(uint32_t id, uint32_t slot = 0u)
{
    return {instruction(UCR_OP_PRIMVAR, 2, 0, 0, 0, id + 7u), instruction(UCR_OP_IMAGE, 4, 1, 0, 0, id),
            instruction(UCR_OP_MUL, 3, 1, 1, 0, 0), instruction(UCR_OP_STORE, 3, 0, 1, 0, slot)};
}
// A program of its own for each n.
std::vector<UcrInstr> plain(uint32_t n)
{
    std::vector<UcrInstr> code;
    for (uint32_t bit = 0; bit < 10u; ++bit)
        code.push_back(instruction((n >> bit) & 1u ? UCR_OP_MUL : UCR_OP_ADD, 3, 1, 1, 0, 0));
    code.push_back(instruction(UCR_OP_STORE, 3, 0, 1, 0, 0));
    return code;
}

}  // namespace

int main()
{
    Scene empty;
    empty.add({});
    check(empty.programs().bodies.empty() && empty.programs().source().empty(), "no programs, no source");
    check(empty.numbers(empty.programs()) == std::vector<uint32_t>{0u}, "a material without a program has no number");

    Scene two;
    two.add(textured(3), 5u);
    two.add(textured(9));
    two.add(textured(3, 1));
    const ucr::optix::MaterialPrograms programs = two.programs();
    check(programs.bodies.size() == 2, "other textures, primvars and constants are the same function, other slots not");
    check(programs.images && !programs.interpreter, "it reads textures and interprets nothing");
    const std::vector<uint32_t> numbers = two.numbers(programs);
    check(numbers[0] == numbers[1] && numbers[0] != numbers[2] &&
              *std::min_element(numbers.begin(), numbers.end()) == 1u &&
              *std::max_element(numbers.begin(), numbers.end()) == 2u,
          "each material has its function's number");
    check((two.materials[0].flags & 0xffffu) == 5u, "a number leaves the other flags");
    check(two.numbers(programs) == numbers, "numbering again changes nothing");

    Scene turned;
    turned.add(textured(1, 1));
    turned.add(textured(2));
    check(turned.programs() == programs && turned.programs().source() == programs.source(),
          "the order of the materials makes no other kernels");

    Scene one;
    one.add(plain(0));
    Scene both = two;
    both.add(plain(0));
    check(!one.programs().images, "arithmetic reads no texture");
    check(programsCover(both.programs(), programs) && programsCover(both.programs(), one.programs()),
          "kernels with more functions do");
    check(!programsCover(programs, one.programs()) && !programsCover(one.programs(), programs),
          "kernels without a function do not");
    check(programsCover(empty.programs(), programs), "kernels that interpret everything do");
    check(programsCover(two.programs(true), one.programs(true)), "kernels with the interpreter do");
    check(!programsCover(one.programs(true), programs), "but not for textures where none was read");
    check(one.numbers(two.programs(true)) == std::vector<uint32_t>{0u}, "what has no function there is interpreted");

    Scene many;
    for (uint32_t n = 0; n < 300u; ++n)
        many.add(plain(n));
    many.add(plain(299u));
    const ucr::optix::MaterialPrograms most = many.programs();
    check(most.interpreter && most.bodies.size() < 300u && !most.bodies.empty(),
          "past the limit programs are interpreted");
    const std::vector<uint32_t> which = many.numbers(most);
    check(which[299] != 0u && which[299] == which[300], "not the one most materials have");
    check(size_t(std::count(which.begin(), which.end(), 0u)) == 300u - most.bodies.size(),
          "every other one without a function has no number");
    check(most.source().find("UCR_SCENE_INTERPRETER 1") != std::string::npos, "and the source says so");
    return failures == 0 ? 0 : 1;
}
