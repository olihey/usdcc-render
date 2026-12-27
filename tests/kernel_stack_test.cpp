// The kernels compiled for a scene keep nothing on a thread's stack (docs/PERFORMANCE_PLAN.md, phase 5).
//
// An array that is read at a place known only at run time, a pointer to one of two arrays, or CUDA's sin of
// an angle of any size: each of them puts an array in memory, which NVRTC writes as __local_depot, and the
// images are the same. It once cost a scene with textures a third of its time. This compiles kernels as the
// OptiX device does and looks for it; that takes NVRTC and OptiX's headers, but no GPU.
//
// Usage: kernel_stack_test <the plugin's resources folder>
#include "device/optix/kernel_compiler.h"
#include "device/optix/material_programs.h"
#include "kernel/scene/scene_types.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

UcrInstr instruction(uint32_t op, uint32_t width, uint32_t dst, uint32_t a, uint32_t b, uint32_t c, uint32_t e,
                     uint32_t imm)
{
    UcrInstr in{};
    in.op = op | (width << 16);
    in.dst = dst;
    in.args = a | (b << 8) | (c << 16) | (e << 24);
    in.imm = imm;
    return in;
}

// A colour texture and a normal map with a choice in it, as MaterialX's normalmap makes one.
std::string textured()
{
    const std::vector<UcrInstr> code = {
        instruction(UCR_OP_CONST, 2, 0, 0, 0, 0, 0, 0),
        instruction(UCR_OP_PRIMVAR, 2, 1, 0, 0, 0, 0, 7),
        instruction(UCR_OP_IMAGE, 4, 2, 1, 0, 0, 0, 0),
        instruction(UCR_OP_STORE, 3, 0, 2, 0, 0, 0, UCR_SLOT_BASE_COLOR),
        instruction(UCR_OP_IMAGE, 4, 3, 1, 0, 0, 0, 1),
        instruction(UCR_OP_SELECT_EQ, 3, 4, 3, 0, 2, 3, 0),
        instruction(UCR_OP_NORMAL, 3, 5, 0, 0, 0, 0, UCR_SPACE_WORLD),
        instruction(UCR_OP_ADD, 3, 5, 5, 4, 0, 0, 0),
        instruction(UCR_OP_NORMALIZE, 3, 5, 5, 0, 0, 0, 0),
        instruction(UCR_OP_STORE, 3, 0, 5, 0, 0, 0, UCR_SLOT_GEOMETRY_NORMAL),
    };
    UcrMaterialGpu material{};
    material.codeCount = uint32_t(code.size());
    return ucr::optix::materialPrograms({material}, code, false).source();
}

// The bytes of memory each function of the PTX has, added up.
long stackOf(const std::vector<char>& ptx)
{
    const std::string text(ptx.begin(), ptx.end()), depot = "__local_depot";
    long bytes = 0;
    for (size_t at = text.find(depot); at != std::string::npos; at = text.find(depot, at + 1))
    {
        const size_t open = text.find_first_not_of("0123456789", at + depot.size());
        if (open != std::string::npos && text[open] == '[')
            bytes += std::strtol(text.c_str() + open + 1, nullptr, 10);
    }
    return bytes;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::fprintf(stderr, "usage: kernel_stack_test <the plugin's resources folder>\n");
        return 2;
    }
    ucr::optix::KernelCompiler compiler;
    std::string why;
    if (!compiler.find(argv[1], &why))
    {
        std::printf("skipped: %s\n", why.c_str());
        return 77;
    }

    // A kind each: bit 7, and the parts of OpenPBR it has.
    const uint32_t plain = 0x80u | UCR_PART_METAL, glass = 0x80u | UCR_PART_TRANSLUCENCY;
    const uint32_t coat = 0x80u | UCR_PART_COAT, prism = glass | UCR_PART_DISPERSION;
    const uint32_t local = UCR_FEATURE_LOCAL_LIGHTS | UCR_FEATURE_LIGHT_TYPE(UCR_LIGHT_RECT) |
                           UCR_FEATURE_LIGHT_TYPE(UCR_LIGHT_DISK) | UCR_FEATURE_LIGHT_TYPE(UCR_LIGHT_SPHERE) |
                           UCR_FEATURE_LIGHT_TYPE(UCR_LIGHT_CYLINDER) | UCR_FEATURE_LIGHT_SHAPING;
    const uint32_t dome = UCR_FEATURE_DOME_TEXTURE | UCR_FEATURE_LIGHT_TYPE(UCR_LIGHT_DOME);
    const struct
    {
        const char* name;
        uint64_t features;
        uint64_t kinds;
        std::string programs;
    } scenes[] = {
        {"local lights", local | UCR_FEATURE_METALLIC, plain, {}},
        {"textures and a dome",
         dome | UCR_FEATURE_METALLIC | UCR_FEATURE_TRANSLUCENCY | UCR_FEATURE_MATERIAL_CODE,
         uint64_t(glass) << 8 | plain, textured()},
        {"coat and prism",
         local | UCR_FEATURE_COAT_FUZZ | UCR_FEATURE_METALLIC | UCR_FEATURE_TRANSLUCENCY | UCR_FEATURE_DISPERSION |
             UCR_FEATURE_WAVELENGTHS | UCR_FEATURE_MEDIUM,
         uint64_t(coat) << 16 | uint64_t(prism) << 8 | plain, {}},
    };
    int failures = 0;
    for (const auto& scene : scenes)
    {
        std::vector<char> ptx;
        bool cached = false;
        if (!compiler.compile(scene.features | UCR_FEATURE_FAST_BSDF, scene.kinds, false, scene.programs, false, &ptx,
                              &cached, &why))
        {
            std::printf("FAIL %s: %s\n", scene.name, why.c_str());
            ++failures;
            continue;
        }
        const long bytes = stackOf(ptx);
        std::printf("%s %s: %ld bytes of stack\n", bytes == 0 ? "ok  " : "FAIL", scene.name, bytes);
        failures += bytes == 0 ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
