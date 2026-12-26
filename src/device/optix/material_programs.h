// The programs of a scene's materials (UcrInstr, kernel/material/material_types.h) as source, for the
// kernels compiled for the scene (kernel_compiler.h): a function for each, which has its instructions
// one after the other where the interpreter looks up what to do next and keeps its registers in
// memory. Each instruction is the interpreter's own code (ucr_material_step), told what it is when it
// is compiled, so there is no second meaning of one to keep in step.
//
// Programs that differ only in their constants, their textures and the primvars they read are the
// same function, which reads those from the scene's tables: a scene's materials are mostly of a few
// kinds, and an edit that turns a value needs no new kernels.
#pragma once

#include "kernel/material/material_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ucr::optix {

// The functions, each once and in an order that does not depend on that of the materials: programs
// with the same functions are of the same kernels.
struct MaterialPrograms
{
    std::vector<std::string> bodies;
    bool interpreter = false;  // and the interpreter, for programs that have no function
    bool images = false;       // some program reads a texture
    bool noiseCalled = false;  // noise is functions of its own, which the programs call

    bool operator==(const MaterialPrograms& other) const
    {
        return bodies == other.bodies && interpreter == other.interpreter && images == other.images &&
               noiseCalled == other.noiseCalled;
    }
    // What kernels.cu includes as device/optix/scene_programs.h; empty without functions.
    std::string source() const;
};

// With called, the kernels call the hit and the programs (kernels.cu). They can then interpret a program that
// has no function too, one that an edit brings while its kernels are compiled: that costs them nothing,
// where it makes a sample of the others take up to twice as long.
MaterialPrograms materialPrograms(const std::vector<UcrMaterialGpu>& materials, const std::vector<UcrInstr>& code,
                                  bool called);

// Writes to each material which of the functions is its program's (UCR_MATERIAL_PROGRAM_SHIFT), 0
// for none.
void numberPrograms(const MaterialPrograms& programs, const std::vector<UcrInstr>& code,
                    std::vector<UcrMaterialGpu>* materials);

// Whether kernels with some programs' functions do for materials of others.
bool programsCover(const MaterialPrograms& programs, const MaterialPrograms& wanted);

}  // namespace ucr::optix
