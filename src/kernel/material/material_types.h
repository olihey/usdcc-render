// Materials as the kernels see them (docs/ARCHITECTURE.md §8).
//
// Every material ends in the inputs of one OpenPBR surface: the slots below, named after the
// inputs of MaterialX's open_pbr_surface. A material carries the slots' values with everything
// constant folded on the host, plus a bytecode program that overwrites the slots that vary
// over the surface (textures, primvars, procedural patterns). A material without varying
// inputs has no program.
#pragma once

#include "kernel/compat/compat.h"

// Slots: offsets into UcrMaterialGpu::slots. Colours and vectors take three floats.
#define UCR_SLOT_BASE_WEIGHT 0
#define UCR_SLOT_BASE_COLOR 1
#define UCR_SLOT_BASE_DIFFUSE_ROUGHNESS 4
#define UCR_SLOT_BASE_METALNESS 5
#define UCR_SLOT_SPECULAR_WEIGHT 6
#define UCR_SLOT_SPECULAR_COLOR 7
#define UCR_SLOT_SPECULAR_ROUGHNESS 10
#define UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY 11
#define UCR_SLOT_SPECULAR_IOR 12
#define UCR_SLOT_TRANSMISSION_WEIGHT 13
#define UCR_SLOT_TRANSMISSION_COLOR 14
#define UCR_SLOT_TRANSMISSION_DEPTH 17
#define UCR_SLOT_TRANSMISSION_SCATTER 18
#define UCR_SLOT_TRANSMISSION_SCATTER_ANISOTROPY 21
#define UCR_SLOT_TRANSMISSION_DISPERSION_SCALE 22
#define UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER 23
#define UCR_SLOT_SUBSURFACE_WEIGHT 24
#define UCR_SLOT_SUBSURFACE_COLOR 25
#define UCR_SLOT_SUBSURFACE_RADIUS 28
#define UCR_SLOT_SUBSURFACE_RADIUS_SCALE 29
#define UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY 32
#define UCR_SLOT_FUZZ_WEIGHT 33
#define UCR_SLOT_FUZZ_COLOR 34
#define UCR_SLOT_FUZZ_ROUGHNESS 37
#define UCR_SLOT_COAT_WEIGHT 38
#define UCR_SLOT_COAT_COLOR 39
#define UCR_SLOT_COAT_ROUGHNESS 42
#define UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY 43
#define UCR_SLOT_COAT_IOR 44
#define UCR_SLOT_COAT_DARKENING 45
#define UCR_SLOT_THIN_FILM_WEIGHT 46
#define UCR_SLOT_THIN_FILM_THICKNESS 47
#define UCR_SLOT_THIN_FILM_IOR 48
#define UCR_SLOT_EMISSION_LUMINANCE 49
#define UCR_SLOT_EMISSION_COLOR 50
#define UCR_SLOT_GEOMETRY_OPACITY 53
#define UCR_SLOT_GEOMETRY_THIN_WALLED 54
// World-space directions; all zero means the surface's own (interpolated normal, tangent from
// the texture coordinates).
#define UCR_SLOT_GEOMETRY_NORMAL 55
#define UCR_SLOT_GEOMETRY_TANGENT 58
#define UCR_SLOT_GEOMETRY_COAT_NORMAL 61
#define UCR_SLOT_GEOMETRY_COAT_TANGENT 64
#define UCR_SLOT_COUNT 67
#define UCR_SLOT_STORAGE 68  // rounded up to 16 bytes

// UcrMaterialGpu::flags
#define UCR_MATERIAL_HAS_OPACITY 0x1u       // geometry_opacity may be below 1 somewhere
#define UCR_MATERIAL_EMISSIVE 0x2u          // emission may be above 0 somewhere
#define UCR_MATERIAL_VARYING_EMISSION 0x4u  // the program writes emission, or the opacity of what emits
#define UCR_MATERIAL_HAIR 0x8u              // Chiang hair BSDF (slots[0..19] hold UCR_HAIR_SLOT_*)
#define UCR_MATERIAL_HAS_THIN_FILM 0x10u    // thin_film_weight may be above 0 somewhere
#define UCR_MATERIAL_THIN_WALLED 0x20u      // geometry_thin_walled may be set somewhere
#define UCR_MATERIAL_HAS_COAT 0x40u         // coat_weight may be above 0 somewhere
#define UCR_MATERIAL_HAS_FUZZ 0x80u         // fuzz_weight may be above 0 somewhere
// Bits 8 to 11 are the features below.
#define UCR_MATERIAL_HAS_MEDIUM 0x1000u     // light may meet something inside: subsurface, transmission_depth
#define UCR_MATERIAL_RETROREFLECTIVE 0x4000u  // reflects as seen from the direction the view is mirrored to
#define UCR_MATERIAL_COMPOSITE 0x2000u      // several surfaces: slots hold UCR_COMPOSITE_SLOT_*

// A composite: a surface that is a weighted sum of others (mix_surfaceshader, BSDFs that no one OpenPBR
// surface holds), which follow it in the table of materials. A hit picks one of them by the weights, which
// are how much each covers. What they cover together is the composite's UCR_SLOT_GEOMETRY_OPACITY, so that
// shadow rays read no more than that; its emission is that of all, for the sampling of lights. The others
// hold none of either: their opacity is 1.
#define UCR_COMPOSITE_MAX 8
#define UCR_COMPOSITE_SLOT_WEIGHTS 0  // UCR_COMPOSITE_MAX of them
#define UCR_COMPOSITE_SLOT_COUNT 8
#define UCR_COMPOSITE_SLOT_INSIDES 9  // bit n: light can get inside through the n-th

// Chiang hair BSDF slots (aliasing OpenPBR slots[0..19] when UCR_MATERIAL_HAIR is set).
// Emission, opacity, normal, and curve_direction (tangent) reuse the standard UCR_SLOT_* offsets.
#define UCR_HAIR_SLOT_TINT_R 0
#define UCR_HAIR_SLOT_TINT_TT 3
#define UCR_HAIR_SLOT_TINT_TRT 6
#define UCR_HAIR_SLOT_IOR 9
#define UCR_HAIR_SLOT_ROUGHNESS_R 10    // (longitudinal variance v, azimuthal roughness s)
#define UCR_HAIR_SLOT_ROUGHNESS_TT 12
#define UCR_HAIR_SLOT_ROUGHNESS_TRT 14
#define UCR_HAIR_SLOT_CUTICLE_ANGLE 16  // [0, 1] remapped to [-pi/2, pi/2], default 0.5
#define UCR_HAIR_SLOT_ABSORPTION 17     // sigma_a RGB

// OpenPBR's optional parts a material uses, in UcrMaterialGpu::flags from bit
// UCR_MATERIAL_FEATURE_SHIFT on. The kernels are specialised for the features a scene's
// materials use, since the full BSDF costs many times the registers of a plain one
// (docs/ARCHITECTURE.md §8.2). Bit n is Metal function constant n.
#define UCR_FEATURE_COAT_FUZZ 0x1u     // coat or fuzz
#define UCR_FEATURE_DISPERSION 0x2u
#define UCR_FEATURE_TRANSLUCENCY 0x4u  // transmission or subsurface
#define UCR_FEATURE_METALLIC 0x8u
#define UCR_FEATURE_MATERIAL_ALL 0xfu
// What the scene holds besides materials, from bit 4 on (Metal function constants 4-7): code
// for what a scene lacks is left out of its kernel.
#define UCR_FEATURE_LOCAL_LIGHTS 0x10u  // rect, disk, sphere or cylinder lights
#define UCR_FEATURE_DOME_TEXTURE 0x20u
#define UCR_FEATURE_EMITTERS 0x40u      // emissive triangles that are sampled as lights
#define UCR_FEATURE_CUTOUTS 0x80u
// All of the above: the variant that renders any scene.
#define UCR_FEATURE_GENERIC 0xd28ffu
// A frame feature rather than a scene one: the render setting ucr:pathGuiding.
#define UCR_FEATURE_GUIDING 0x100u
// And the frames shown while something moves: one sample a pixel at a lower resolution, with
// the guides the denoised upscaler reads instead of the film (device/metal/interactive.h).
#define UCR_FEATURE_INTERACTIVE 0x200u
// Samples that also go to AOVs: guides, light path expressions, Cryptomatte (kernel/film/aov.h).
#define UCR_FEATURE_AOVS 0x400u
// Curves and points, a scene feature as those before guiding.
#define UCR_FEATURE_CURVES 0x800u
// Meshes or instances that move while the shutter is open. Asked for exactly, as frame features are:
// the acceleration structure is of another kind.
#define UCR_FEATURE_MOTION 0x1000u
// Volumes, a scene feature as well.
#define UCR_FEATURE_VOLUMES 0x2000u
// Interactive frames that reuse light samples (kernel/integrator/reuse.h): ucr:interactiveReuse.
#define UCR_FEATURE_REUSE 0x4000u
// Interactive frames whose paths end at the radiance cache (kernel/integrator/cache.h).
#define UCR_FEATURE_CACHE 0x8000u
// Per-path stochastic RGB wavelengths for dispersion or thin-film iridescence (kernel/closure/wavelength.h).
#define UCR_FEATURE_WAVELENGTHS 0x10000u
// More shadow linking collections than an instance mask has bits, on Metal (device/metal/link_masks.h).
// Asked for exactly, as motion is: there are several acceleration structures.
#define UCR_FEATURE_SHADOW_GROUPS 0x20000u
// Materials with a program (kernel/material/material_eval.h), a scene feature. The interpreter costs a
// scene that never runs it a fifth to a third of its time on Apple GPUs (docs/BENCHMARKS.md): its
// registers are an array indexed at run time, which the whole kernel then pays for.
#define UCR_FEATURE_MATERIAL_CODE 0x40000u
// More local lights than are tested in turn (UCR_LIGHTS_TESTED_IN_TURN of scene_types.h): BSDF
// rays find them by walking the light tree, a scene feature. The walk's code alone costs a kernel
// with material programs 1 to 3%, so scenes with few lights are spared it.
#define UCR_FEATURE_LIGHT_WALK 0x80000u
#define UCR_FEATURE_COUNT 20u
// Not of those, and no function constants of Metal's: the kernels the OptiX device compiles for a
// scene shade with the fast BSDF (kernel/closure/bsdf.h), the render setting ucr:bsdf.
#define UCR_FEATURE_FAST_BSDF 0x80000000u
// The same, of the scene's lights: which types there are (a bit for each UCR_LIGHT_*), and whether
// some light is shaped, some light or shadow is linked (or, as there are no more bits, something is hidden
// from the camera or matte, or a light has shadow controls), and some light has a diffuse or specular multiplier that is not 1. And
// whether there are points or curves a ray can start inside (kernel/integrator/solids.h).
#define UCR_FEATURE_LIGHT_TYPE(type) (0x100000u << (type))
#define UCR_FEATURE_LIGHT_SHAPING 0x4000000u
#define UCR_FEATURE_LIGHT_LINKS 0x8000000u
#define UCR_FEATURE_LIGHT_RESPONSE 0x10000000u
#define UCR_FEATURE_SOLIDS 0x20000000u
// And of its materials: some are hair (UCR_MATERIAL_HAIR).
#define UCR_FEATURE_HAIR 0x40000000u
// And whether light can meet something inside one of them (UCR_MATERIAL_HAS_MEDIUM). Past 32 bits, which
// only the OptiX device's features have.
#define UCR_FEATURE_MEDIUM 0x100000000ull
// The frame's camera has a lens rather than a pinhole, a frame feature as guiding is.
#define UCR_FEATURE_LENS 0x200000000ull
// And whether there is a choice between lights (UCR_FRAME_LIGHT_CHOICE).
#define UCR_FEATURE_LIGHT_CHOICE 0x400000000ull
// And whether its emitters are few enough to be weighed one by one (UCR_LIGHTS_WEIGHED_IN_TURN).
#define UCR_FEATURE_FEW_EMITTERS 0x800000000ull
// The frame may be a debug view, the Metal device's: its kernels for a scene's own frames have no code
// for one, as the OptiX device's have none (device/optix/kernels.cu).
#define UCR_FEATURE_DEBUG_VIEWS 0x1000000000ull
// Some of the scene's materials are composites (UCR_MATERIAL_COMPOSITE).
#define UCR_FEATURE_COMPOSITES 0x2000000000ull
// Some instance says a priority among dielectrics that overlap (UCR_INSTANCE_RANKED).
#define UCR_FEATURE_NESTED 0x4000000000ull
// Metal's function constants after the first UCR_FEATURE_COUNT, which are a feature each: the features
// from UCR_FEATURE_COUNT on as the bits of one number, and the kinds of the scene's materials for the fast
// BSDF (bsdfKinds of device/scene_tables.h, at most UCR_METAL_BSDF_KINDS; 0 for the reference).
#define UCR_METAL_CONSTANT_MORE 20u
#define UCR_METAL_CONSTANT_KINDS 21u
#define UCR_METAL_BSDF_KINDS 4
// Every feature a Metal kernel can be without, the frame's lens and debug views among them: the variant
// that renders any scene, with the reference BSDF.
#define UCR_FEATURE_METAL_GENERIC                                                                                \
    (0x3f00000ull | UCR_FEATURE_GENERIC | UCR_FEATURE_LIGHT_SHAPING | UCR_FEATURE_LIGHT_LINKS |                  \
     UCR_FEATURE_LIGHT_RESPONSE | UCR_FEATURE_SOLIDS | UCR_FEATURE_HAIR | UCR_FEATURE_MEDIUM | UCR_FEATURE_LENS | \
     UCR_FEATURE_LIGHT_CHOICE | UCR_FEATURE_FEW_EMITTERS | UCR_FEATURE_DEBUG_VIEWS | UCR_FEATURE_COMPOSITES | \
     UCR_FEATURE_NESTED)
#define UCR_MATERIAL_FEATURE_SHIFT 8u
// From this bit on: which of the functions of kernels compiled for the scene is the material's program,
// counted from 1 (device/optix/material_programs.h); 0 for none, and in every other kernel.
#define UCR_MATERIAL_PROGRAM_SHIFT 16u

// The parts of OpenPBR a kind of material has in the fast BSDF, which is compiled for each kind by
// itself (kernel/closure/bsdf.h). Finer than the features above, which are of all a scene's materials.
#define UCR_PART_COAT 0x1u
#define UCR_PART_DISPERSION 0x2u
#define UCR_PART_TRANSLUCENCY 0x4u  // transmission or subsurface
#define UCR_PART_METAL 0x8u
#define UCR_PART_FUZZ 0x10u
#define UCR_PART_THIN_FILM 0x20u
#define UCR_PART_THIN_WALLED 0x40u
#define UCR_PART_ALL 0x7fu
// A kind with one of these is large, and can be a function that is called (kernel/closure/bsdf_kind.h).
// Those without are always compiled into the path tracer, where every copy costs the others: a scene has
// one kind for them all.
#define UCR_PARTS_LARGE (UCR_PART_COAT | UCR_PART_FUZZ | UCR_PART_TRANSLUCENCY)

// What a volume's program writes instead of a surface's slots (MaterialCompiler::compileVolume).
#define UCR_VOLUME_SLOT_ABSORPTION 0
#define UCR_VOLUME_SLOT_SCATTERING 3
#define UCR_VOLUME_SLOT_ANISOTROPY 6
#define UCR_VOLUME_SLOT_EMISSION 7

struct UcrMaterialGpu
{
    float slots[UCR_SLOT_STORAGE];
    uint32_t codeOffset;   // first instruction in the scene's code buffer
    uint32_t codeCount;    // 0: the slots are final
    uint32_t constOffset;  // first float of this material's constants
    uint32_t flags;
};

// One instruction: four words.
//   op:   opcode in bits 0-15, value width (1-4 floats) in bits 16-19
//   dst:  destination register
//   args: up to four source registers, one byte each (a = bits 0-7)
//   imm:  an operand that is not a register (constant offset, slot, texture, primvar, ...)
struct UcrInstr
{
    uint32_t op;
    uint32_t dst;
    uint32_t args;
    uint32_t imm;
};

#define UCR_MAT_MAX_REGISTERS 96
#define UCR_MAT_NO_REGISTER 255u

// Opcodes. Element-wise ops work on the first `width` floats of their registers; the compiler
// broadcasts scalars to the width first, so the operands of an element-wise op have one width.
#define UCR_OP_CONST 1        // dst = constants[imm .. imm + width)
#define UCR_OP_STORE 2        // slots[imm .. imm + width) = a
#define UCR_OP_SPLAT 3        // dst = a.x in every element
#define UCR_OP_EXTRACT 4      // dst.x = a[imm]
#define UCR_OP_COMBINE 5      // dst = (a.x, b.x, c.x, d.x) up to width
#define UCR_OP_MOVE 6         // dst = a; imm != 0 fills the elements from width to 3 with imm's
                              // fill pattern: 1 = 0,0,0  2 = 1 for the 4th element
#define UCR_OP_ADD 10
#define UCR_OP_SUB 11
#define UCR_OP_MUL 12
#define UCR_OP_DIV 13
#define UCR_OP_MOD 14         // MaterialX mx_mod: a - b * floor(a / b)
#define UCR_OP_POW 15
#define UCR_OP_MIN 16
#define UCR_OP_MAX 17
#define UCR_OP_ATAN2 18       // atan2(a = y, b = x)
#define UCR_OP_ABS 20
#define UCR_OP_SIGN 21
#define UCR_OP_FLOOR 22
#define UCR_OP_CEIL 23
#define UCR_OP_ROUND 24
#define UCR_OP_FRACT 25
#define UCR_OP_SQRT 26
#define UCR_OP_EXP 27
#define UCR_OP_LN 28
#define UCR_OP_SIN 29
#define UCR_OP_COS 30
#define UCR_OP_TAN 31
#define UCR_OP_ASIN 32
#define UCR_OP_ACOS 33
#define UCR_OP_CLAMP 40       // clamp(a, b, c)
#define UCR_OP_MIX 41         // mix(bg = a, fg = b, amount = c)
#define UCR_OP_SMOOTHSTEP 42  // smoothstep(low = b, high = c, a)
#define UCR_OP_SELECT_GT 43   // (a > b) ? c : d, comparing first elements
#define UCR_OP_SELECT_GE 44   // (a >= b) ? c : d
#define UCR_OP_SELECT_EQ 45   // (a == b) ? c : d
#define UCR_OP_AND 46         // booleans are 0 and 1
#define UCR_OP_OR 47
#define UCR_OP_NOT 48
#define UCR_OP_XOR 49
#define UCR_OP_DOT 50         // dst.x = dot(a, b) over width
#define UCR_OP_CROSS 51
#define UCR_OP_LENGTH 52      // dst.x = length(a) over width
#define UCR_OP_NORMALIZE 53
#define UCR_OP_LUMINANCE 54   // dst = dot(a.rgb, b.rgb) in the first three elements, a.w kept
#define UCR_OP_RGB_TO_HSV 55
#define UCR_OP_HSV_TO_RGB 56
// MaterialX noise (kernel/material/mx_noise.h); imm: dimensions (2 or 3) of position a.
#define UCR_OP_NOISE 60       // perlin noise, before amplitude and pivot
#define UCR_OP_FRACTAL 61     // octaves b, lacunarity c, diminish d
#define UCR_OP_CELLNOISE 62
#define UCR_OP_WORLEY 63      // jitter b, style c
#define UCR_OP_BLACKBODY 64   // linear Rec.709 colour of temperature a in kelvin
#define UCR_OP_FLAKE 65       // MaterialX flake2d/flake3d: a = pos, b = (size, roughness, coverage),
                              // imm = 0: (id, rand, presence, 0), imm = 1: local normal (lx, ly, lz, presence)
// Surface context
#define UCR_OP_POSITION 70    // imm: UCR_SPACE_*
#define UCR_OP_NORMAL 71
#define UCR_OP_TANGENT 72
#define UCR_OP_BITANGENT 73
#define UCR_OP_VIEWDIRECTION 74  // the way the ray that met the surface goes, from the eye on camera rays
#define UCR_OP_PRIMVAR 75     // imm: primvar name id; a: fallback
#define UCR_OP_TIME 76
#define UCR_OP_TRANSFORM 77   // a between spaces; imm: kind | from << 4 | to << 8
// Textures
#define UCR_OP_IMAGE 80       // dst = texture imm at uv a, b if the texture is missing;
                              // c and d: address modes in u and v (UCR_ADDRESS_*)

#define UCR_SPACE_OBJECT 0u
#define UCR_SPACE_WORLD 1u

#define UCR_TRANSFORM_POINT 0u
#define UCR_TRANSFORM_VECTOR 1u
#define UCR_TRANSFORM_NORMAL 2u

#define UCR_ADDRESS_PERIODIC 0u
#define UCR_ADDRESS_CLAMP 1u
#define UCR_ADDRESS_MIRROR 2u
#define UCR_ADDRESS_CONSTANT 3u  // outside [0, 1] gives the default value

// open_pbr_surface's own defaults.
ucr_device_fn void ucr_material_set_defaults(ucr_private float* s)
{
    for (int i = 0; i < UCR_SLOT_STORAGE; ++i)
        s[i] = 0.0f;
    s[UCR_SLOT_BASE_WEIGHT] = 1.0f;
    s[UCR_SLOT_BASE_COLOR + 0] = s[UCR_SLOT_BASE_COLOR + 1] = s[UCR_SLOT_BASE_COLOR + 2] = 0.8f;
    s[UCR_SLOT_SPECULAR_WEIGHT] = 1.0f;
    s[UCR_SLOT_SPECULAR_COLOR + 0] = s[UCR_SLOT_SPECULAR_COLOR + 1] = s[UCR_SLOT_SPECULAR_COLOR + 2] = 1.0f;
    s[UCR_SLOT_SPECULAR_ROUGHNESS] = 0.3f;
    s[UCR_SLOT_SPECULAR_IOR] = 1.5f;
    s[UCR_SLOT_TRANSMISSION_COLOR + 0] = s[UCR_SLOT_TRANSMISSION_COLOR + 1] = s[UCR_SLOT_TRANSMISSION_COLOR + 2] = 1.0f;
    s[UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER] = 20.0f;
    s[UCR_SLOT_SUBSURFACE_COLOR + 0] = s[UCR_SLOT_SUBSURFACE_COLOR + 1] = s[UCR_SLOT_SUBSURFACE_COLOR + 2] = 0.8f;
    s[UCR_SLOT_SUBSURFACE_RADIUS] = 1.0f;
    s[UCR_SLOT_SUBSURFACE_RADIUS_SCALE + 0] = 1.0f;
    s[UCR_SLOT_SUBSURFACE_RADIUS_SCALE + 1] = 0.5f;
    s[UCR_SLOT_SUBSURFACE_RADIUS_SCALE + 2] = 0.25f;
    s[UCR_SLOT_FUZZ_COLOR + 0] = s[UCR_SLOT_FUZZ_COLOR + 1] = s[UCR_SLOT_FUZZ_COLOR + 2] = 1.0f;
    s[UCR_SLOT_FUZZ_ROUGHNESS] = 0.5f;
    s[UCR_SLOT_COAT_COLOR + 0] = s[UCR_SLOT_COAT_COLOR + 1] = s[UCR_SLOT_COAT_COLOR + 2] = 1.0f;
    s[UCR_SLOT_COAT_IOR] = 1.6f;
    s[UCR_SLOT_COAT_DARKENING] = 1.0f;
    s[UCR_SLOT_THIN_FILM_THICKNESS] = 0.5f;
    s[UCR_SLOT_THIN_FILM_IOR] = 1.4f;
    s[UCR_SLOT_EMISSION_COLOR + 0] = s[UCR_SLOT_EMISSION_COLOR + 1] = s[UCR_SLOT_EMISSION_COLOR + 2] = 1.0f;
    s[UCR_SLOT_GEOMETRY_OPACITY] = 1.0f;
}

ucr_device_fn uint32_t ucr_instr_opcode(UcrInstr i)
{
    return i.op & 0xffffu;
}

ucr_device_fn uint32_t ucr_instr_width(UcrInstr i)
{
    return (i.op >> 16) & 0xfu;
}

// Signed 8-bit fixed-point mip LOD bias (unit = 1/16 mip level) stored in bits 20..27 of UCR_OP_IMAGE.
ucr_device_fn float ucr_instr_lod_bias(UcrInstr i)
{
    const uint32_t raw = (i.op >> 20) & 0xffu;
    const int32_t s = raw >= 128u ? int32_t(raw) - 256 : int32_t(raw);
    return float(s) * (1.0f / 16.0f);
}

ucr_device_fn uint32_t ucr_instr_arg(UcrInstr i, uint32_t n)
{
    return (i.args >> (8u * n)) & 0xffu;
}
