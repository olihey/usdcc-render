// The material compiler (docs/ARCHITECTURE.md §8.1): a shading network, described with
// MaterialX node definitions, becomes the inputs of one OpenPBR surface, or of several with weights.
//
// - The surface node is translated: open_pbr_surface directly, standard_surface through
//   MaterialX's own translation graph, UsdPreviewSurface by the rules of its specification.
// - Pattern nodes are either native operations of the bytecode, or are expanded into the node
//   graph that implements them in the MaterialX libraries, down to native operations.
// - Whatever is constant is folded here, by running the kernels' own interpreter, so a
//   material without varying inputs has no program at all.
//
// No Hydra types: the Hydra layer fills a NetworkDesc.
#pragma once

#include "kernel/material/material_types.h"

#include <MaterialXCore/Document.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ucr {

struct ParamValue
{
    enum class Kind
    {
        None,
        Floats,  // numbers, booleans and integers; up to four
        String,  // strings and resolved file paths
    };
    Kind kind = Kind::None;
    std::vector<float> floats;
    std::string string;
    std::string colorSpace;  // for files: the colour space their texels are in; empty = default
};

struct NetworkInput
{
    // Either connected to an output of another node of the network, or a value.
    std::string upstreamNode;
    std::string upstreamOutput;
    ParamValue value;

    bool connected() const { return !upstreamNode.empty(); }
};

struct NetworkNode
{
    std::string nodeDef;  // a MaterialX nodedef name, e.g. ND_image_color3
    std::map<std::string, NetworkInput> inputs;
};

struct NetworkDesc
{
    std::map<std::string, NetworkNode> nodes;
    std::string surfaceNode;  // the node connected to the surface terminal
    std::string displacementNode;  // and to the displacement one; empty without
    std::string volumeNode;        // and to the volume one

    // A light the surface is as well (UsdLux's MeshLightAPI), as the radiance it emits: in the colour of
    // what the surface emits itself, where it does (Tint), or beside that (Add).
    enum class Light
    {
        None,
        Tint,
        Add,
    };
    Light light = Light::None;
    float lightRadiance[3] = {0.0f, 0.0f, 0.0f};
};

// What a compiled material needs from the scene: ids for textures and primvars, shared by all
// materials of the scene.
class MaterialResources
{
public:
    virtual ~MaterialResources() = default;
    virtual uint32_t textureId(const std::string& path, const std::string& colorSpace) = 0;
    virtual uint32_t primvarId(const std::string& name) = 0;
    // The string or file name a primvar has on the prim the material is compiled for; false where it has none.
    virtual bool primvarString(const std::string&, ParamValue*) { return false; }
};

struct CompiledMaterial
{
    float slots[UCR_SLOT_STORAGE] = {};
    std::vector<UcrInstr> code;
    std::vector<float> constants;
    uint32_t flags = 0;
    // Of a composite (UCR_MATERIAL_COMPOSITE): the surfaces it is of, which follow it in the scene's table.
    std::vector<CompiledMaterial> children;
    std::vector<std::string> warnings;
};

// A readable listing of a compiled material, for UCR_DUMP_MATERIALS.
std::string disassemble(const CompiledMaterial& material);

// The OpenPBR defaults, as open_pbr_surface declares them.
void defaultSlots(float* slots);

class MaterialCompiler
{
public:
    // library: MaterialX documents with the standard libraries loaded.
    explicit MaterialCompiler(MaterialX::ConstDocumentPtr library);

    // False when the surface node is of a kind this compiler does not know; result then holds
    // the defaults.
    bool compile(const NetworkDesc& network, MaterialResources& resources,
                 CompiledMaterial* result) const;

    // The displacement, as a program that writes slots 0 to 2: how far a point moves along the
    // surface's tangent, bitangent and normal. False when nothing moves.
    bool compileDisplacement(const NetworkDesc& network, MaterialResources& resources,
                             CompiledMaterial* result) const;

    // The medium, as a program that writes the slots UCR_VOLUME_SLOT_*. False when it is of a kind
    // this compiler does not know.
    bool compileVolume(const NetworkDesc& network, MaterialResources& resources, CompiledMaterial* result) const;

    // Maps a Hydra node type of the universal render context (UsdPreviewSurface, UsdUVTexture,
    // UsdPrimvarReader_float2, UsdTransform2d) to its MaterialX nodedef; other names unchanged.
    static std::string nodeDefForShaderId(const std::string& id);

private:
    MaterialX::ConstDocumentPtr _library;
};

}  // namespace ucr
