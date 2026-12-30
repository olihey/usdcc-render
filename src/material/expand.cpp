#include "material/expand.h"

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Geom.h>
#include <MaterialXCore/Interface.h>
#include <MaterialXCore/Node.h>

#include <set>
#include <sstream>
#include <utility>

namespace mx = MaterialX;

namespace ucr {
namespace {

// What Compilation translates by itself, though the libraries have a graph for some.
bool isKnown(const std::string& category)
{
    static const std::set<std::string> known = {
        "open_pbr_surface", "standard_surface", "UsdPreviewSurface", "gltf_pbr", "disney_principled", "surface",
        "surface_unlit", "surfacematerial", "displacement", "volume", "add", "mix", "multiply", "layer",
        "oren_nayar_diffuse_bsdf", "burley_diffuse_bsdf", "translucent_bsdf", "dielectric_bsdf", "conductor_bsdf",
        "generalized_schlick_bsdf", "subsurface_bsdf", "sheen_bsdf", "thin_film_bsdf", "chiang_hair_bsdf",
        "uniform_edf", "conical_edf", "measured_edf", "generalized_schlick_edf", "absorption_vdf",
        "anisotropic_vdf"};
    return known.count(category) != 0;
}

NetworkInput valueInput(const std::string& text, const std::string& type, const std::string& colorSpace)
{
    NetworkInput in;
    if (type == "string" || type == "filename")
    {
        in.value.kind = ParamValue::Kind::String;
        in.value.string = text;
        in.value.colorSpace = colorSpace;
        return in;
    }
    in.value.kind = ParamValue::Kind::Floats;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ','))
    {
        item = mx::trimSpaces(item);
        try
        {
            in.value.floats.push_back(item == "true" ? 1.0f : item == "false" ? 0.0f : std::stof(item));
        }
        catch (...)
        {
            in.value.floats.push_back(0.0f);
        }
    }
    return in;
}

class Expansion
{
public:
    Expansion(const mx::ConstDocumentPtr& library, const NetworkDesc& network)
        : _library(library)
        , _network(network)
    {
    }

    NetworkDesc run()
    {
        for (const auto& [name, node] : _network.nodes)
            _open.push_back({name, 0});
        while (!_open.empty())
        {
            const auto [name, depth] = _open.back();
            _open.pop_back();
            _node(name, depth);
        }
        for (auto& [name, node] : _network.nodes)
            for (auto& [input, in] : node.inputs)
                if (in.connected())
                    _follow(&in.upstreamNode, &in.upstreamOutput);
        std::string output;
        _follow(&_network.surfaceNode, &output);
        _follow(&_network.displacementNode, &output);
        _follow(&_network.volumeNode, &output);
        return std::move(_network);
    }

private:
    void _node(const std::string& name, int depth)
    {
        const NetworkNode node = _network.nodes.at(name);
        const mx::ConstNodeDefPtr def = _library->getNodeDef(node.nodeDef);
        if (!def)
            return;
        const std::string type = def->getOutputs().empty() ? def->getType() : def->getOutputs()[0]->getType();
        if (!isClosureType(type) && type != "material")
            return;
        if (def->getNodeString() == "dot")
        {
            const auto in = node.inputs.find("in");
            _passedOn[name] = in == node.inputs.end() ? NetworkInput() : in->second;
            return;
        }
        const mx::InterfaceElementPtr impl = isKnown(def->getNodeString()) ? nullptr : def->getImplementation();
        const mx::NodeGraphPtr graph = impl ? impl->asA<mx::NodeGraph>() : nullptr;
        if (!graph || depth > kMaxDepth)
            return;  // the translation says that it does not know the node
        for (const mx::NodePtr& inner : graph->getNodes())
        {
            const mx::NodeDefPtr innerDef = inner->getNodeDef();
            if (!innerDef)
                continue;
            const std::string innerName = name + "/" + inner->getName();
            NetworkNode made;
            made.nodeDef = innerDef->getName();
            for (const mx::InputPtr& input : inner->getInputs())
            {
                const mx::InputPtr declared = innerDef->getActiveInput(input->getName());
                NetworkInput in;
                if (_input(name, node, def, input, declared, &in))
                    made.inputs[input->getName()] = in;
            }
            _network.nodes[innerName] = made;
            _open.push_back({innerName, depth + 1});
        }
        NetworkInput result;
        if (const std::vector<mx::OutputPtr> outputs = graph->getOutputs(); !outputs.empty())
        {
            if (outputs[0]->hasInterfaceName())
                _interface(node, outputs[0]->getInterfaceName(), &result);
            else if (outputs[0]->hasNodeName())
            {
                result.upstreamNode = name + "/" + outputs[0]->getNodeName();
                result.upstreamOutput = outputs[0]->getOutputString();
            }
        }
        _passedOn[name] = result;
    }

    // What an input of a node inside a graph is, seen from outside; false where its own default does.
    bool _input(const std::string& outer, const NetworkNode& node, const mx::ConstNodeDefPtr& def,
                const mx::InputPtr& input, const mx::InputPtr& declared, NetworkInput* out)
    {
        if (input->hasInterfaceName())
        {
            const std::string name = input->getInterfaceName();
            if (_interface(node, name, out))
                return true;
            const mx::InputPtr interface = def->getActiveInput(name);
            if (!interface)
                return false;
            const std::string geomProp = interface->getDefaultGeomPropString();
            if (geomProp.empty())
            {
                if (interface->getValueString().empty() && interface->getType() != "string" &&
                    interface->getType() != "filename")
                    return false;
                *out = valueInput(interface->getValueString(), interface->getType(), interface->getActiveColorSpace());
                return true;
            }
            if (declared && declared->getDefaultGeomPropString() == geomProp)
                return false;
            return _geomProp(outer, geomProp, out);
        }
        if (input->hasNodeName())
        {
            out->upstreamNode = outer + "/" + input->getNodeName();
            out->upstreamOutput = input->getOutputString().empty() ? "out" : input->getOutputString();
            return true;
        }
        if (input->hasValueString() || input->getType() == "string" || input->getType() == "filename")
        {
            *out = valueInput(input->getValueString(), input->getType(), input->getActiveColorSpace());
            return true;
        }
        return input->hasDefaultGeomPropString() && _geomProp(outer, input->getDefaultGeomPropString(), out);
    }

    static bool _interface(const NetworkNode& node, const std::string& name, NetworkInput* out)
    {
        const auto found = node.inputs.find(name);
        if (found == node.inputs.end() ||
            (!found->second.connected() && found->second.value.kind == ParamValue::Kind::None))
            return false;
        *out = found->second;
        return true;
    }

    // A node that reads a property of the geometry, such as Nworld.
    bool _geomProp(const std::string& outer, const std::string& name, NetworkInput* out)
    {
        const mx::GeomPropDefPtr prop = _library->getGeomPropDef(name);
        if (!prop)
            return false;
        const std::string nodeDef = "ND_" + prop->getGeomProp() + "_" + prop->getType();
        if (!_library->getNodeDef(nodeDef))
            return false;
        out->upstreamNode = outer + "/" + name;
        out->upstreamOutput = "out";
        NetworkNode& made = _network.nodes[out->upstreamNode];
        made.nodeDef = nodeDef;
        if (prop->hasSpace())
            made.inputs["space"] = valueInput(prop->getSpace(), "string", {});
        if (prop->hasIndex())
            made.inputs["index"] = valueInput(prop->getIndex(), "integer", {});
        return true;
    }

    void _follow(std::string* node, std::string* output) const
    {
        for (size_t k = 0; k <= _passedOn.size(); ++k)
        {
            const auto found = _passedOn.find(*node);
            if (found == _passedOn.end())
                return;
            *node = found->second.upstreamNode;
            *output = found->second.upstreamOutput;
        }
        node->clear();  // dots in a circle
    }

    static constexpr int kMaxDepth = 32;
    mx::ConstDocumentPtr _library;
    NetworkDesc _network;
    std::vector<std::pair<std::string, int>> _open;  // nodes to look at, and how deep in graphs they are
    std::map<std::string, NetworkInput> _passedOn;   // nodes that are gone, and what stands for them
};

}  // namespace

bool isClosureType(const std::string& type)
{
    return type == "BSDF" || type == "EDF" || type == "VDF" || type == "surfaceshader" ||
           type == "displacementshader" || type == "volumeshader";
}

NetworkDesc expandClosures(const mx::ConstDocumentPtr& library, const NetworkDesc& network)
{
    return Expansion(library, network).run();
}

}  // namespace ucr
