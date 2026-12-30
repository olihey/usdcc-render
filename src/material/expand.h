// Node graphs of shaders and closures (docs/MATERIALX_COVERAGE_PLAN.md §2.4). Lama's nodes, a colour
// converted to a surface and nodes a studio defines are graphs of other nodes in the MaterialX libraries.
// The compiler expands the graphs of values itself, where it reads them; what reflects or emits has to be
// there as nodes, which is what this makes of them.
#pragma once

#include "material/compiler.h"

namespace ucr {

// Whether a type is a shader or a closure rather than a value.
bool isClosureType(const std::string& type);

// The network with every shader and closure node the compiler does not know itself replaced by the nodes
// of its graph, named after it, and every dot of one by what it passes on.
NetworkDesc expandClosures(const MaterialX::ConstDocumentPtr& library, const NetworkDesc& network);

}  // namespace ucr
