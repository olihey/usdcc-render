// Light path expressions: which of a path's light an AOV holds (docs/ARCHITECTURE.md §9). The
// syntax is OSL's, as RenderMan and Hydra's lpe: AOVs write it:
//
//   C          the camera, where every expression starts
//   <RD>       an event: R(eflect), T(ransmit) or V(olume), then D(iffuse), G(lossy) or
//              S(pecular); . stands for any of either
//   R T V      <R.> <T.> <V.>
//   D G S      <.D> <.G> <.S>
//   L          a light; <L.'key'> one of the light group "key"
//   B          a dome, which L matches too
//   O          glowing geometry
//   .          any event
//   [LO] [^D]  any of these; anything but these
//   x* x+ x?   repeats, and x{n} x{n,m}; (xy) groups; x|y either
#pragma once

#include "kernel/film/aov_types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ucr {

// The expressions of one image, compiled to what the kernels step through.
struct LpeSet
{
    std::vector<uint16_t> next;     // UCR_LPE_EVENTS a state
    std::vector<uint32_t> accept;   // a state's UCR_LPE_END_* bits
    std::vector<uint32_t> start;    // the state of each expression after the camera
};

// Compiles expressions for a scene whose light groups are groups (group 0, the lights without
// one, left out: groups[0] is group 1). An expression that cannot be compiled matches nothing;
// errors then says why, one line each.
LpeSet compileLpes(const std::vector<std::string>& expressions, const std::vector<std::string>& groups,
                   std::vector<std::string>* errors);

}  // namespace ucr
