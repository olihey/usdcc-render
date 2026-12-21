// What tests read back of an interactive frame (kernel/integrator/interactive.h), from every backend
// alike: types alone, for host code too.
#pragma once

#include "kernel/compat/compat.h"

// A pixel of an interactive frame as it was traced, in plain floats, as tests read it back from every backend
// (FrameRequest::interactiveCapture).
struct UcrInteractiveCapture
{
    float color[4];
    float depth;
    float motion[2];
    float normal[3];
    float diffuseAlbedo[3];
    float specularAlbedo[3];
    float roughness;
    float hitDistance;
    float noiseFree;
    int32_t primId;
    int32_t instanceId;
    int32_t elementId;
};
#define UCR_INTERACTIVE_CAPTURE_FLOATS 22u
