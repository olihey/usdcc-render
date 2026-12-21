// The engine the tests render with.
#pragma once

#include <pxr/usdImaging/usdImagingGL/engine.h>

// On macOS the engine has a graphics device (Metal's), as an application's viewport has. Elsewhere
// that would be OpenGL's, which needs a context no test has: there the engine renders without one,
// as the ucr command does.
inline pxr::UsdImagingGLEngine::Parameters ucrEngineParameters()
{
    pxr::UsdImagingGLEngine::Parameters parameters;
#ifndef __APPLE__
    parameters.gpuEnabled = false;
#endif
    return parameters;
}
