// Curves and points as the renderer traces them (docs/ARCHITECTURE.md §4.5): round curves of straight
// or cubic Bezier segments, which every basis USD has turns into exactly, ribbons of triangles where
// normals are authored, and spheres.
#pragma once

#include "core/scene.h"

#include <pxr/pxr.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>

#include <cstddef>
#include <cstdint>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

struct HdUcrCurveTopology
{
    VtIntArray counts;   // control points of each curve
    VtIntArray indices;  // of the points; empty: in order
    TfToken type;        // linear or cubic
    TfToken basis;       // of cubic ones: bezier, bspline, catmullRom
    TfToken wrap;        // nonperiodic, periodic, pinned
};

// A primvar of curves or points, width floats a value.
struct HdUcrCurvePrimvar
{
    uint32_t name = 0;  // ucr::primvarNameId
    TfToken interpolation;
    uint32_t width = 1;
    std::vector<float> values;

    size_t count() const { return width ? values.size() / width : 0; }
};

// widths are diameters. With normals (else empty) the curves are ribbons facing along them. False
// when nothing can be drawn; curves that index past the points are left out.
bool HdUcrBuildCurves(HdUcrCurveTopology const& topology, VtVec3fArray const& points,
                      HdUcrCurvePrimvar const& widths, HdUcrCurvePrimvar const& normals,
                      std::vector<HdUcrCurvePrimvar> const& primvars, ucr::MeshArrays* mesh);

bool HdUcrBuildPoints(VtVec3fArray const& points, HdUcrCurvePrimvar const& widths,
                      std::vector<HdUcrCurvePrimvar> const& primvars, ucr::MeshArrays* mesh);

PXR_NAMESPACE_CLOSE_SCOPE
