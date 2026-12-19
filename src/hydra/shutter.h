// When the camera's shutter is open, in frames from the one being rendered (docs/ARCHITECTURE.md §4.6).
#pragma once

#include <pxr/pxr.h>

#include <algorithm>

PXR_NAMESPACE_OPEN_SCOPE

struct HdUcrShutter
{
    float open = 0.0f;
    float close = 0.0f;  // no motion blur unless it closes after it opens

    bool Moves() const { return close > open; }
    // The time of key k of keys, spread evenly from open to close.
    float At(int k, int keys) const { return keys < 2 ? 0.0f : open + (close - open) * float(k) / float(keys - 1); }
    // Where the frame itself is, from 0 at open to 1 at close.
    float Frame() const { return Moves() ? std::clamp(-open / (close - open), 0.0f, 1.0f) : 0.0f; }
    bool operator==(HdUcrShutter const& o) const { return open == o.open && close == o.close; }
    bool operator!=(HdUcrShutter const& o) const { return !(*this == o); }
};

PXR_NAMESPACE_CLOSE_SCOPE
