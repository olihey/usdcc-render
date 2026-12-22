// Work that recurses deeply, on a stack that has room for it.
#pragma once

#include <functional>

namespace ucr {

// Runs work and returns what it returns. Compiling a network recurses once for every node between
// an input and the surface, with a large frame each time. Windows gives a thread 1 MB of stack and
// an application decides that, not this plugin, and oneTBB's workers have 4 MB on Linux, so on both
// the work runs on a thread of its own.
bool runOnDeepStack(const std::function<bool()>& work);

}  // namespace ucr
