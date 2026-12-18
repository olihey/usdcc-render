// Film layout shared by the host and every backend.
#pragma once

#include "kernel/compat/compat.h"

// Values the film is cleared to where nothing is hit, as Hydra expects them: depth is
// clip-space, so the far plane is 1; ids are -1.
#define UCR_FILM_CLEAR_DEPTH 1.0f
#define UCR_FILM_CLEAR_ID (-1)

// Parameters of the fill kernel. Rows are stored bottom-up, as Hydra's render buffers are.
struct UcrFilmFillParams
{
    float color[4];
    uint32_t width;
    uint32_t height;
    uint32_t pad0;
    uint32_t pad1;
};
