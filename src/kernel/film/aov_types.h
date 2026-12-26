// AOVs beyond colour, depth and ids: what the film holds for them, shared by the host and every
// backend (docs/ARCHITECTURE.md §9). Only the UCR_FEATURE_AOVS variant of the path tracer reads
// any of this, so an image without them costs what it did.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/integrator/survivors.h"

// What a channel holds: four floats a pixel. Averages are over the pixel's samples, the others
// are its first sample's, which goes through the pixel centre.
#define UCR_AOV_NORMAL 0u           // world space, towards the viewer; average
#define UCR_AOV_NEYE 1u             // camera space; average
#define UCR_AOV_PEYE 2u             // position in camera space
#define UCR_AOV_CAMERA_DEPTH 3u     // distance along the camera's axis
#define UCR_AOV_ALBEDO 4u           // diffuse and specular; average
#define UCR_AOV_DIFFUSE_ALBEDO 5u   // average
#define UCR_AOV_SPECULAR_ALBEDO 6u  // average
#define UCR_AOV_ROUGHNESS 7u        // average
#define UCR_AOV_PRIMVAR 8u          // param: its name id
#define UCR_AOV_LPE 9u              // param: the light path expression's index; average
#define UCR_AOV_SAMPLE_COUNT 10u    // made when the film is read
// What denoisers are guided by: albedo and normal, but a mirror's or clear glass' are of what it shows.
#define UCR_AOV_DENOISE_ALBEDO 11u  // average
#define UCR_AOV_DENOISE_NORMAL 12u  // average
#define UCR_AOV_FIRST_SAMPLE_ONLY(type) \
    ((type) == UCR_AOV_PEYE || (type) == UCR_AOV_CAMERA_DEPTH || (type) == UCR_AOV_PRIMVAR)

#define UCR_MAX_AOVS 32u

// Light path expressions (core/lpe.h compiles them) are one automaton over the events of a
// path, its states shared out among the expressions; state 0 matches nothing more. Events
// inside a path:
#define UCR_LPE_REFLECT_DIFFUSE 0u
#define UCR_LPE_REFLECT_GLOSSY 1u
#define UCR_LPE_REFLECT_SPECULAR 2u
#define UCR_LPE_TRANSMIT_DIFFUSE 3u
#define UCR_LPE_TRANSMIT_GLOSSY 4u
#define UCR_LPE_TRANSMIT_SPECULAR 5u
#define UCR_LPE_VOLUME 6u
#define UCR_LPE_EVENTS 7u
// And what ends one, a bit each in a state's accept mask: glowing geometry, the lights of a
// light group, the domes of a light group. Group 0 is the lights without a group.
#define UCR_LPE_LIGHT_GROUPS 15u
#define UCR_LPE_END_EMISSION 0x1u
#define UCR_LPE_END_LIGHT(group) (0x2u << (group))
#define UCR_LPE_END_DOME(group) (0x10000u << (group))
#define UCR_MAX_LPES 16u

// Cryptomatte: each layer keeps this many ids a pixel with the samples that hit each. The
// layers are objects, materials and assets, in this order.
#define UCR_CRYPTO_LAYERS 3u
#define UCR_CRYPTO_SLOTS 8u
// Logarithmic energy cascades for asymptotically unbiased firefly re-weighting (Zirr et al. 2018).
#define UCR_FIREFLY_CASCADES 5u

struct UcrCryptoSlot
{
    uint32_t id;  // a hash of the name, also a finite float; 0 is an empty slot
    float weight;
};

struct UcrAovChannel
{
    uint32_t type;
    uint32_t param;
};

struct UcrAovFrame
{
    UCR_MUTABLE_PTR(float) film;             // channelCount * 4 a pixel
    UCR_MUTABLE_PTR(UcrCryptoSlot) crypto;   // cryptoLayers * UCR_CRYPTO_SLOTS a pixel
    UCR_MUTABLE_PTR(ucr_float4) cascades;    // optional firefly re-weighting cascades (film.h)
    UCR_PTR(uint32_t) cryptoIds;             // UCR_CRYPTO_LAYERS an instance
    UCR_PTR(uint16_t) lpeNext;               // UCR_LPE_EVENTS a state
    UCR_PTR(uint32_t) lpeAccept;             // a state's UCR_LPE_END_* bits
    UCR_MUTABLE_PTR(UcrSurvivor) survivors;  // with UCR_BENCH_SURVIVORS (kernel/integrator/survivors.h)
    UCR_MUTABLE_PTR(uint32_t) survivorNumbers;
    uint32_t channelCount;
    uint32_t lpeCount;
    uint32_t cryptoMask;    // bit k: layer k is wanted
    uint32_t cryptoLayers;  // how many are
    float worldToView[16];  // for row vectors, row-major
    uint32_t lpeStart[UCR_MAX_LPES];    // each expression's state after the camera
    uint32_t lpeChannel[UCR_MAX_LPES];  // and the channel it adds to
    UcrAovChannel channels[UCR_MAX_AOVS];
};
