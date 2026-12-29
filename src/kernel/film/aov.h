// Gathers a path's AOVs (aov_types.h): the first surface's guides, Cryptomatte ids, and light
// path expressions.
//
// An expression's state goes along the path with a colour weight. A bounce scatters by diffuse
// and by glossy lobes at once, so where the two lead an expression to different states, each
// state gets the share its lobes have of the throughput. That is exact while one of them matches
// nothing more, and for the first bounce that splits an expression in two; a path already in two
// states picks one of the lobes and weighs it up. The image is the same with and without this.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/film/aov_types.h"
#include "kernel/util/math.h"
#include "kernel/util/random.h"

#if defined(__METAL_VERSION__)
constant bool ucr_feature_aovs_fc [[function_constant(10)]];
constant bool ucr_feature_aovs =
    is_function_constant_defined(ucr_feature_aovs_fc) ? ucr_feature_aovs_fc : false;
#else
// Every function that asks has the pixel's; a frame without AOVs has no table.
#ifndef ucr_feature_aovs
#define ucr_feature_aovs (aov.frame != nullptr)
#endif
#endif

#define UCR_LPE_LOBES_ALL 0u
#define UCR_LPE_LOBES_DIFFUSE 1u
#define UCR_LPE_LOBES_REST 2u

struct UcrLpePaths
{
    // Two states an expression, and each one's weight; state 0 is dead.
    uint16_t state[UCR_MAX_LPES * 2];
    float weight[UCR_MAX_LPES * 2][3];
    // The lobes the path's last scattering kept in each: a light may weigh them differently.
    uint16_t lobes[UCR_MAX_LPES * 2];
};

// The film of one pixel, and the state of the path being traced.
struct UcrAovPixel
{
    ucr_constant UcrAovFrame* frame;
    uint32_t pixel;
    UcrLpePaths lpe;

    ucr_global float* channel(uint32_t c) ucr_method
    {
        return frame->film + (size_t(pixel) * frame->channelCount + c) * 4u;
    }

    void clear() ucr_method
    {
        ucr_global float* film = channel(0);
        for (uint32_t i = 0; i < frame->channelCount * 4u; ++i)
            film[i] = 0.0f;
        ucr_global UcrCryptoSlot* slots = cryptoSlots(0);
        for (uint32_t i = 0; i < frame->cryptoLayers * UCR_CRYPTO_SLOTS; ++i)
        {
            slots[i].id = 0u;
            slots[i].weight = 0.0f;
        }
    }

    // All but what only the first sample writes.
    void clearAverages() ucr_method
    {
        for (uint32_t c = 0; c < frame->channelCount; ++c)
            if (!UCR_AOV_FIRST_SAMPLE_ONLY(frame->channels[c].type))
                for (uint32_t i = 0; i < 4u; ++i)
                    channel(c)[i] = 0.0f;
        ucr_global UcrCryptoSlot* slots = cryptoSlots(0);
        for (uint32_t i = 0; i < frame->cryptoLayers * UCR_CRYPTO_SLOTS; ++i)
        {
            slots[i].id = 0u;
            slots[i].weight = 0.0f;
        }
    }

    ucr_global UcrCryptoSlot* cryptoSlots(uint32_t layer) ucr_method
    {
        return frame->crypto + (size_t(pixel) * frame->cryptoLayers + layer) * UCR_CRYPTO_SLOTS;
    }

    // Counts a sample that hit an instance. Ids past the last slot are left out.
    void addCrypto(uint32_t instance) ucr_method
    {
        uint32_t layer = 0;
        for (uint32_t k = 0; k < UCR_CRYPTO_LAYERS; ++k)
        {
            if ((frame->cryptoMask >> k & 1u) == 0u)
                continue;
            ucr_global UcrCryptoSlot* slots = cryptoSlots(layer++);
            const uint32_t id = frame->cryptoIds[instance * UCR_CRYPTO_LAYERS + k];
            if (id == 0u)
                continue;
            for (uint32_t i = 0; i < UCR_CRYPTO_SLOTS; ++i)
            {
                if (slots[i].id != id && slots[i].id != 0u)
                    continue;
                slots[i].id = id;
                slots[i].weight += 1.0f;
                break;
            }
        }
    }

    // Every expression's light is exposed as the image is: its weight starts as the camera's exposure.
    void beginPath(float exposure) ucr_method
    {
        for (uint32_t i = 0; i < frame->lpeCount; ++i)
        {
            lpe.state[i * 2u] = uint16_t(frame->lpeStart[i]);
            lpe.state[i * 2u + 1u] = 0u;
            lpe.lobes[i * 2u] = lpe.lobes[i * 2u + 1u] = UCR_LPE_LOBES_ALL;
            for (uint32_t k = 0; k < 3u; ++k)
                lpe.weight[i * 2u][k] = exposure;
        }
    }

    // Coverage in every expression's alpha, so that they composite as the image does.
    void endPath(float alpha) ucr_method
    {
        for (uint32_t i = 0; i < frame->lpeCount; ++i)
            channel(frame->lpeChannel[i])[3] += alpha;
    }

    uint32_t next(uint32_t state, uint32_t event) ucr_method
    {
        return frame->lpeNext[state * UCR_LPE_EVENTS + event];
    }

    void addTo(uint32_t expression, ucr_float3 c) ucr_method
    {
        if (!(isfinite(c.x) && isfinite(c.y) && isfinite(c.z)))
            return;
        ucr_global float* film = channel(frame->lpeChannel[expression]);
        film[0] += c.x;
        film[1] += c.y;
        film[2] += c.z;
    }

    ucr_float3 weightOf(uint32_t branch) ucr_method
    {
        return ucr_make_float3(lpe.weight[branch][0], lpe.weight[branch][1], lpe.weight[branch][2]);
    }

    // Light the path reached: end is the UCR_LPE_END_* bit of what gave it.
    void add(ucr_float3 c, uint32_t end) ucr_method
    {
        for (uint32_t i = 0; i < frame->lpeCount; ++i)
            for (uint32_t b = i * 2u; b < i * 2u + 2u; ++b)
                if ((frame->lpeAccept[lpe.state[b]] & end) != 0u)
                    addTo(i, c * weightOf(b));
    }

    // A light sampled from the surface the path is at, through its diffuse and glossy lobes.
    void addSampled(ucr_float3 diffuse, ucr_float3 glossy, bool transmitted, uint32_t end) ucr_method
    {
        const uint32_t d = transmitted ? UCR_LPE_TRANSMIT_DIFFUSE : UCR_LPE_REFLECT_DIFFUSE;
        for (uint32_t i = 0; i < frame->lpeCount; ++i)
            for (uint32_t b = i * 2u; b < i * 2u + 2u; ++b)
            {
                const uint32_t state = lpe.state[b];
                if (state == 0u)
                    continue;
                ucr_float3 c = ucr_make_float3(0.0f, 0.0f, 0.0f);
                if ((frame->lpeAccept[next(state, d)] & end) != 0u)
                    c += diffuse;
                if ((frame->lpeAccept[next(state, d + 1u)] & end) != 0u)
                    c += glossy;
                if (c.x != 0.0f || c.y != 0.0f || c.z != 0.0f)
                    addTo(i, c * weightOf(b));
            }
    }

    void scatterInVolume() ucr_method
    {
        for (uint32_t b = 0; b < frame->lpeCount * 2u; ++b)
        {
            lpe.state[b] = uint16_t(next(lpe.state[b], UCR_LPE_VOLUME));
            lpe.lobes[b] = UCR_LPE_LOBES_ALL;
        }
    }

    void weigh(uint32_t branch, uint32_t state, uint32_t lobes, ucr_float3 w) ucr_method
    {
        lpe.state[branch] = uint16_t(state);
        lpe.lobes[branch] = uint16_t(lobes);
        lpe.weight[branch][0] = w.x;
        lpe.weight[branch][1] = w.y;
        lpe.weight[branch][2] = w.z;
    }

    // The path scattered at a surface: diffuse is the share of its throughput that its diffuse
    // lobes carry, the rest is glossy, or specular when the direction came from a delta lobe.
    void scatter(ucr_float3 diffuse, bool specular, bool transmitted, float u) ucr_method
    {
        const uint32_t d = transmitted ? UCR_LPE_TRANSMIT_DIFFUSE : UCR_LPE_REFLECT_DIFFUSE;
        const uint32_t g = d + (specular ? 2u : 1u);
        const ucr_float3 rest = ucr_make_float3(1.0f, 1.0f, 1.0f) - diffuse;
        const bool onlyRest = !(diffuse.x > 0.0f || diffuse.y > 0.0f || diffuse.z > 0.0f);
        const bool onlyDiffuse = !(rest.x > 0.0f || rest.y > 0.0f || rest.z > 0.0f);
        for (uint32_t i = 0; i < frame->lpeCount; ++i)
            for (uint32_t k = 0; k < 2u; ++k)
            {
                const uint32_t b = i * 2u + k, other = i * 2u + 1u - k;
                const uint32_t state = lpe.state[b];
                if (state == 0u)
                    continue;
                const uint32_t toDiffuse = next(state, d), toRest = next(state, g);
                const ucr_float3 w = weightOf(b);
                if (toDiffuse == toRest)
                {
                    lpe.state[b] = uint16_t(toRest);
                    lpe.lobes[b] = UCR_LPE_LOBES_ALL;
                }
                else if (toDiffuse == 0u || onlyRest)
                    weigh(b, toRest, UCR_LPE_LOBES_REST, w * rest);
                else if (toRest == 0u || onlyDiffuse)
                    weigh(b, toDiffuse, UCR_LPE_LOBES_DIFFUSE, w * diffuse);
                else if (lpe.state[other] == 0u)
                {
                    weigh(b, toDiffuse, UCR_LPE_LOBES_DIFFUSE, w * diffuse);
                    weigh(other, toRest, UCR_LPE_LOBES_REST, w * rest);
                    break;
                }
                else
                {
                    const float p = clamp(ucr_luminance(diffuse), 0.05f, 0.95f);
                    if (u < p)
                        weigh(b, toDiffuse, UCR_LPE_LOBES_DIFFUSE, w * diffuse * (1.0f / p));
                    else
                        weigh(b, toRest, UCR_LPE_LOBES_REST, w * rest * (1.0f / (1.0f - p)));
                }
            }
    }
};
