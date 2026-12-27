// Volumes (docs/ARCHITECTURE.md §4.7): what light meets between surfaces, where a medium is in
// bricks of 8 voxels a side, each with the most it takes out of a ray anywhere (its majorant).
// Rays are tracked through them by Woodcock's method brick by brick, through all those that overlap
// at once: the distance to a collision is drawn, or the share of light that gets through estimated.
#pragma once

#include "kernel/compat/compat.h"
#include "kernel/scene/scene_types.h"
#include "kernel/util/math.h"

#if defined(__METAL_VERSION__)
constant bool ucr_feature_volumes_fc [[function_constant(13)]];
constant bool ucr_feature_volumes = is_function_constant_defined(ucr_feature_volumes_fc) ? ucr_feature_volumes_fc : true;
#else
#ifndef ucr_feature_volumes
#define ucr_feature_volumes true
#endif
#endif

// Volumes a ray is tracked through at one place; more that overlap there are left out.
#define UCR_VOLUME_OVERLAP 4u
// Steps of a ray, bricks and collisions together, after which nothing is let through.
#define UCR_VOLUME_STEPS 8192u

// Random numbers for the collisions on the way: there may be any number, and a low-discrepancy
// sequence has nothing to give them (PCG, O'Neill 2014).
struct UcrVolumeRng
{
    uint32_t state;

    float next() ucr_method
    {
        state = state * 747796405u + 2891336453u;
        const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return float(((word >> 22u) ^ word) >> 8u) * (1.0f / 16777216.0f);
    }
};

// The volumes along a piece of a ray, from where it starts to end, in each one's voxels.
struct UcrVolumeWalk
{
    uint32_t count;
    uint32_t id[UCR_VOLUME_OVERLAP];
    ucr_float3 origin[UCR_VOLUME_OVERLAP];
    ucr_float3 direction[UCR_VOLUME_OVERLAP];
    float enter[UCR_VOLUME_OVERLAP];
    float leave[UCR_VOLUME_OVERLAP];
    float end;
};

ucr_device_fn float ucr_max3(ucr_float3 v)
{
    return max(max(v.x, v.y), v.z);
}

ucr_device_fn void ucr_volume_slab(float o, float d, float size, ucr_private float& t0, ucr_private float& t1)
{
    if (fabs(d) < 1e-20f)
    {
        if (o < 0.0f || o > size)
            t1 = -1.0f;
        return;
    }
    const float a = -o / d, b = (size - o) / d;
    t0 = max(t0, min(a, b));
    t1 = min(t1, max(a, b));
}

// The volumes between from and tMax, up to where more of them begin than fit. Those whose linkMask
// has nothing of mask are not there.
ucr_device_fn UcrVolumeWalk ucr_volume_gather(ucr_global const UcrVolumeGpu* volumes, uint32_t volumeCount,
                                              ucr_float3 origin, ucr_float3 direction, float from, float tMax,
                                              uint32_t mask)
{
    UcrVolumeWalk walk;
    walk.count = 0u;
    walk.end = tMax;
    for (uint32_t v = 0; v < volumeCount; ++v)
    {
        const UcrVolumeGpu volume = volumes[v];
        if ((volume.linkMask & mask) == 0u)
            continue;
        const ucr_private float* m = volume.worldToGrid;
        const ucr_float3 o = ucr_make_float3(m[0] * origin.x + m[1] * origin.y + m[2] * origin.z + m[3],
                                             m[4] * origin.x + m[5] * origin.y + m[6] * origin.z + m[7],
                                             m[8] * origin.x + m[9] * origin.y + m[10] * origin.z + m[11]);
        const ucr_float3 d = ucr_make_float3(m[0] * direction.x + m[1] * direction.y + m[2] * direction.z,
                                             m[4] * direction.x + m[5] * direction.y + m[6] * direction.z,
                                             m[8] * direction.x + m[9] * direction.y + m[10] * direction.z);
        float t0 = from, t1 = tMax;
        ucr_volume_slab(o.x, d.x, float(volume.bricks[0] * 8u), t0, t1);
        ucr_volume_slab(o.y, d.y, float(volume.bricks[1] * 8u), t0, t1);
        ucr_volume_slab(o.z, d.z, float(volume.bricks[2] * 8u), t0, t1);
        if (!(t0 < t1) || t0 >= walk.end)
            continue;
        uint32_t at = walk.count;
        if (walk.count == UCR_VOLUME_OVERLAP)
        {
            // Full: the one that begins last waits for the next piece.
            at = 0u;
            for (uint32_t k = 1; k < UCR_VOLUME_OVERLAP; ++k)
                if (walk.enter[k] > walk.enter[at])
                    at = k;
            if (walk.enter[at] <= t0)
            {
                walk.end = t0;
                continue;
            }
            walk.end = walk.enter[at];
        }
        else
            ++walk.count;
        walk.id[at] = v;
        walk.origin[at] = o;
        walk.direction[at] = d;
        walk.enter[at] = t0;
        walk.leave[at] = t1;
    }
    if (walk.end <= from)
    {
        walk.end = tMax;
        for (uint32_t k = 0; k < walk.count; ++k)
            walk.end = min(walk.end, walk.leave[k]);
    }
    return walk;
}

// The majorant of all volumes at t together, and how far it holds.
ucr_device_fn float ucr_volume_majorant(ucr_global const UcrVolumeGpu* volumes, ucr_private UcrVolumeWalk& walk,
                                        float t, ucr_private float& until)
{
    float sum = 0.0f;
    until = walk.end;
    for (uint32_t k = 0; k < walk.count; ++k)
    {
        if (t >= walk.leave[k])
            continue;
        if (t < walk.enter[k])
        {
            until = min(until, walk.enter[k]);
            continue;
        }
        const UcrVolumeGpu volume = volumes[walk.id[k]];
        const ucr_float3 o = walk.origin[k], d = walk.direction[k];
        // A thousandth of a voxel on, for the brick after a boundary rather than the one before.
        const float nudge = max(1e-3f, 1e-6f * ucr_max3(ucr_make_float3(fabs(o.x), fabs(o.y), fabs(o.z)))) /
                            max(ucr_max3(ucr_make_float3(fabs(d.x), fabs(d.y), fabs(d.z))), 1e-30f);
        const ucr_float3 p = o + d * (t + nudge);
        const float cx = clamp(floor(p.x * 0.125f), 0.0f, float(volume.bricks[0] - 1u));
        const float cy = clamp(floor(p.y * 0.125f), 0.0f, float(volume.bricks[1] - 1u));
        const float cz = clamp(floor(p.z * 0.125f), 0.0f, float(volume.bricks[2] - 1u));
        float out = walk.leave[k];
        if (fabs(d.x) > 1e-20f)
            out = min(out, ((d.x > 0.0f ? cx + 1.0f : cx) * 8.0f - o.x) / d.x);
        if (fabs(d.y) > 1e-20f)
            out = min(out, ((d.y > 0.0f ? cy + 1.0f : cy) * 8.0f - o.y) / d.y);
        if (fabs(d.z) > 1e-20f)
            out = min(out, ((d.z > 0.0f ? cz + 1.0f : cz) * 8.0f - o.z) / d.z);
        until = min(until, max(out, t + nudge));
        const uint32_t cell = uint32_t(cx) + volume.bricks[0] * (uint32_t(cy) + volume.bricks[1] * uint32_t(cz));
        sum += volume.majorants[cell];
    }
    return sum;
}

// One channel at a place within a brick, between its voxels.
ucr_device_fn float ucr_volume_channel(ucr_global const uint16_t* brick, uint32_t channel, uint32_t corner, ucr_float3 f)
{
    ucr_global const uint16_t* v = brick + channel * UCR_VOLUME_BRICK_VALUES + corner;
    const float a = mix(mix(ucr_half(v[0]), ucr_half(v[1]), f.x), mix(ucr_half(v[9]), ucr_half(v[10]), f.x), f.y);
    const float b = mix(mix(ucr_half(v[81]), ucr_half(v[82]), f.x), mix(ucr_half(v[90]), ucr_half(v[91]), f.x), f.y);
    return mix(a, b, f.z);
}

// What a medium does over a unit of length at one place: what it takes out of a ray, how much of
// that it scatters, and what it glows with.
struct UcrMedium
{
    ucr_float3 extinction;
    ucr_float3 scattering;
    ucr_float3 emission;
};

// The medium of volume k of the walk at t.
ucr_device_fn UcrMedium ucr_volume_at(UcrVolumeGpu volume, ucr_float3 p)
{
    UcrMedium medium;
    medium.extinction = medium.scattering = medium.emission = ucr_make_float3(0.0f, 0.0f, 0.0f);
    const float cx = clamp(floor(p.x * 0.125f), 0.0f, float(volume.bricks[0] - 1u));
    const float cy = clamp(floor(p.y * 0.125f), 0.0f, float(volume.bricks[1] - 1u));
    const float cz = clamp(floor(p.z * 0.125f), 0.0f, float(volume.bricks[2] - 1u));
    const uint32_t cell = uint32_t(cx) + volume.bricks[0] * (uint32_t(cy) + volume.bricks[1] * uint32_t(cz));
    const uint32_t id = volume.index[cell];
    if (id == UCR_VOLUME_EMPTY)
        return medium;
    ucr_global const uint16_t* brick = volume.data + size_t(id) * volume.channels * UCR_VOLUME_BRICK_VALUES;
    const ucr_float3 at = ucr_make_float3(clamp(p.x - cx * 8.0f, 0.0f, 8.0f), clamp(p.y - cy * 8.0f, 0.0f, 8.0f),
                                          clamp(p.z - cz * 8.0f, 0.0f, 8.0f));
    const ucr_float3 low = ucr_make_float3(min(floor(at.x), 7.0f), min(floor(at.y), 7.0f), min(floor(at.z), 7.0f));
    const ucr_float3 f = at - low;
    const uint32_t corner = uint32_t(low.x) + 9u * (uint32_t(low.y) + 9u * uint32_t(low.z));
    const ucr_private float* e = volume.extinction;
    const ucr_private float* a = volume.albedo;
    const ucr_private float* l = volume.emission;
    uint32_t channel = 0u;
    if (volume.extinctionChannels == 1u)
        medium.extinction = ucr_make_float3(e[0], e[1], e[2]) * ucr_volume_channel(brick, 0u, corner, f);
    else if (volume.extinctionChannels == 3u)
        medium.extinction = ucr_make_float3(ucr_volume_channel(brick, 0u, corner, f), ucr_volume_channel(brick, 1u, corner, f),
                                            ucr_volume_channel(brick, 2u, corner, f));
    channel += volume.extinctionChannels;
    if (volume.scatteringChannels == 3u)
        medium.scattering = ucr_make_float3(ucr_volume_channel(brick, channel, corner, f),
                                            ucr_volume_channel(brick, channel + 1u, corner, f),
                                            ucr_volume_channel(brick, channel + 2u, corner, f));
    else
        medium.scattering = medium.extinction * ucr_make_float3(a[0], a[1], a[2]);
    channel += volume.scatteringChannels;
    if (volume.emissionChannels == 1u)
        medium.emission = ucr_make_float3(l[0], l[1], l[2]) * ucr_volume_channel(brick, channel, corner, f);
    else if (volume.emissionChannels == 3u)
        medium.emission = ucr_make_float3(ucr_volume_channel(brick, channel, corner, f),
                                          ucr_volume_channel(brick, channel + 1u, corner, f),
                                          ucr_volume_channel(brick, channel + 2u, corner, f));
    return medium;
}

// Volumes' light comes from all sides at a scattering point: its normal is this one.
ucr_device_fn bool ucr_is_volume_normal(ucr_float3 n)
{
    return ucr_feature_volumes && n.x == 0.0f && n.y == 0.0f && n.z == 0.0f;
}

// Henyey and Greenstein's phase function, which is its own pdf; cosine to the direction the light
// keeps to: 1 goes straight on.
ucr_device_fn float ucr_phase(float g, float cosine)
{
    const float d = max(1.0f + g * g - 2.0f * g * cosine, 1e-6f);
    return (1.0f - g * g) / (4.0f * UCR_PI * d * sqrt(d));
}

ucr_device_fn ucr_float3 ucr_phase_sample(float g, ucr_float3 forward, float u0, float u1, ucr_private float& pdf)
{
    float cosine = 1.0f - 2.0f * u0;
    if (fabs(g) > 1e-3f)
    {
        const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * u0);
        cosine = clamp((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
    }
    pdf = ucr_phase(g, cosine);
    const float sine = sqrt(max(0.0f, 1.0f - cosine * cosine)), phi = 2.0f * UCR_PI * u1;
    const ucr_float3 side = normalize(fabs(forward.x) < 0.9f ? cross(forward, ucr_make_float3(1.0f, 0.0f, 0.0f))
                                                             : cross(forward, ucr_make_float3(0.0f, 1.0f, 0.0f)));
    return side * (sine * cos(phi)) + cross(forward, side) * (sine * sin(phi)) + forward * cosine;
}

struct UcrVolumeEvent
{
    bool scattered;
    float t;
    uint32_t volume;       // that scattered it
    ucr_float3 weight;     // of the path after it, or past tMax
    ucr_float3 emitted;    // what the media on the way gave, by the throughput the path had
};

// Where between 0 and tMax a ray scatters, if it does. Colours whose extinction differs go along
// with one of them, picked by their throughput, weighted over all the picks there could have been.
// Only volumes of mask; those that are matte glow for all rays but the camera's.
ucr_device_fn UcrVolumeEvent ucr_volume_track(ucr_global const UcrVolumeGpu* volumes, uint32_t volumeCount,
                                              ucr_float3 origin, ucr_float3 direction, float tMax,
                                              ucr_float3 throughput, float u, uint32_t mask, bool camera,
                                              ucr_private UcrVolumeRng& rng)
{
    UcrVolumeEvent event;
    event.scattered = false;
    event.t = tMax;
    event.volume = 0u;
    event.weight = ucr_make_float3(1.0f, 1.0f, 1.0f);
    event.emitted = ucr_make_float3(0.0f, 0.0f, 0.0f);
    const float carried = throughput.x + throughput.y + throughput.z;
    if (!(carried > 0.0f))
        return event;
    const ucr_float3 pick = throughput * (1.0f / carried);
    const float c = rng.next();
    const uint32_t hero = c < pick.x ? 0u : (c < pick.x + pick.y ? 1u : 2u);
    ucr_float3 path = ucr_make_float3(1.0f, 1.0f, 1.0f);  // each colour's own probability so far, scaled
    float t = 0.0f;
    uint32_t steps = 0u;
    while (t < tMax)
    {
        UcrVolumeWalk walk = ucr_volume_gather(volumes, volumeCount, origin, direction, t, tMax, mask);
        if (walk.count == 0u)
            return event;
        while (t < walk.end)
        {
            if (++steps > UCR_VOLUME_STEPS)
            {
                event.weight = ucr_make_float3(0.0f, 0.0f, 0.0f);
                return event;
            }
            float until;
            const float majorant = ucr_volume_majorant(volumes, walk, t, until);
            if (!(majorant > 0.0f))
            {
                t = until;
                continue;
            }
            const float next = t - log(max(1.0f - u, 1e-9f)) / majorant;
            u = rng.next();
            if (!(next < until))
            {
                t = until;
                continue;
            }
            t = next;
            UcrMedium sum;
            sum.extinction = sum.scattering = sum.emission = ucr_make_float3(0.0f, 0.0f, 0.0f);
            float all = 0.0f;
            const float which = rng.next();
            uint32_t chosen = walk.id[0];
            bool inside = false;
            for (uint32_t k = 0; k < walk.count; ++k)
            {
                if (t < walk.enter[k] || t >= walk.leave[k])
                    continue;
                const UcrMedium medium = ucr_volume_at(volumes[walk.id[k]], walk.origin[k] + walk.direction[k] * t);
                sum.extinction += medium.extinction;
                sum.scattering += medium.scattering;
                if (!camera || (volumes[walk.id[k]].flags & UCR_INSTANCE_MATTE) == 0u)
                    sum.emission += medium.emission;
                if (!inside)
                    chosen = walk.id[k];
                inside = true;
                // Whose phase function scatters it, by what each scatters.
                const float share = ucr_luminance(medium.scattering);
                all += share;
                if (share > 0.0f && (which * all < share || all == share))
                    chosen = walk.id[k];
            }
            const ucr_float3 before = path * (1.0f / max(dot(pick, path), 1e-30f));
            event.emitted += throughput * before * sum.emission * (1.0f / majorant);
            const ucr_float3 real = sum.extinction * (1.0f / majorant);
            const float p = hero == 0u ? real.x : (hero == 1u ? real.y : real.z);
            if (rng.next() < p)
            {
                const ucr_float3 here = path * real;
                event.weight = path * sum.scattering * (1.0f / (majorant * max(dot(pick, here), 1e-30f)));
                event.scattered = true;
                event.t = t;
                event.volume = chosen;
                return event;
            }
            path = path * ucr_make_float3(max(1.0f - real.x, 0.0f), max(1.0f - real.y, 0.0f), max(1.0f - real.z, 0.0f));
            path = path * (1.0f / max(ucr_max3(path), 1e-30f));
            event.weight = path * (1.0f / max(dot(pick, path), 1e-30f));
        }
        t = max(t, walk.end);
    }
    return event;
}

// The share of light that gets from 0 to tMax, on average.
ucr_device_fn ucr_float3 ucr_volume_transmittance(ucr_global const UcrVolumeGpu* volumes, uint32_t volumeCount,
                                                  ucr_float3 origin, ucr_float3 direction, float tMax,
                                                  ucr_private UcrVolumeRng& rng)
{
    ucr_float3 through = ucr_make_float3(1.0f, 1.0f, 1.0f);
    float t = 0.0f;
    uint32_t steps = 0u;
    while (t < tMax)
    {
        UcrVolumeWalk walk = ucr_volume_gather(volumes, volumeCount, origin, direction, t, tMax, UCR_LINK_ALL);
        if (walk.count == 0u)
            return through;
        while (t < walk.end)
        {
            if (++steps > UCR_VOLUME_STEPS)
                return ucr_make_float3(0.0f, 0.0f, 0.0f);
            float until;
            const float majorant = ucr_volume_majorant(volumes, walk, t, until);
            if (!(majorant > 0.0f))
            {
                t = until;
                continue;
            }
            const float next = t - log(max(1.0f - rng.next(), 1e-9f)) / majorant;
            if (!(next < until))
            {
                t = until;
                continue;
            }
            t = next;
            ucr_float3 extinction = ucr_make_float3(0.0f, 0.0f, 0.0f);
            for (uint32_t k = 0; k < walk.count; ++k)
                if (t >= walk.enter[k] && t < walk.leave[k])
                    extinction += ucr_volume_at(volumes[walk.id[k]], walk.origin[k] + walk.direction[k] * t).extinction;
            const ucr_float3 real = extinction * (1.0f / majorant);
            through = through * ucr_make_float3(max(1.0f - real.x, 0.0f), max(1.0f - real.y, 0.0f), max(1.0f - real.z, 0.0f));
            // Little light left: half the time it is dropped, else it counts twice.
            if (ucr_max3(through) < 0.1f)
            {
                if (rng.next() < 0.5f || !(ucr_max3(through) > 0.0f))
                    return ucr_make_float3(0.0f, 0.0f, 0.0f);
                through = through * 2.0f;
            }
        }
        t = max(t, walk.end);
    }
    return through;
}
