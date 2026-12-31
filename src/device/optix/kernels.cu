// The kernels as OptiX programs: the twin of device/metal/kernels.metal. One ray generation
// program runs the megakernel for a pixel; rays are optixTraverse on a hit object, which needs no
// closest-hit or miss program, because the kernels read the surface themselves from the hit's
// indices. The plain kernels of a frame (guiding, adaptive sampling, re-weighting) are ray
// generation programs too, launched on their own.
#include <optix.h>

#include "kernel/material/material_types.h"

// What a scene and a frame use (UCR_FEATURE_*), which Metal's kernels have as function constants.
// UCR_OPTIX_FEATURES=<bits>: the kernels are compiled for those alone, by NVRTC where the image is
// rendered (kernel_compiler.h). UCR_OPTIX_BOUND_FEATURES: they are for every scene and read the
// bits from the launch parameters, which a pipeline can bind to one value (optix_pipeline.h): the
// film's kernels that come with the plugin. With neither, every feature is there.
// Ahead of every header of the kernels, the launch parameters' among them: each has its own switch
// where none is defined yet.
#if defined(UCR_OPTIX_FEATURES) || defined(UCR_OPTIX_BOUND_FEATURES)
#ifdef UCR_OPTIX_FEATURES
#define UCR_OPTIX_HAS(bit) (((UCR_OPTIX_FEATURES) & (bit)) != 0u)
#else
static __forceinline__ __device__ unsigned long long ucr_optix_features();  // of ucr_launch, below
#define UCR_OPTIX_HAS(bit) ((ucr_optix_features() & (bit)) != 0u)
#endif
#define ucr_feature_coat_fuzz UCR_OPTIX_HAS(UCR_FEATURE_COAT_FUZZ)
#define ucr_feature_dispersion UCR_OPTIX_HAS(UCR_FEATURE_DISPERSION)
#define ucr_feature_translucency UCR_OPTIX_HAS(UCR_FEATURE_TRANSLUCENCY)
#define ucr_feature_metallic UCR_OPTIX_HAS(UCR_FEATURE_METALLIC)
#define ucr_feature_wavelengths UCR_OPTIX_HAS(UCR_FEATURE_WAVELENGTHS)
#define ucr_feature_local_lights UCR_OPTIX_HAS(UCR_FEATURE_LOCAL_LIGHTS)
#define ucr_feature_dome_texture UCR_OPTIX_HAS(UCR_FEATURE_DOME_TEXTURE)
#define ucr_feature_emitters UCR_OPTIX_HAS(UCR_FEATURE_EMITTERS)
#define ucr_feature_cutouts UCR_OPTIX_HAS(UCR_FEATURE_CUTOUTS)
#define ucr_feature_curves UCR_OPTIX_HAS(UCR_FEATURE_CURVES)
#define ucr_feature_motion UCR_OPTIX_HAS(UCR_FEATURE_MOTION)
#define ucr_feature_volumes UCR_OPTIX_HAS(UCR_FEATURE_VOLUMES)
#define ucr_feature_light_type(type) UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_TYPE(type))
#define ucr_feature_light_shaping UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_SHAPING)
#define ucr_feature_light_links UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_LINKS)
#define ucr_feature_camera_visibility UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_LINKS)
#define ucr_feature_light_response UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_RESPONSE)
#define ucr_feature_solids UCR_OPTIX_HAS(UCR_FEATURE_SOLIDS)
#define ucr_feature_hair UCR_OPTIX_HAS(UCR_FEATURE_HAIR)
#define ucr_feature_medium UCR_OPTIX_HAS(UCR_FEATURE_MEDIUM)
#define ucr_feature_composites UCR_OPTIX_HAS(UCR_FEATURE_COMPOSITES)
#define ucr_feature_nested UCR_OPTIX_HAS(UCR_FEATURE_NESTED)
#define ucr_feature_lens UCR_OPTIX_HAS(UCR_FEATURE_LENS)
#define ucr_feature_light_choice UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_CHOICE)
#define ucr_feature_few_emitters UCR_OPTIX_HAS(UCR_FEATURE_FEW_EMITTERS)
#define ucr_feature_material_code UCR_OPTIX_HAS(UCR_FEATURE_MATERIAL_CODE)
#define ucr_feature_light_walk UCR_OPTIX_HAS(UCR_FEATURE_LIGHT_WALK)
// A scene's own kernels are for frames with AOVs or for those without (OptixDevice::variant), and do
// not look: with a frame that may be null carried across the traces, OptiX 621.47 compiled kernels that
// took it for null in some samples, whose light was then in no AOV.
#if defined(UCR_OPTIX_FEATURES) && !defined(UCR_OPTIX_INTERACTIVE_PROGRAMS)
#define ucr_feature_aovs UCR_OPTIX_HAS(UCR_FEATURE_AOVS)
#else
#define ucr_feature_aovs (UCR_OPTIX_HAS(UCR_FEATURE_AOVS) && aov.frame != nullptr)
#endif
#define ucr_feature_guiding (UCR_OPTIX_HAS(UCR_FEATURE_GUIDING) && scene.guide.keys != nullptr)
#define ucr_feature_reuse (UCR_OPTIX_HAS(UCR_FEATURE_REUSE) && scene.reuse.now != nullptr)
#define ucr_feature_cache (UCR_OPTIX_HAS(UCR_FEATURE_CACHE) && scene.cache.parameters != nullptr)
#define ucr_feature_interactive \
    (UCR_OPTIX_HAS(UCR_FEATURE_INTERACTIVE) && (params.flags & UCR_FRAME_INTERACTIVE) != 0u)
#endif
// The fast BSDF or the reference one (kernel/closure/bsdf.h): the kernels compiled for a scene hold
// the one that was asked for, the fast one for the kinds of the scene's materials (UCR_BSDF_KINDS,
// kernel_compiler.h). Those for every scene hold the reference, which renders the same while a
// scene's own are compiled.
#if defined(UCR_OPTIX_FEATURES) && ((UCR_OPTIX_FEATURES) & UCR_FEATURE_FAST_BSDF) != 0u
#define UCR_BSDF_ONE 1
#else
#define UCR_BSDF_ONE 0
#endif
// A scene's own kernels have no debug views: the ones for every scene render those (OptixDevice::render).
#ifdef UCR_OPTIX_FEATURES
#define ucr_feature_debug_views false
#endif
// A launch is a path a thread (UcrOptixLaunch::together).
#define ucr_film_one_path true
#ifndef ucr_feature_solids
#define ucr_feature_solids true
#endif

#include "device/optix/launch.h"

extern "C" {
__constant__ UcrOptixLaunch ucr_launch;
}

#ifdef UCR_OPTIX_BOUND_FEATURES
static __forceinline__ __device__ unsigned long long ucr_optix_features()
{
    return ucr_launch.features;
}
#endif

#ifdef UCR_DEVICE_CALLS
// What a called function is given for the scene (kernel/integrator/path_trace.h): the time, which
// the film sets for each sample. Everything else of it is in the launch parameters.
typedef float UcrSceneKey;
static __forceinline__ __device__ UcrSceneKey ucr_scene_key(const UcrSceneView& scene)
{
    return scene.time;
}
static __forceinline__ __device__ UcrSceneView ucr_scene_of(UcrSceneKey key)
{
    UcrSceneView scene = ucr_launch.scene;
    scene.time = key;
    return scene;
}
static __forceinline__ __device__ const UcrFrameParams& ucr_called_params()
{
    return ucr_launch.frame;
}
static __forceinline__ __device__ UcrOptixTextures ucr_called_textures()
{
    return ucr_launch.textures;
}
#endif

#ifdef UCR_OPTIX_FEATURES
#define ucr_may_have(bits) UCR_OPTIX_HAS(bits)
// A hit is a call (ucr_shade_hit) where a closure is one. Around closures that are not, the call costs
// more than it saves: up to a quarter of a sample.
#if UCR_BSDF_ONE && defined(UCR_CLOSURES_CALLED) && !UCR_CLOSURES_CALLED
#define UCR_HIT_CALLED 0u  // the scene's are inlined, large as they are
#elif UCR_BSDF_ONE
#define UCR_HIT_CALLED                                                                                            \
    ((UCR_BSDF_KIND_0 | UCR_BSDF_KIND_1 | UCR_BSDF_KIND_2 | UCR_BSDF_KIND_3 | UCR_BSDF_KIND_4 | UCR_BSDF_KIND_5 | \
      UCR_BSDF_KIND_6 | UCR_BSDF_KIND_7) &                                                                        \
     UCR_PARTS_LARGE)
#else
#define UCR_HIT_CALLED ((UCR_OPTIX_FEATURES) & (UCR_FEATURE_COAT_FUZZ | UCR_FEATURE_TRANSLUCENCY))
#endif
#if UCR_HIT_CALLED != 0u
#define ucr_device_hit_fn ucr_device_call_fn
#endif
#endif

// The programs of the scene's materials, a function for each (device/optix/material_programs.h, which writes
// the header). Called where the hit is: as a part of it, and of the opacity again, they made some kernels
// so large that NVRTC left the small functions of every closure as calls, and a sample took a third longer.
// Where the hit is not called they are part of it, which is up to three times as fast.
#ifdef UCR_SCENE_PROGRAMS
#include "device/optix/scene_programs.h"
#define ucr_feature_footprints (UCR_SCENE_IMAGES != 0)
#define UCR_SCENE_PROGRAMS_CALLED (UCR_HIT_CALLED != 0u)
#endif

#include "kernel/film/film.h"
#include "kernel/integrator/interactive.h"
#include "kernel/integrator/solids.h"

// OptiX 9.1 reads these two from a hit object with an asm statement that is not volatile and has
// no inputs, which lets the compiler take one value for every traversal of a path or move the read
// ahead of the traversal (faceted normals, surfaces in the wrong place); its other hit object
// getters are volatile, and so are these.
__forceinline__ __device__ float2 ucr_hit_barycentrics()
{
    float b1, b2;
    asm volatile("call (%0, %1), _optix_hitobject_get_triangle_barycentrics, ();" : "=f"(b1), "=f"(b2) :);
    return make_float2(b1, b2);
}

__forceinline__ __device__ float ucr_hit_curve_parameter()
{
    float u;
    asm volatile("call (%0), _optix_hitobject_get_curve_parameter, ();" : "=f"(u) :);
    return u;
}

struct OptixTracer
{
    OptixTraversableHandle scene;
    OptixTraversableHandle solids;  // the points and curves a ray can start inside (optix_accel.h)
    float time;

    UcrHit intersect(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask = UCR_LINK_ALL)
    {
        traverse(scene, origin, direction, tMax, mask, 0u);
        reorder();
        return nearest(origin, direction, tMax, mask);
    }

    // For the steps of a walk inside a material, whose threads all do the same whatever they hit; those
    // that are out of it are sorted then. Without that, what they shade next took three times as long.
    UcrHit intersectUnsorted(ucr_float3 origin, ucr_float3 direction, float tMax)
    {
        traverse(scene, origin, direction, tMax, UCR_LINK_ALL, 0u);
        return nearest(origin, direction, tMax, UCR_LINK_ALL);
    }
    void sort(ucr_private UcrHit& hit)
    {
        reorder();
        // Read again rather than carried over; not where a second search may have found another.
        if (!(ucr_feature_solids && solids))
            hit = read();
    }

    bool occluded(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
    {
        traverse(scene, origin, direction, tMax, mask, OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT);
        if (optixHitObjectIsHit())
            return true;
        const float far = ucr_feature_solids && solids ? searchFrom(origin, direction, tMax) : 0.0f;
        if (!(far > 0.0f))
            return false;
        traverse(solids, origin + direction * far, -direction, far, mask, OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT);
        return optixHitObjectIsHit();
    }

private:
    static void reorder()
    {
#ifdef UCR_OPTIX_REORDER
        // Threads whose rays hit the same material, or one of eight that share its three bits, are
        // brought together, and so are those that are done: what they run next is mostly the
        // material's. After a path's first ray too, whose threads are neighbours still but not all
        // on one material. Compiled in, not switched by a launch parameter: kernels that have the
        // call and do not make it are half as fast. What it costs goes with what a thread carries, and
        // it pays where shading costs most (docs/PERFORMANCE_PLAN.md, phases 1 and 6).
        optixReorder(optixHitObjectIsHit()
                         ? 8u | (ucr_launch.scene.instances[optixHitObjectGetInstanceId()].material & 7u)
                         : 0u,
                     4u);
#endif
    }

    // The hit just traversed to, or the wall of a solid the ray starts in, if that is nearer.
    UcrHit nearest(ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask)
    {
        UcrHit hit = read();
        // OptiX's points and curves report no hit to a ray that starts inside one, Embree's do: the
        // wall it leaves through, which a ray coming the other way enters (solids.h). The search
        // is of the solids alone, so it cannot find the surface it starts on again.
        const float far = ucr_feature_solids && solids ? searchFrom(origin, direction, hit.hit ? hit.t : tMax) : 0.0f;
        if (far > 0.0f)
        {
            traverse(solids, origin + direction * far, -direction, far, mask, 0u);
            if (optixHitObjectIsHit())
            {
                const float back = optixHitObjectGetRayTmax();
                if (ucr_solid_wall_nearer(hit.hit, hit.t, far, back))
                {
                    hit = read();
                    hit.t = ucr_max(far - back, 0.0f);
                }
            }
        }
        return hit;
    }

    static float searchFrom(ucr_float3 origin, ucr_float3 direction, float end)
    {
        const UcrFrameParams& f = ucr_launch.frame;
        return ucr_solid_search_from(ucr_make_float3(f.solidBounds[0], f.solidBounds[1], f.solidBounds[2]),
                                     f.solidBounds[3], f.solidReach, origin, direction, end);
    }

    static UcrHit read()
    {
        UcrHit hit;
        hit.hit = optixHitObjectIsHit();
        hit.t = 0.0f;
        hit.u = 0.0f;
        hit.v = 0.0f;
        hit.instance = 0u;
        hit.primitive = 0u;
        if (hit.hit)
        {
            hit.t = optixHitObjectGetRayTmax();
            // The instance's place in the kernels' table: some have no geometry and are not in
            // the acceleration structure.
            hit.instance = optixHitObjectGetInstanceId();
            hit.primitive = optixHitObjectGetPrimitiveIndex();
            const OptixPrimitiveType type = ucr_feature_curves
                                                ? optixGetPrimitiveType(optixHitObjectGetHitKind())
                                                : OPTIX_PRIMITIVE_TYPE_TRIANGLE;
            if (type == OPTIX_PRIMITIVE_TYPE_TRIANGLE)
            {
                const float2 uv = ucr_hit_barycentrics();
                hit.u = uv.x;
                hit.v = uv.y;
            }
            // Points are spheres, read where they are as Embree's are.
            else if (type == OPTIX_PRIMITIVE_TYPE_SPHERE)
                hit.u = 0.5f;
            else
                hit.u = ucr_min(ucr_max(ucr_hit_curve_parameter(), 0.0f), 1.0f);
        }
        return hit;
    }

    void traverse(OptixTraversableHandle handle, ucr_float3 origin, ucr_float3 direction, float tMax, uint32_t mask,
                  uint32_t flags)
    {
        uint32_t visible = 255u;
        uint32_t payload = mask;
        // Without the feature every ray has every link (UCR_LINK_ALL), and the kernels need not look.
        if (ucr_feature_light_links && mask != UCR_LINK_ALL && ucr_launch.linkAnyHit != 0u)
            flags |= OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
        else
        {
            flags |= OPTIX_RAY_FLAG_DISABLE_ANYHIT;
            if (ucr_feature_light_links && mask != UCR_LINK_ALL)
            {
                visible = 0u;
                for (uint32_t bits = mask; bits != 0u; bits &= bits - 1u)
                    visible |= ucr_launch.linkVisibility[__ffs(int(bits)) - 1];
            }
        }
        optixTraverse(handle, make_float3(origin.x, origin.y, origin.z), make_float3(direction.x, direction.y, direction.z),
                      0.0f, tMax, time, OptixVisibilityMask(visible), flags, 0u, 1u, 0u, payload);
    }
};

// The kernels are compiled twice (src/CMakeLists.txt): the film's programs, and with
// UCR_OPTIX_INTERACTIVE_PROGRAMS those of interactive frames, so that each pipeline compiles one
// path tracer and the first image does not wait for the second (optix_pipeline.h).
#ifndef UCR_OPTIX_INTERACTIVE_PROGRAMS

extern "C" __global__ void __raygen__ucr_film_pixel()
{
    const uint3 at = optixGetLaunchIndex();
    OptixTracer tracer{OptixTraversableHandle(ucr_launch.traversable), OptixTraversableHandle(ucr_launch.solids),
                       ucr_launch.frame.frameTime};
    UcrOptixTextures textures = ucr_launch.textures;
    UcrAovPixel aov;
#ifdef UCR_OPTIX_FEATURES
    aov.frame = &ucr_launch.aovs;  // looked at where ucr_feature_aovs is on, and only there
#else
    aov.frame = ucr_launch.gathering != 0u ? &ucr_launch.aovs : nullptr;
#endif
    aov.pixel = at.y * ucr_launch.frame.width + at.x;
    ucr_film_pixel(ucr_launch.frame, ucr_launch.scene, tracer, textures, aov, ucr_launch.film, at.x, at.y, at.z,
                   ucr_launch.together);
}

// The samples of a launch that had several, added to the film.
extern "C" __global__ void __raygen__ucr_film_resolve()
{
    const uint3 at = optixGetLaunchIndex();
    ucr_film_resolve(ucr_launch.frame, ucr_launch.film, ucr_launch.together, ucr_launch.samples, at.x, at.y);
}

// Path guiding (kernel/integrator/guiding.h): the grid emptied when the image starts again,
// one thread per cell.
extern "C" __global__ void __raygen__ucr_guide_clear()
{
    const uint32_t cell = optixGetLaunchIndex().x;
    const UcrGuideView guide = ucr_launch.scene.guide;
    guide.keys[cell] = 0u;
    guide.counts[cell * 2u] = 0.0f;
    guide.counts[cell * 2u + 1u] = 0.0f;
    for (uint32_t i = 0; i < UCR_GUIDE_STATS; ++i)
        guide.train[cell * UCR_GUIDE_STATS + i] = 0.0f;
    ucr_guide_reset(const_cast<float*>(guide.model), cell);
}

// And every cell's model refitted to what the paths so far brought back.
extern "C" __global__ void __raygen__ucr_guide_build()
{
    const UcrGuideView guide = ucr_launch.scene.guide;
    ucr_guide_build(guide.keys, guide.train, guide.counts, const_cast<float*>(guide.model), optixGetLaunchIndex().x);
}

// Firefly re-weighting of the film's colour (kernel/film/film.h).
extern "C" __global__ void __raygen__ucr_reweight()
{
    const uint3 at = optixGetLaunchIndex();
    const UcrFilm film = ucr_launch.film;
    ucr_reweight_pixel(ucr_launch.frame, film.accum, film.pixelCount, film.cascades, film.color, at.x, at.y);
}

// Adaptive sampling, first pass: whether each pixel's own error is below the threshold.
extern "C" __global__ void __raygen__ucr_adaptive_error()
{
    const uint3 at = optixGetLaunchIndex();
    const uint32_t pixel = at.y * ucr_launch.frame.width + at.x;
    const UcrFilm film = ucr_launch.film;
    ucr_launch.below[pixel] =
        ucr_pixel_below(ucr_launch.frame, film.accum[pixel], film.accumHalf[pixel], film.pixelCount[pixel]) ? 1 : 0;
}

// Second pass: a pixel stops when its neighbours are all below the threshold (kernel/film/adaptive.h
// says why); the ones that go on are counted.
extern "C" __global__ void __raygen__ucr_adaptive_stop()
{
    const uint3 at = optixGetLaunchIndex();
    const uint32_t pixel = at.y * ucr_launch.frame.width + at.x;
    uint32_t* count = ucr_launch.film.pixelCount + pixel;
    if ((*count & UCR_PIXEL_STOPPED) != 0u)
        return;
    if (ucr_pixel_stops(ucr_launch.frame, ucr_launch.below, at.x, at.y))
        *count |= UCR_PIXEL_STOPPED;
    else
        atomicAdd(ucr_launch.active, 1u);
}

// The film's first samples, faded in over the last interactive frame.
extern "C" __global__ void __raygen__ucr_blend()
{
    const uint3 at = optixGetLaunchIndex();
    const UcrFrameParams& params = ucr_launch.frame;
    const uint32_t pixel = at.y * params.width + at.x;
    const UcrFilm& film = ucr_launch.film;
    const float samples = float(max(film.pixelCount[pixel] & UCR_PIXEL_COUNT_MASK, 1u));
    const ucr_float4 shown = ucr_launch.interactive.shown[pixel];
    ucr_launch.film.color[pixel] = shown * (1.0f - params.blend) + film.accum[pixel] * (params.blend / samples);
}

#else

// An interactive frame (kernel/integrator/interactive.h): one sample a pixel at the size it is
// traced at, written as the layers of OptiX's temporal denoiser (device/optix/optix_interactive.h).
extern "C" __global__ void __raygen__ucr_interactive()
{
    const uint3 at = optixGetLaunchIndex();
    const UcrFrameParams& params = ucr_launch.frame;
    const UcrOptixInteractive& frame = ucr_launch.interactive;
    const uint32_t pixel = at.y * params.width + at.x;
    OptixTracer tracer{OptixTraversableHandle(ucr_launch.traversable), OptixTraversableHandle(ucr_launch.solids),
                       params.frameTime};
    UcrOptixTextures textures = ucr_launch.textures;
    UcrSceneView scene = ucr_launch.scene;
    if (scene.reuse.now)
    {
        scene.reuse.x = at.x;
        scene.reuse.y = at.y;
        scene.reuse.now[pixel].count = 0.0f;  // until a surface has one
    }
    if (scene.cache.parameters)
    {
        // Another pixel of each block every frame.
        const uint32_t bx = at.x / UCR_CACHE_BLOCK, by = at.y / UCR_CACHE_BLOCK;
        scene.cache.sample = by * (params.width / UCR_CACHE_BLOCK) + bx;
        const uint32_t turn =
            ucr_cache_mix(scene.cache.sample * 7919u + params.sampleIndex) % (UCR_CACHE_BLOCK * UCR_CACHE_BLOCK);
        const uint32_t ix = at.x % UCR_CACHE_BLOCK, iy = at.y % UCR_CACHE_BLOCK;
        scene.cache.trains = iy * UCR_CACHE_BLOCK + ix == turn && bx < params.width / UCR_CACHE_BLOCK &&
                             by < params.height / UCR_CACHE_BLOCK;
        if (scene.cache.trains)
            frame.cache.samples[scene.cache.sample].valid = 0.0f;
    }
    UcrAovPixel aov;
    aov.frame = nullptr;
    aov.pixel = pixel;
    const UcrInteractiveSample s =
        ucr_interactive_pixel(params, scene, tracer, textures, aov, frame.previousInstances, at.x, at.y);

    // The denoiser's rows go top-down, with y up in camera space and down in its flow.
    const uint32_t layer = (params.height - 1u - at.y) * frame.layerWidth + at.x;
    frame.color[layer] = s.color;
    // What scatters both ways is what light comes back as, as near as one colour says.
    const ucr_float3 albedo = min(s.diffuseAlbedo + s.specularAlbedo, ucr_make_float3(1.0f, 1.0f, 1.0f));
    frame.albedo[layer] = ucr_make_float4(albedo.x, albedo.y, albedo.z, 1.0f);
    // Camera space, x right, y up, looking down -z; nothing where the camera ray hit nothing.
    const float* m = frame.worldToView;
    ucr_float3 n = ucr_make_float3(s.normal.x * m[0] + s.normal.y * m[3] + s.normal.z * m[6],
                                   s.normal.x * m[1] + s.normal.y * m[4] + s.normal.z * m[7],
                                   s.normal.x * m[2] + s.normal.y * m[5] + s.normal.z * m[8]);
    const float length2 = dot(n, n);
    n = s.color.w > 0.0f && length2 > 0.0f ? n / sqrt(length2) : ucr_make_float3(0.0f, 0.0f, 0.0f);
    frame.normal[layer * 3u] = n.x;
    frame.normal[layer * 3u + 1u] = n.y;
    frame.normal[layer * 3u + 2u] = n.z;
    // OptiX's flow is from where the point was to where it is.
    frame.flow[layer * 2u] = -s.motionX;
    frame.flow[layer * 2u + 1u] = s.motionY;
    // Nothing to go by where the point was outside the frame before: it has just come into view.
    const float beforeX = float(at.x) + 0.5f + s.motionX, beforeY = float(at.y) + 0.5f + s.motionY;
    const bool inside = beforeX >= 0.0f && beforeX < float(params.width) && beforeY >= 0.0f &&
                        beforeY < float(params.height);
    frame.trust[layer] = inside ? 1.0f - params.reactive : 0.0f;
    frame.depth[pixel] = s.depth;
    frame.primId[pixel] = s.primId;
    frame.instanceId[pixel] = s.instanceId;
    frame.elementId[pixel] = s.elementId;
    if ((params.flags & UCR_FRAME_CAPTURE) != 0u)
        ucr_interactive_capture(frame.capture + pixel, s);
}

// The denoiser's model works in blocks of 32 pixels: in a last block that is not whole it leaves
// the noise as it is. So its layers are whole blocks, and where the frame does not fill them its
// last row and column are repeated.
extern "C" __global__ void __raygen__ucr_pad()
{
    const uint3 at = optixGetLaunchIndex();
    const UcrFrameParams& params = ucr_launch.frame;
    const UcrOptixInteractive& frame = ucr_launch.interactive;
    if (at.x < params.width && at.y < params.height)
        return;
    const uint32_t to = at.y * frame.layerWidth + at.x;
    // Mirrored, so the noise beyond the edge is like the noise before it.
    const uint32_t fx = at.x < params.width ? at.x : 2u * params.width - 2u - min(at.x, 2u * params.width - 2u);
    const uint32_t fy = at.y < params.height ? at.y : 2u * params.height - 2u - min(at.y, 2u * params.height - 2u);
    const uint32_t from = fy * frame.layerWidth + fx;
    frame.color[to] = frame.color[from];
    frame.albedo[to] = frame.albedo[from];
    for (uint32_t k = 0; k < 3u; ++k)
        frame.normal[to * 3u + k] = frame.normal[from * 3u + k];
    frame.flow[to * 2u] = frame.flow[from * 2u];
    frame.flow[to * 2u + 1u] = frame.flow[from * 2u + 1u];
    frame.trust[to] = frame.trust[from];
}

// A texel of an image of rows of pitch, the nearest inside its width x height.
__forceinline__ __device__ ucr_float4 ucr_texel(const ucr_float4* image, int pitch, int width, int height, int x,
                                                int y)
{
    x = x < 0 ? 0 : x >= width ? width - 1 : x;
    y = y < 0 ? 0 : y >= height ? height - 1 : y;
    return image[y * pitch + x];
}

// The image read between its texels at (u, v) in [0, 1], v along its rows.
__forceinline__ __device__ ucr_float4 ucr_bilinear(const ucr_float4* image, uint32_t pitch, uint32_t width,
                                                   uint32_t height, float u, float v)
{
    const float x = u * float(width) - 0.5f, y = v * float(height) - 0.5f;
    const float fx = floorf(x), fy = floorf(y);
    const int ix = int(fx), iy = int(fy);
    const float tx = x - fx, ty = y - fy;
    const int p = int(pitch), w = int(width), h = int(height);
    const ucr_float4 a = ucr_texel(image, p, w, h, ix, iy), b = ucr_texel(image, p, w, h, ix + 1, iy);
    const ucr_float4 c = ucr_texel(image, p, w, h, ix, iy + 1), d = ucr_texel(image, p, w, h, ix + 1, iy + 1);
    return (a * (1.0f - tx) + b * tx) * (1.0f - ty) + (c * (1.0f - tx) + d * tx) * ty;
}

// The denoised frame to the film's images, as Metal's present kernel does: the colour between its
// pixels, alpha from the frame it was made from, and the nearest depth and ids.
extern "C" __global__ void __raygen__ucr_present()
{
    const uint3 at = optixGetLaunchIndex();
    const UcrFrameParams& params = ucr_launch.frame;
    const UcrOptixInteractive& frame = ucr_launch.interactive;
    const uint32_t pixel = at.y * params.outputWidth + at.x;
    const float u = (float(at.x) + 0.5f) / float(params.outputWidth);
    const float v = (float(at.y) + 0.5f) / float(params.outputHeight);
    // The traced frame where this pixel was without the frame's jitter.
    const float tu = u - params.jitter[0] / float(params.width), tv = v - params.jitter[1] / float(params.height);
    // Their rows top-down.
    const ucr_float4 rgb =
        ucr_bilinear(frame.denoised, frame.denoisedPitch, frame.denoisedWidth, frame.denoisedHeight, u, 1.0f - v);
    const float alpha = ucr_bilinear(frame.color, frame.layerWidth, params.width, params.height, tu, 1.0f - tv).w;
    const ucr_float4 c = ucr_make_float4(max(rgb.x, 0.0f), max(rgb.y, 0.0f), max(rgb.z, 0.0f), alpha);
    ucr_launch.film.color[pixel] = c;
    frame.shown[pixel] = c;
    const int lx = min(max(int(tu * float(params.width)), 0), int(params.width) - 1);
    const int ly = min(max(int(tv * float(params.height)), 0), int(params.height) - 1);
    const uint32_t from = uint32_t(ly) * params.width + uint32_t(lx);
    ucr_launch.film.depth[pixel] = frame.depth[from];
    ucr_launch.film.primId[pixel] = frame.primId[from];
    ucr_launch.film.instanceId[pixel] = frame.instanceId[from];
    ucr_launch.film.elementId[pixel] = frame.elementId[from];
}

// The radiance cache learns (kernel/integrator/cache.h), a thread on its own: OptiX programs may not
// use warp functions.
extern "C" __global__ void __raygen__ucr_cache_gradient()
{
    ucr_cache_gradient(ucr_launch.interactive.cache, optixGetLaunchIndex().x, UcrCacheAlone());
}

extern "C" __global__ void __raygen__ucr_cache_update()
{
    ucr_cache_update(ucr_launch.interactive.cache, optixGetLaunchIndex().x);
}

#endif

// Light linking where the scene's link masks do not fit in OptiX's 8 bits of instance mask: rays
// with a mask see only the instances whose linkMask shares a bit with it.
extern "C" __global__ void __anyhit__ucr_link()
{
    if ((ucr_launch.scene.instances[optixGetInstanceId()].linkMask & optixGetPayload_0()) == 0u)
        optixIgnoreIntersection();
}

// OptiX wants a miss program in the table even when no ray calls one.
extern "C" __global__ void __miss__ucr_none() {}
