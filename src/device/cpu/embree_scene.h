// Rays against the scene on the CPU, with Embree: a scene for each mesh, kept while the mesh is in
// use, and one of their instances (docs/ARCHITECTURE.md §6). A build without Embree has nothing for
// rays to hit.
#pragma once

#include "core/scene.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#if UCR_HAS_EMBREE
#include <embree4/rtcore.h>
#endif

namespace ucr {

// A hit as the kernels take it (UcrHit in kernel/integrator/path_trace.h).
struct RayHit
{
    float t = 0.0f, u = 0.0f, v = 0.0f;
    uint32_t instance = 0, primitive = 0;
    bool hit = false;
};

class EmbreeScene
{
public:
    EmbreeScene();
    ~EmbreeScene();
    EmbreeScene(const EmbreeScene&) = delete;
    EmbreeScene& operator=(const EmbreeScene&) = delete;

    static const char* name();
    // Instances are numbered as they are in the scene. False with why when Embree reports an error.
    bool build(const SceneDesc& scene, std::string* why);
    // What Embree holds, besides the meshes' own memory.
    size_t bytes() const { return size_t(std::max<int64_t>(_bytes.load(), 0)); }

    RayHit intersect(const float origin[3], const float direction[3], float tMax, uint32_t mask, float time) const;
    bool occluded(const float origin[3], const float direction[3], float tMax, uint32_t mask, float time) const;

private:
    std::atomic<int64_t> _bytes{0};
#if UCR_HAS_EMBREE
    struct Mesh;
    RTCDevice _device = nullptr;
    RTCScene _scene = nullptr;
    std::vector<std::shared_ptr<const Mesh>> _meshes;  // as in the scene
    // What an instance's mesh is made of, and which segment's end each of its caps is.
    std::vector<uint8_t> _instanceKinds;
    std::vector<const uint32_t*> _capEnds;
#endif
};

}  // namespace ucr
