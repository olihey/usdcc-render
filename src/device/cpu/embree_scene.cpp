#include "device/cpu/embree_scene.h"

#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace ucr {

#if UCR_HAS_EMBREE
namespace {

enum : uint8_t
{
    kTriangles,
    kCurves,
    kSpheres,
};
// The flat ends of curves are a geometry of their own beside the curves.
constexpr unsigned int kSurface = 0, kCaps = 1;

struct Vec4 { float v[4]; };

// The ends of curves no other segment goes on from: discs across them, as the curves' surface is
// open there. For each, the segment times two, plus one at its far end.
struct Caps
{
    std::vector<uint32_t> ends;
    std::vector<Vec4> discs;  // centre and radius, ends.size() a key
    std::vector<float> normals;
};

Caps findCaps(const MeshDesc& mesh)
{
    Caps caps;
    const uint32_t last = mesh.segmentControls - 1;
    const size_t controls = mesh.controls.size() / 4 / mesh.keys;
    std::vector<uint8_t> starts(controls, 0), stops(controls, 0);
    for (size_t i = 0; i < mesh.segments.size(); ++i)
    {
        starts[mesh.segments[i]] = 1;
        stops[mesh.segments[i] + last] = 1;
    }
    for (size_t i = 0; i < mesh.segments.size(); ++i)
    {
        if (!stops[mesh.segments[i]])
            caps.ends.push_back(uint32_t(i * 2));
        if (starts[mesh.segments[i] + last])
            continue;
        // A ring has no ends, only a control point that is there twice.
        const float* first = caps.ends.empty() ? nullptr : mesh.controls.data() + mesh.segments[caps.ends.back() / 2] * 4;
        if (first && (caps.ends.back() & 1u) == 0u && std::equal(first, first + 4, mesh.controls.data() + (mesh.segments[i] + last) * 4))
            caps.ends.pop_back();
        else
            caps.ends.push_back(uint32_t(i * 2 + 1));
    }
    for (uint32_t k = 0; k < mesh.keys; ++k)
        for (const uint32_t end : caps.ends)
        {
            const float* segment = mesh.controls.data() + (k * controls + mesh.segments[end / 2]) * 4;
            const bool far = (end & 1u) != 0u;
            const float* at = segment + (far ? last * 4 : 0);
            caps.discs.push_back({{at[0], at[1], at[2], at[3]}});
            // Along the curve: to the next control point that is somewhere else.
            float n[3] = {0.0f, 0.0f, 1.0f};
            for (uint32_t c = 1; c <= last; ++c)
            {
                const float* next = segment + (far ? last - c : c) * 4;
                const float d[3] = {at[0] - next[0], at[1] - next[1], at[2] - next[2]};
                if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.0f)
                {
                    std::copy(d, d + 3, n);
                    break;
                }
            }
            caps.normals.insert(caps.normals.end(), n, n + 3);
        }
    return caps;
}

}  // namespace

struct EmbreeScene::Mesh
{
    std::shared_ptr<const MeshDesc> desc;  // Embree reads its memory
    RTCScene scene = nullptr;
    uint8_t kind = kTriangles;
    std::vector<uint32_t> capEnds;

    ~Mesh()
    {
        if (scene)
            rtcReleaseScene(scene);
    }

    Mesh(RTCDevice device, std::shared_ptr<const MeshDesc> from) : desc(std::move(from))
    {
        const MeshDesc& mesh = *desc;
        scene = rtcNewScene(device);
        rtcSetSceneFlags(scene, RTC_SCENE_FLAG_ROBUST);
        if (!mesh.isCurves())
        {
            RTCGeometry g = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
            rtcSetGeometryTimeStepCount(g, mesh.keys);
            for (uint32_t k = 0; k < mesh.keys; ++k)
                rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, k, RTC_FORMAT_FLOAT3,
                                           mesh.positions.data() + k * mesh.vertexCount() * 3, 0, 12,
                                           mesh.vertexCount());
            rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, mesh.triangles.data(), 0, 12,
                                       mesh.triangleCount());
            attach(g, kSurface);
        }
        else if (mesh.spheres)
        {
            kind = kSpheres;
            // Each stands between its two control points, next to no distance apart.
            const size_t controls = mesh.controls.size() / 4 / mesh.keys;
            RTCGeometry g = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_SPHERE_POINT);
            rtcSetGeometryTimeStepCount(g, mesh.keys);
            for (uint32_t k = 0; k < mesh.keys; ++k)
            {
                Vec4* out = static_cast<Vec4*>(rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, k, RTC_FORMAT_FLOAT4,
                                                                       sizeof(Vec4), mesh.segments.size()));
                for (size_t i = 0; out && i < mesh.segments.size(); ++i)
                {
                    const float* a = mesh.controls.data() + (k * controls + mesh.segments[i]) * 4;
                    const float* b = a + (mesh.segmentControls - 1) * 4;
                    for (int c = 0; c < 4; ++c)
                        out[i].v[c] = 0.5f * (a[c] + b[c]);
                }
            }
            attach(g, kSurface);
        }
        else
        {
            kind = kCurves;
            const size_t controls = mesh.controls.size() / 4 / mesh.keys;
            const bool straight = mesh.segmentControls == 2;
            RTCGeometry g = rtcNewGeometry(device, straight ? RTC_GEOMETRY_TYPE_CONE_LINEAR_CURVE
                                                            : RTC_GEOMETRY_TYPE_ROUND_BEZIER_CURVE);
            rtcSetGeometryTimeStepCount(g, mesh.keys);
            for (uint32_t k = 0; k < mesh.keys; ++k)
                rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, k, RTC_FORMAT_FLOAT4,
                                           mesh.controls.data() + k * controls * 4, 0, 16, controls);
            rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT, mesh.segments.data(), 0, 4,
                                       mesh.segments.size());
            attach(g, kSurface);
            // Embree's straight ones are closed cones already.
            if (!straight)
                addCaps(device, mesh);
        }
        rtcCommitScene(scene);
    }

private:
    void attach(RTCGeometry g, unsigned int id)
    {
        rtcSetGeometryMask(g, 0xffffffffu);  // the instances' masks say what rays see
        rtcCommitGeometry(g);
        rtcAttachGeometryByID(scene, g, id);
        rtcReleaseGeometry(g);
    }

    void addCaps(RTCDevice device, const MeshDesc& mesh)
    {
        Caps caps = findCaps(mesh);
        const size_t count = caps.ends.size();
        if (count == 0)
            return;
        RTCGeometry g = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_ORIENTED_DISC_POINT);
        rtcSetGeometryTimeStepCount(g, mesh.keys);
        for (uint32_t k = 0; k < mesh.keys; ++k)
        {
            if (void* out = rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, k, RTC_FORMAT_FLOAT4, 16, count))
                std::copy_n(caps.discs.data() + k * count, count, static_cast<Vec4*>(out));
            if (void* out = rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_NORMAL, k, RTC_FORMAT_FLOAT3, 12, count))
                std::copy_n(caps.normals.data() + k * count * 3, count * 3, static_cast<float*>(out));
        }
        attach(g, kCaps);
        capEnds = std::move(caps.ends);
    }
};

EmbreeScene::EmbreeScene() : _device(rtcNewDevice(nullptr))
{
    if (!_device)
        return;
    rtcSetDeviceMemoryMonitorFunction(
        _device,
        [](void* self, ssize_t bytes, bool) {
            static_cast<EmbreeScene*>(self)->_bytes += int64_t(bytes);
            return true;
        },
        this);
}

EmbreeScene::~EmbreeScene()
{
    if (_scene)
        rtcReleaseScene(_scene);
    _meshes.clear();
    if (_device)
        rtcReleaseDevice(_device);
}

const char* EmbreeScene::name()
{
    return "Embree " RTC_VERSION_STRING;
}

bool EmbreeScene::build(const SceneDesc& scene, std::string* why)
{
    if (!_device)
    {
        *why = "Embree does not start";
        return false;
    }
    std::unordered_map<const MeshDesc*, std::shared_ptr<const Mesh>> known;
    for (const auto& mesh : _meshes)
        known.emplace(mesh->desc.get(), mesh);
    std::vector<std::shared_ptr<const Mesh>> meshes(scene.meshes.size());
    tbb::parallel_for(size_t(0), meshes.size(), [&](size_t i) {
        const auto found = known.find(scene.meshes[i].get());
        meshes[i] = found != known.end() ? found->second : std::make_shared<const Mesh>(_device, scene.meshes[i]);
    });

    if (_scene)
        rtcReleaseScene(_scene);
    _scene = rtcNewScene(_device);
    rtcSetSceneFlags(_scene, RTC_SCENE_FLAG_ROBUST);
    _instanceKinds.clear();
    _capEnds.clear();
    for (const InstanceDesc& inst : scene.instances)
    {
        if (inst.mesh >= meshes.size())
            continue;
        const unsigned int id = unsigned(_instanceKinds.size());
        _instanceKinds.push_back(meshes[inst.mesh]->kind);
        _capEnds.push_back(meshes[inst.mesh]->capEnds.data());
        RTCGeometry g = rtcNewGeometry(_device, RTC_GEOMETRY_TYPE_INSTANCE);
        rtcSetGeometryInstancedScene(g, meshes[inst.mesh]->scene);
        rtcSetGeometryMask(g, inst.linkMask);
        const uint32_t keys = std::max(inst.motionKeys, 1u);
        rtcSetGeometryTimeStepCount(g, keys);
        float still[12];
        for (int row = 0; row < 4; ++row)
            for (int axis = 0; axis < 3; ++axis)
                still[row * 3 + axis] = float(inst.objectToWorld[row * 4 + axis]);
        for (uint32_t k = 0; k < keys; ++k)
            rtcSetGeometryTransform(g, k, RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,
                                    keys > 1 ? scene.motion.data() + (inst.motionOffset + k) * 12 : still);
        rtcCommitGeometry(g);
        rtcAttachGeometryByID(_scene, g, id);
        rtcReleaseGeometry(g);
    }
    rtcCommitScene(_scene);
    _meshes = std::move(meshes);
    if (rtcGetDeviceError(_device) != RTC_ERROR_NONE)
    {
        const char* message = rtcGetDeviceLastErrorMessage(_device);
        *why = std::string("Embree: ") + (message ? message : "unknown error");
        return false;
    }
    return true;
}

static RTCRay makeRay(const float origin[3], const float direction[3], float tMax, uint32_t mask, float time)
{
    RTCRay ray;
    ray.org_x = origin[0];
    ray.org_y = origin[1];
    ray.org_z = origin[2];
    ray.tnear = 0.0f;
    ray.dir_x = direction[0];
    ray.dir_y = direction[1];
    ray.dir_z = direction[2];
    ray.time = time;
    ray.tfar = tMax;
    ray.mask = mask;
    ray.id = 0;
    ray.flags = 0;
    return ray;
}

RayHit EmbreeScene::intersect(const float origin[3], const float direction[3], float tMax, uint32_t mask,
                              float time) const
{
    RayHit out;
    if (!_scene)
        return out;
    RTCRayHit query;
    query.ray = makeRay(origin, direction, tMax, mask, time);
    query.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    query.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(_scene, &query);
    if (query.hit.geomID == RTC_INVALID_GEOMETRY_ID)
        return out;
    out.hit = true;
    out.t = query.ray.tfar;
    out.instance = query.hit.instID[0];
    out.primitive = query.hit.primID;
    const uint8_t kind = _instanceKinds[out.instance];
    if (kind == kTriangles)
    {
        out.u = query.hit.u;
        out.v = query.hit.v;
    }
    else if (kind == kCurves && query.hit.geomID == kCaps)
    {
        // The primitive is the disc; the kernels want the segment it ends.
        const uint32_t end = _capEnds[out.instance][out.primitive];
        out.primitive = end / 2;
        out.u = float(end & 1u);
    }
    else
        out.u = kind == kCurves ? std::min(std::max(query.hit.u, 0.0f), 1.0f) : 0.5f;
    return out;
}

bool EmbreeScene::occluded(const float origin[3], const float direction[3], float tMax, uint32_t mask,
                           float time) const
{
    if (!_scene)
        return false;
    RTCRay ray = makeRay(origin, direction, tMax, mask, time);
    rtcOccluded1(_scene, &ray);
    return ray.tfar < 0.0f;
}

#else

EmbreeScene::EmbreeScene() = default;
EmbreeScene::~EmbreeScene() = default;
const char* EmbreeScene::name() { return "without Embree"; }
bool EmbreeScene::build(const SceneDesc& scene, std::string* why)
{
    *why = "this build has no Embree: only domes show";
    return scene.instances.empty();
}
RayHit EmbreeScene::intersect(const float*, const float*, float, uint32_t, float) const { return {}; }
bool EmbreeScene::occluded(const float*, const float*, float, uint32_t, float) const { return false; }

#endif

}  // namespace ucr
