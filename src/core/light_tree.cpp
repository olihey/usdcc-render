#include "core/light_tree.h"

#include <algorithm>
#include <cmath>

namespace ucr {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Cone
{
    float axis[3] = {0.0f, 0.0f, 1.0f};
    float thetaO = -1.0f;  // negative: empty
    float thetaE = 0.0f;
};

float dot3(const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// The smallest cone holding both (pbrt-v4's union of direction cones, after Estevez and Kulla).
Cone merge(Cone const& a, Cone const& b)
{
    if (a.thetaO < 0.0f)
        return b;
    if (b.thetaO < 0.0f)
        return a;
    Cone r;
    r.thetaE = std::max(a.thetaE, b.thetaE);
    const float thetaD = std::acos(std::clamp(dot3(a.axis, b.axis), -1.0f, 1.0f));
    if (std::min(thetaD + b.thetaO, kPi) <= a.thetaO)
    {
        std::copy(a.axis, a.axis + 3, r.axis);
        r.thetaO = a.thetaO;
        return r;
    }
    if (std::min(thetaD + a.thetaO, kPi) <= b.thetaO)
    {
        std::copy(b.axis, b.axis + 3, r.axis);
        r.thetaO = b.thetaO;
        return r;
    }
    const float thetaO = 0.5f * (a.thetaO + thetaD + b.thetaO);
    // The axis turns from a's towards b's by thetaO - a.thetaO, about a x b.
    float w[3] = {a.axis[1] * b.axis[2] - a.axis[2] * b.axis[1], a.axis[2] * b.axis[0] - a.axis[0] * b.axis[2],
                  a.axis[0] * b.axis[1] - a.axis[1] * b.axis[0]};
    const float wl = std::sqrt(dot3(w, w));
    if (thetaO >= kPi || wl < 1e-7f)
    {
        std::copy(a.axis, a.axis + 3, r.axis);
        r.thetaO = kPi;
        return r;
    }
    for (float& c : w)
        c /= wl;
    const float angle = thetaO - a.thetaO;
    const float c = std::cos(angle), s = std::sin(angle);
    // Rodrigues: v cos + (w x v) sin + w (w . v)(1 - cos), with w . v = 0 here.
    const float* v = a.axis;
    const float wxv[3] = {w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0]};
    for (int k = 0; k < 3; ++k)
        r.axis[k] = v[k] * c + wxv[k] * s;
    const float l = std::sqrt(dot3(r.axis, r.axis));
    for (float& k : r.axis)
        k /= l;
    r.thetaO = thetaO;
    return r;
}

struct Builder
{
    const std::vector<LightBounds>& bounds;
    LightTree& tree;
    uint32_t localLights;
    std::vector<uint32_t> order;    // ascending within every node's range
    std::vector<uint32_t> scratch;

    // Fills node with the emitters order[begin, end), its subtree below it. skip is where a walk of
    // the tree goes on after this subtree. Returns the local lights in it.
    uint32_t build(uint32_t node, uint32_t begin, uint32_t end, uint32_t trail, uint32_t depth, uint32_t skip)
    {
        UcrLightTreeNodeGpu n{};
        n.skip = skip;
        float bboxMin[3] = {1e30f, 1e30f, 1e30f}, bboxMax[3] = {-1e30f, -1e30f, -1e30f};
        float centroidMin[3] = {1e30f, 1e30f, 1e30f}, centroidMax[3] = {-1e30f, -1e30f, -1e30f};
        Cone cone;
        for (uint32_t i = begin; i < end; ++i)
        {
            const LightBounds& b = bounds[order[i]];
            for (int k = 0; k < 3; ++k)
            {
                bboxMin[k] = std::min(bboxMin[k], b.bboxMin[k]);
                bboxMax[k] = std::max(bboxMax[k], b.bboxMax[k]);
                const float c = 0.5f * (b.bboxMin[k] + b.bboxMax[k]);
                centroidMin[k] = std::min(centroidMin[k], c);
                centroidMax[k] = std::max(centroidMax[k], c);
            }
            Cone e;
            std::copy(b.axis, b.axis + 3, e.axis);
            e.thetaO = b.thetaO;
            e.thetaE = b.thetaE;
            cone = merge(cone, e);
            n.energy += b.energy;
        }
        for (int k = 0; k < 3; ++k)
        {
            n.centre[k] = 0.5f * (bboxMin[k] + bboxMax[k]);
            n.radius2 += (bboxMax[k] - n.centre[k]) * (bboxMax[k] - n.centre[k]);
        }
        std::copy(cone.axis, cone.axis + 3, n.axis);
        n.cosThetaO = std::cos(cone.thetaO);
        n.sinThetaO = std::sin(cone.thetaO);
        n.cosThetaE = std::cos(cone.thetaE);

        if (end - begin == 1)
        {
            n.child = UCR_TREE_LEAF | order[begin];
            n.lights = order[begin] < localLights ? 1u : 0u;
            tree.trails[order[begin]] = trail;
            tree.nodes[node] = n;
            return n.lights;
        }
        // Halves by the centroids' median along their widest axis. Past depth 31 the trail
        // cannot say where a leaf is, so a split there would lose emitters; median splits of
        // up to 2^31 emitters never get that deep.
        int axis = 0;
        for (int k = 1; k < 3; ++k)
            if (centroidMax[k] - centroidMin[k] > centroidMax[axis] - centroidMin[axis])
                axis = k;
        const uint32_t mid = begin + (end - begin) / 2;
        // The tree decides which light a random number picks, so it has to be the same whatever the
        // standard library: nth_element leaves the order within the halves, and which of two equal
        // centroids is in which, to the library. So it only finds the median, with ties broken by
        // index, and a stable partition makes the halves.
        const auto less = [&](uint32_t a, uint32_t b) {
            const float ca = bounds[a].bboxMin[axis] + bounds[a].bboxMax[axis];
            const float cb = bounds[b].bboxMin[axis] + bounds[b].bboxMax[axis];
            return ca != cb ? ca < cb : a < b;
        };
        scratch.assign(order.begin() + begin, order.begin() + end);
        std::nth_element(scratch.begin(), scratch.begin() + (mid - begin), scratch.end(), less);
        const uint32_t median = scratch[mid - begin];
        std::stable_partition(order.begin() + begin, order.begin() + end,
                              [&](uint32_t i) { return less(i, median); });
        const uint32_t left = uint32_t(tree.nodes.size());
        tree.nodes.emplace_back();
        tree.nodes.emplace_back();
        n.child = left;
        tree.nodes[node] = n;
        // The left subtree first, then the right one, then on.
        const uint32_t lights = build(left, begin, mid, trail, depth + 1, left + 1) +
                                build(left + 1, mid, end, trail | (1u << depth), depth + 1, skip);
        tree.nodes[node].lights = lights;
        return lights;
    }
};

}  // namespace

LightTree buildLightTree(const std::vector<LightBounds>& bounds, uint32_t localLights)
{
    LightTree tree;
    if (bounds.empty())
        return tree;
    tree.trails.assign(bounds.size(), 0u);
    tree.nodes.reserve(2 * bounds.size());
    tree.nodes.emplace_back();
    Builder builder{bounds, tree, localLights, {}, {}};
    builder.order.resize(bounds.size());
    for (uint32_t i = 0; i < uint32_t(bounds.size()); ++i)
        builder.order[i] = i;
    builder.build(0, 0, uint32_t(bounds.size()), 0u, 0u, UCR_TREE_END);
    return tree;
}

}  // namespace ucr
