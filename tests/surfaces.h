// Comparing surfaces in the AOVs of a test viewport.
#pragma once

#include "viewport.h"

using Frame = std::map<std::string, Image>;

// Pixels all of whose samples hit the same face in both frames.
inline std::vector<size_t> inside(const Frame& a)
{
    std::vector<size_t> pixels;
    const Image& ids = a.at("elementId");
    const Image& color = a.at("color");
    for (int y = 1; y + 1 < kSize; ++y)
        for (int x = 1; x + 1 < kSize; ++x)
        {
            const size_t p = size_t(y * kSize + x);
            bool same = ids[p * 4] >= 0.0f;
            for (const int dy : {-1, 0, 1})
                for (const int dx : {-1, 0, 1})
                {
                    const size_t q = size_t((y + dy) * kSize + x + dx);
                    same = same && ids[q * 4] == ids[p * 4] && color[q * 4 + 3] > 0.99f;
                }
            if (same)
                pixels.push_back(p);
        }
    return pixels;
}

inline size_t covered(const Frame& frame)
{
    size_t count = 0;
    for (size_t p = 0; p < kSize * kSize; ++p)
        count += frame.at("color")[p * 4 + 3] > 0.5f;
    return count;
}

// The largest difference of an AOV's first three channels over the pixels inside both frames.
inline double difference(const Frame& a, const Frame& b, const std::string& aov)
{
    double most = 0.0;
    const std::vector<size_t> in = inside(b);
    for (const size_t p : inside(a))
        if (std::binary_search(in.begin(), in.end(), p))
            for (size_t c = 0; c < 3; ++c)
                most = std::max(most, double(std::abs(a.at(aov)[p * 4 + c] - b.at(aov)[p * 4 + c])));
    return most;
}

// And the mean one.
inline double meanDifference(const Frame& a, const Frame& b, const std::string& aov)
{
    double sum = 0.0;
    size_t count = 0;
    const std::vector<size_t> in = inside(b);
    for (const size_t p : inside(a))
        if (std::binary_search(in.begin(), in.end(), p))
            for (size_t c = 0; c < 3; ++c, ++count)
                sum += std::abs(a.at(aov)[p * 4 + c] - b.at(aov)[p * 4 + c]);
    return count ? sum / double(count) : 1e9;
}

// A cube of side 2, its faces numbered in "face" and each with the whole of "st".
inline UsdStageRefPtr cube(const TfToken& scheme, const std::function<void(UsdGeomMesh)>& change = {})
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Cube"));
    VtVec3fArray points;
    for (int i = 0; i < 8; ++i)
        points.push_back(GfVec3f(i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1));
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(6, 4));
    mesh.CreateFaceVertexIndicesAttr().Set(
        VtIntArray({4, 5, 7, 6, 1, 0, 2, 3, 5, 1, 3, 7, 0, 4, 6, 2, 6, 7, 3, 2, 0, 1, 5, 4}));
    mesh.CreateSubdivisionSchemeAttr().Set(scheme);
    UsdGeomPrimvarsAPI primvars(mesh);
    primvars.CreatePrimvar(TfToken("face"), SdfValueTypeNames->FloatArray, UsdGeomTokens->uniform)
        .Set(VtFloatArray({0, 1, 2, 3, 4, 5}));
    UsdGeomPrimvar st = primvars.CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->faceVarying);
    st.Set(VtVec2fArray({GfVec2f(0, 0), GfVec2f(1, 0), GfVec2f(1, 1), GfVec2f(0, 1)}));
    VtIntArray corners;
    for (int c = 0; c < 24; ++c)
        corners.push_back(c % 4);
    st.SetIndices(corners);
    if (change)
        change(mesh);
    return stage;
}
