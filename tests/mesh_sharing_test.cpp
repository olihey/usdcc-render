// Prims with the same geometry share one mesh in memory, without being USD instances
// (docs/ARCHITECTURE.md §6.1), through UsdImagingGL:
//  - copies with arrays of their own count as one mesh; anything that differs keeps them apart;
//  - the image is the one a stage gives whose copies cannot share;
//  - editing one copy changes that copy alone, and undoing it shares the mesh again;
//  - a material made emissive after the meshes were handed to the GPU lights the scene.
#include "engine.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usdImaging/usdImagingGL/engine.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

constexpr int kCopies = 12;
int failures = 0;

void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

SdfPath copyPath(int i)
{
    return SdfPath(TfStringPrintf("/World/Copy%d", i));
}

// A bumpy sheet with normals per corner and texture coordinates, its arrays made anew each time.
void fillMesh(UsdGeomMesh mesh, float bump)
{
    constexpr int n = 24;
    VtVec3fArray points;
    VtIntArray counts, indices;
    VtVec3fArray normals;
    VtVec2fArray st;
    for (int y = 0; y <= n; ++y)
        for (int x = 0; x <= n; ++x)
            points.push_back(GfVec3f(x / float(n) - 0.5f, y / float(n) - 0.5f,
                                     bump * std::sin(x * 0.9f) * std::cos(y * 0.7f)));
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
        {
            counts.push_back(4);
            for (int k : {y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x})
            {
                indices.push_back(k);
                normals.push_back(GfVec3f(0.1f * std::sin(float(k)), 0.0f, 1.0f).GetNormalized());
                st.push_back(GfVec2f(points[k][0], points[k][1]));
            }
        }
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(counts);
    mesh.CreateFaceVertexIndicesAttr().Set(indices);
    mesh.CreateNormalsAttr().Set(normals);
    mesh.SetNormalsInterpolation(UsdGeomTokens->faceVarying);
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    UsdGeomPrimvarsAPI(mesh).CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray,
                                           UsdGeomTokens->faceVarying).Set(st);
}

// Copies in a grid, each with its own place and one of three materials. apart gives each a
// primvar no material reads and no other copy has the value of.
UsdStageRefPtr makeStage(bool apart)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdGeomXform::Define(stage, SdfPath("/World"));
    UsdGeomCamera camera = UsdGeomCamera::Define(stage, SdfPath("/World/Camera"));
    camera.AddTranslateOp().Set(GfVec3d(0, 0, 9));
    for (int m = 0; m < 3; ++m)
    {
        const SdfPath path(TfStringPrintf("/World/Material%d", m));
        UsdShadeMaterial material = UsdShadeMaterial::Define(stage, path);
        UsdShadeShader shader = UsdShadeShader::Define(stage, path.AppendChild(TfToken("Surface")));
        shader.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
        shader.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f)
            .Set(GfVec3f(m == 0 ? 0.8f : 0.1f, m == 1 ? 0.8f : 0.1f, m == 2 ? 0.8f : 0.1f));
        shader.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), TfToken("surface"));
    }
    for (int i = 0; i < kCopies; ++i)
    {
        UsdGeomMesh mesh = UsdGeomMesh::Define(stage, copyPath(i));
        fillMesh(mesh, 0.1f);
        mesh.AddTranslateOp().Set(GfVec3d((i % 4) * 1.2 - 1.8, (i / 4) * 1.2 - 1.2, 0.0));
        mesh.AddRotateYOp().Set(float(i * 7));
        UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim())
            .Bind(UsdShadeMaterial(stage->GetPrimAtPath(SdfPath(TfStringPrintf("/World/Material%d", i % 3)))));
        if (apart)
            UsdGeomPrimvarsAPI(mesh).CreatePrimvar(TfToken("apart"), SdfValueTypeNames->Float).Set(float(i));
    }
    return stage;
}

class Viewport
{
public:
    explicit Viewport(UsdStageRefPtr stage) : _stage(stage)
    {
        check(_engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), "renderer loads");
        _engine.SetEnablePresentation(false);
        _engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(16));
        _engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
        _engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
        _engine.SetCameraPath(SdfPath("/World/Camera"));
        _engine.SetRenderViewport(GfVec4d(0, 0, 320, 240));
    }
    std::vector<float> image()
    {
        for (int i = 0; i < 100000 && (i == 0 || !_engine.IsConverged()); ++i)
            _engine.Render(_stage->GetPseudoRoot(), UsdImagingGLRenderParams());
        std::vector<float> result;
        HdRenderBuffer* buffer = _engine.GetAovRenderBuffer(HdAovTokens->color);
        if (!_engine.IsConverged() || !buffer)
            return result;
        buffer->Resolve();
        const void* data = buffer->Map();
        result.resize(size_t(buffer->GetWidth()) * buffer->GetHeight() * 4);
        for (size_t i = 0; i < result.size(); ++i)
            result[i] = buffer->GetFormat() == HdFormatFloat16Vec4 ? float(static_cast<const GfHalf*>(data)[i])
                                                                   : static_cast<const float*>(data)[i];
        buffer->Unmap();
        return result;
    }
    int64_t stat(const char* name)
    {
        const VtDictionary stats = _engine.GetRenderStats();
        const auto found = stats.find(name);
        return found != stats.end() && found->second.IsHolding<int64_t>() ? found->second.UncheckedGet<int64_t>() : -1;
    }

private:
    UsdStageRefPtr _stage;
    UsdImagingGLEngine _engine{ucrEngineParameters()};
};

// The largest difference of two images; a large number when there is none or one is black.
double difference(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.size() != b.size() || a.empty() || *std::max_element(a.begin(), a.end()) <= 0.0f)
        return 1e9;
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        most = std::max(most, std::abs(double(a[i]) - double(b[i])));
    return most;
}

void checkSame(const std::vector<float>& a, const std::vector<float>& b, const std::string& what)
{
    const double d = difference(a, b);
    check(d < 2e-3, TfStringPrintf("%s (largest difference %g)", what.c_str(), d));
}

void checkMeshes(Viewport& viewport, int64_t expected, const std::string& what)
{
    const int64_t meshes = viewport.stat("meshes");
    check(meshes == expected, TfStringPrintf("%s: %lld meshes", what.c_str(), (long long)meshes));
}

}  // namespace

int main()
{
    UsdStageRefPtr stage = makeStage(false), apartStage = makeStage(true);
    Viewport shared(stage), apart(apartStage);
    const std::vector<float> first = shared.image();
    checkSame(first, apart.image(), "shared meshes give the image of separate ones");
    checkMeshes(shared, 1, "copies of one geometry");
    checkMeshes(apart, kCopies, "copies that differ in a primvar");
    const int64_t bytes = shared.stat("geometryBytes"), apartBytes = apart.stat("geometryBytes");
    check(bytes > 0 && apartBytes > bytes * (kCopies - 1),
          TfStringPrintf("memory: %lld bytes shared, %lld apart", (long long)bytes, (long long)apartBytes));

    // One copy gets other points, then its old ones back.
    fillMesh(UsdGeomMesh(stage->GetPrimAtPath(copyPath(5))), 0.3f);
    fillMesh(UsdGeomMesh(apartStage->GetPrimAtPath(copyPath(5))), 0.3f);
    const std::vector<float> edited = shared.image();
    checkMeshes(shared, 2, "one copy edited");
    check(difference(edited, first) > 0.01, "the edit shows");
    checkSame(edited, apart.image(), "the edit changes that copy alone");
    fillMesh(UsdGeomMesh(stage->GetPrimAtPath(copyPath(5))), 0.1f);
    fillMesh(UsdGeomMesh(apartStage->GetPrimAtPath(copyPath(5))), 0.1f);
    checkSame(shared.image(), first, "undone, the first image is back");
    checkMeshes(shared, 1, "edit undone");

    UsdGeomMesh(stage->GetPrimAtPath(copyPath(2))).CreateDoubleSidedAttr().Set(true);
    shared.image();
    checkMeshes(shared, 2, "one copy double-sided");
    UsdGeomMesh(stage->GetPrimAtPath(copyPath(2))).CreateDoubleSidedAttr().Set(false);

    // The light tree reads the meshes after the GPU got them.
    for (const UsdStageRefPtr& s : {stage, apartStage})
        UsdShadeShader(s->GetPrimAtPath(SdfPath("/World/Material1/Surface")))
            .GetInput(TfToken("emissiveColor"))
            .Set(GfVec3f(4.0f));
    const std::vector<float> lit = shared.image();
    check(difference(lit, first) > 0.5, "made emissive, copies glow");
    checkSame(lit, Viewport(stage).image(), "and light the scene as they do in a fresh render");

    // Copies come and go.
    for (int i = 1; i < kCopies; ++i)
        stage->RemovePrim(copyPath(i));
    shared.image();
    checkMeshes(shared, 1, "one copy left");
    stage->RemovePrim(copyPath(0));
    UsdGeomMesh other = UsdGeomMesh::Define(stage, SdfPath("/World/Other"));
    fillMesh(other, 0.2f);
    shared.image();
    checkMeshes(shared, 1, "another mesh in their place");
    // Another shape's acceleration structure compacts to a slightly different size.
    const int64_t left = shared.stat("geometryBytes");
    check(left > 0 && left < bytes * 3 / 2,
          TfStringPrintf("the memory of removed meshes is given back (%lld bytes left)", (long long)left));

    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
