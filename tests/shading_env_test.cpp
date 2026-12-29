// Runtime shading environment & Hydra boundary verification (Layer 3):
//   1. Texture sampling: MaterialX address modes (periodic, clamp, mirror, constant, mixed),
//      uv_scale/uv_offset, missing-file default, UDIM sets, sRGB vs raw color spaces, grayscale
//      swizzle, HDR float32 (> 65504), UsdUVTexture (sourceColorSpace, scale/bias, wrapS/T) and
//      UsdTransform2d rotation.
//   2. Coordinate spaces & transforms under non-uniform scale + rotation + translation AND
//      negative-determinant mirror: position, normal, tangent, bitangent (object & world),
//      transformpoint, transformvector, transformnormal, and normalmap.
//   3. Primvars across all 4 USD interpolations (constant, uniform, vertex, faceVarying) via
//      ND_geompropvalue and UsdPrimvarReader, plus missing-primvar fallback.
//   4. UsdPreviewSurface opacityThreshold cut-outs.
#include "engine.h"
#include "viewport.h"

#include <pxr/base/gf/colorSpace.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <string>
#include "platform.h"
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

std::vector<std::string> tempFiles;

std::string tempPath(const std::string& name)
{
    const std::string p = ucrTempPath("ucr_env_" + std::to_string(ucrProcessId()) + "_" + name);
    tempFiles.push_back(p);
    return p;
}

void cleanupTempFiles()
{
    for (const std::string& p : tempFiles)
        std::error_code ec, ignore = (std::filesystem::remove(p, ec), ec);
}

float srgbToLinear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// Writes an 8-bit PNG (rows bottom-to-top in `rowsBottomUp`: row 0 is v=0).
std::string writePng8(const std::string& name, int w, int h, int channels,
                      const std::vector<uint8_t>& rowsBottomUp)
{
    const std::string path = tempPath(name);
    // HioImage::Write expects top-to-bottom rows.
    std::vector<uint8_t> topDown(size_t(w) * size_t(h) * size_t(channels));
    for (int y = 0; y < h; ++y)
    {
        const uint8_t* src = rowsBottomUp.data() + size_t(h - 1 - y) * size_t(w) * size_t(channels);
        uint8_t* dst = topDown.data() + size_t(y) * size_t(w) * size_t(channels);
        std::copy(src, src + size_t(w) * size_t(channels), dst);
    }
    HioImage::StorageSpec spec;
    spec.width = w;
    spec.height = h;
    spec.format = channels == 1 ? HioFormatUNorm8 : (channels == 3 ? HioFormatUNorm8Vec3 : HioFormatUNorm8Vec4);
    spec.data = topDown.data();
    HioImageSharedPtr img = HioImage::OpenForWriting(path);
    check(img && img->Write(spec), "wrote " + name);
    return path;
}

std::string writeExrFloat4(const std::string& name, int w, int h, const std::vector<float>& rowsBottomUp)
{
    const std::string path = tempPath(name);
    std::vector<float> topDown(size_t(w) * size_t(h) * 4);
    for (int y = 0; y < h; ++y)
    {
        const float* src = rowsBottomUp.data() + size_t(h - 1 - y) * size_t(w) * 4;
        float* dst = topDown.data() + size_t(y) * size_t(w) * 4;
        std::copy(src, src + size_t(w) * 4, dst);
    }
    HioImage::StorageSpec spec;
    spec.width = w;
    spec.height = h;
    spec.format = HioFormatFloat32Vec4;
    spec.data = topDown.data();
    HioImageSharedPtr img = HioImage::OpenForWriting(path);
    check(img && img->Write(spec), "wrote " + name);
    return path;
}

// Renders a single quad facing +Z in [-1, 1]^2 with custom UVs, and returns the float RGBA image.
// Using an orthographic-like narrow camera at (0, 0, 10) or looking straight at origin;
// helper maps normalized quad coords (qx, qy) in [-1, 1]^2 to image pixel.
Image renderStage(UsdStageRefPtr stage, const GfVec3d& eye, const GfVec3d& target, const GfVec3d& up, int samples = 1,
                  double frame = 0.0, const std::string& renderingColorSpace = {})
{
    UsdGeomCamera camera = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
    camera.CreateFocalLengthAttr().Set(50.0f);
    camera.CreateHorizontalApertureAttr().Set(20.0f);
    camera.CreateVerticalApertureAttr().Set(20.0f);
    camera.MakeMatrixXform().Set(GfMatrix4d(1.0).SetLookAt(eye, target, up).GetInverse());

    UsdImagingGLEngine engine{ucrEngineParameters()};
    check(engine.SetRendererPlugin(TfToken("HdUcrRendererPlugin")), "renderer loads");
    engine.SetEnablePresentation(false);
    engine.SetRendererSetting(TfToken("ucr:maxSamples"), VtValue(samples));
    engine.SetRendererSetting(TfToken("ucr:noiseThreshold"), VtValue(0.0f));
    engine.SetRendererSetting(TfToken("ucr:interactiveDenoise"), VtValue(false));
    engine.SetRendererSetting(TfToken("ucr:clampIndirect"), VtValue(0.0f));
    if (frame != 0.0)
        engine.SetRendererSetting(TfToken("ucr:frame"), VtValue(float(frame)));
    if (!renderingColorSpace.empty())
        engine.SetRendererSetting(TfToken("ucr:renderingColorSpace"), VtValue(renderingColorSpace));
    engine.SetCameraPath(SdfPath("/Camera"));
    engine.SetRenderViewport(GfVec4d(0, 0, kSize, kSize));
    engine.SetRendererAovs({HdAovTokens->color});

    UsdImagingGLRenderParams params;
    params.frame = UsdTimeCode(frame);
    for (int i = 0; i < 100000 && (i == 0 || !engine.IsConverged()); ++i)
        engine.Render(stage->GetPseudoRoot(), params);

    Image out(kSize * kSize * 4, 0.0f);
    if (HdRenderBuffer* buf = engine.GetAovRenderBuffer(HdAovTokens->color))
    {
        buf->Resolve();
        const void* data = buf->Map();
        const size_t comps = HdGetComponentCount(buf->GetFormat());
        const HdFormat type = HdGetComponentFormat(buf->GetFormat());
        for (size_t p = 0; p < kSize * kSize; ++p)
            for (size_t c = 0; c < comps; ++c)
            {
                const size_t i = p * comps + c;
                out[p * 4 + c] = type == HdFormatFloat16 ? float(static_cast<const GfHalf*>(data)[i])
                                                         : static_cast<const float*>(data)[i];
            }
        buf->Unmap();
    }
    return out;
}

GfVec3f pixelAt(const Image& img, int x, int y)
{
    const size_t p = size_t(y * kSize + x) * 4;
    return GfVec3f(img[p], img[p + 1], img[p + 2]);
}

GfVec3f centerPixel(const Image& img)
{
    return pixelAt(img, kSize / 2, kSize / 2);
}

// Average of a 5x5 patch around (x, y) to stay robust to subpixel jitter.
GfVec3f patchMean(const Image& img, int cx, int cy, int half = 2)
{
    GfVec3f sum(0.0f);
    int n = 0;
    for (int y = cy - half; y <= cy + half; ++y)
        for (int x = cx - half; x <= cx + half; ++x)
        {
            sum += pixelAt(img, x, y);
            ++n;
        }
    return sum / float(n);
}

bool near3(const GfVec3f& a, const GfVec3f& b, float tol = 0.02f)
{
    for (int c = 0; c < 3; ++c)
    {
        const float scale = std::max(1.0f, std::max(std::fabs(a[c]), std::fabs(b[c])));
        if (std::fabs(a[c] - b[c]) > tol * scale)
            return false;
    }
    return true;
}

std::string fmt3(const GfVec3f& v)
{
    char buf[96];
    std::snprintf(buf, sizeof(buf), "(%.4f, %.4f, %.4f)", v[0], v[1], v[2]);
    return buf;
}

// Quad in XY plane [-1, 1]^2 facing +Z with custom UV range [u0, u1] x [v0, v1].
UsdStageRefPtr makeQuadStage(float u0, float u1, float v0, float v1,
                             const GfMatrix4d& xform = GfMatrix4d(1.0))
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Quad"));
    mesh.CreatePointsAttr().Set(VtVec3fArray({{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}));
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray({4}));
    mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray({0, 1, 2, 3}));
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    mesh.CreateDoubleSidedAttr().Set(true);
    mesh.MakeMatrixXform().Set(xform);
    UsdGeomPrimvarsAPI pv(mesh);
    pv.CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
        .Set(VtVec2fArray({{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}}));
    return stage;
}

// Attach an open_pbr_surface whose ONLY contribution is emission_color (base_weight=0, specular_weight=0).
UsdShadeShader makeEmissiveOpenPbr(const UsdStageRefPtr& stage, const char* primPath = "/Quad")
{
    UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
    UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
    surf.CreateIdAttr().Set(TfToken("ND_open_pbr_surface_surfaceshader"));
    surf.CreateInput(TfToken("base_weight"), SdfValueTypeNames->Float).Set(0.0f);
    surf.CreateInput(TfToken("specular_weight"), SdfValueTypeNames->Float).Set(0.0f);
    surf.CreateInput(TfToken("emission_luminance"), SdfValueTypeNames->Float).Set(1.0f);
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("out"), SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath(primPath))).Bind(mat);
    return surf;
}

// For a camera at (0, 0, 5) with focalLength=50, aperture=20:
// Half-width at z=0 is 5 * (10 / 50) = 1.0, so [-1, 1]^2 fills the ENTIRE viewport!
// Pixel (x, y) (with y=0 at bottom in Hydra render buffer):
//   qx = (x + 0.5) / kSize * 2 - 1, qy = (y + 0.5) / kSize * 2 - 1.
int quadCoordToPixel(float q)
{
    return std::clamp(int(std::lround((q * 0.5f + 0.5f) * float(kSize) - 0.5f)), 2, kSize - 3);
}

// ================================================================================================
// 1. Textures: address modes, uv_scale/offset, missing default, UDIMs, color spaces, grayscale, HDR
// ================================================================================================
void testTextures()
{
    // 2x2 RGBA PNG with 4 distinct quadrant colors (rows bottom-to-top):
    //   BL (u<0.5, v<0.5): (0.20, 0.80, 0.40) -> (51, 204, 102)
    //   BR (u>0.5, v<0.5): (0.86, 0.24, 0.16) -> (220, 61, 41)
    //   TL (u<0.5, v>0.5): (0.16, 0.31, 0.90) -> (41, 79, 230)
    //   TR (u>0.5, v>0.5): (0.94, 0.86, 0.12) -> (240, 219, 31)
    const GfVec3f cBL(51 / 255.0f, 204 / 255.0f, 102 / 255.0f);
    const GfVec3f cBR(220 / 255.0f, 61 / 255.0f, 41 / 255.0f);
    const GfVec3f cTL(41 / 255.0f, 79 / 255.0f, 230 / 255.0f);
    const GfVec3f cTR(240 / 255.0f, 219 / 255.0f, 31 / 255.0f);
    const GfVec3f cDef(0.90f, 0.10f, 0.50f);

    const std::vector<uint8_t> quad2x2 = {
        51, 204, 102, 255,   220, 61, 41, 255,
        41, 79, 230, 255,    240, 219, 31, 255,
    };
    const std::string png2x2 = writePng8("quad2x2.png", 2, 2, 4, quad2x2);

    // Helper: render quad with UVs in [-1, 2] x [-1, 2], sample at exact UV (u, v) by converting to quad coord.
    auto evalAtUv = [&](const std::string& uMode, const std::string& vMode,
                        const std::string& file, const std::string& cs = "") -> Image {
        UsdStageRefPtr stage = makeQuadStage(-1.0f, 2.0f, -1.0f, 2.0f);
        UsdShadeShader surf = makeEmissiveOpenPbr(stage);
        UsdShadeShader img = UsdShadeShader::Define(stage, SdfPath("/Mat/Img"));
        img.CreateIdAttr().Set(TfToken("ND_image_color3"));
        UsdShadeInput fileIn = img.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
        fileIn.Set(SdfAssetPath(file));
        if (!cs.empty())
            fileIn.GetAttr().SetColorSpace(TfToken(cs));
        img.CreateInput(TfToken("uaddressmode"), SdfValueTypeNames->String).Set(uMode);
        img.CreateInput(TfToken("vaddressmode"), SdfValueTypeNames->String).Set(vMode);
        img.CreateInput(TfToken("default"), SdfValueTypeNames->Color3f).Set(cDef);
        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(img.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        return renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1);
    };

    // Convert UV in [-1, 2] to pixel coordinate.
    auto sampleUv = [](const Image& img, float u, float v) {
        const float qx = (u - (-1.0f)) / 3.0f * 2.0f - 1.0f;
        const float qy = (v - (-1.0f)) / 3.0f * 2.0f - 1.0f;
        return pixelAt(img, quadCoordToPixel(qx), quadCoordToPixel(qy));
    };

    // Note: texel centers in a 2x2 image are at 0.25 and 0.75, where bilinear filter returns the
    // exact texel color with zero blending.
    // 1a. Periodic: (-0.75, -0.75) wraps to (0.25, 0.25) = BL; (1.75, 1.25) wraps to (0.75, 0.25) = BR.
    {
        const Image img = evalAtUv("periodic", "periodic", png2x2);
        const GfVec3f p0 = sampleUv(img, 0.25f, 0.25f);
        const GfVec3f pNeg = sampleUv(img, -0.75f, -0.75f);
        const GfVec3f pPos = sampleUv(img, 1.75f, 1.25f);
        check(near3(p0, cBL), "tex periodic (0.25,0.25) got " + fmt3(p0) + " exp " + fmt3(cBL));
        check(near3(pNeg, cBL), "tex periodic (-0.75,-0.75) got " + fmt3(pNeg) + " exp " + fmt3(cBL));
        check(near3(pPos, cBR), "tex periodic (1.75,1.25) got " + fmt3(pPos) + " exp " + fmt3(cBR));
    }
    // 1b. Clamp: (-0.5, 0.25) -> BL; (1.5, 1.5) -> TR; (-0.5, 1.5) -> TL.
    {
        const Image img = evalAtUv("clamp", "clamp", png2x2);
        const GfVec3f pL = sampleUv(img, -0.5f, 0.25f);
        const GfVec3f pTR = sampleUv(img, 1.5f, 1.5f);
        const GfVec3f pTL = sampleUv(img, -0.5f, 1.5f);
        check(near3(pL, cBL), "tex clamp (-0.5,0.25) got " + fmt3(pL) + " exp " + fmt3(cBL));
        check(near3(pTR, cTR), "tex clamp (1.5,1.5) got " + fmt3(pTR) + " exp " + fmt3(cTR));
        check(near3(pTL, cTL), "tex clamp (-0.5,1.5) got " + fmt3(pTL) + " exp " + fmt3(cTL));
    }
    // 1c. Mirror: (-0.25, 0.25) mirrors to (0.25, 0.25) = BL; (-0.75, 0.25) mirrors to (0.75, 0.25) = BR;
    //             (1.25, 0.25) mirrors to (0.75, 0.25) = BR; (0.25, 1.75) mirrors to (0.25, 0.25) = BL.
    {
        const Image img = evalAtUv("mirror", "mirror", png2x2);
        const GfVec3f p1 = sampleUv(img, -0.25f, 0.25f);
        const GfVec3f p2 = sampleUv(img, -0.75f, 0.25f);
        const GfVec3f p3 = sampleUv(img, 1.25f, 0.25f);
        const GfVec3f p4 = sampleUv(img, 0.25f, 1.75f);
        check(near3(p1, cBL), "tex mirror (-0.25,0.25) got " + fmt3(p1) + " exp " + fmt3(cBL));
        check(near3(p2, cBR), "tex mirror (-0.75,0.25) got " + fmt3(p2) + " exp " + fmt3(cBR));
        check(near3(p3, cBR), "tex mirror (1.25,0.25) got " + fmt3(p3) + " exp " + fmt3(cBR));
        check(near3(p4, cBL), "tex mirror (0.25,1.75) got " + fmt3(p4) + " exp " + fmt3(cBL));
    }
    // 1d. Constant: inside reads texture; outside returns default.
    {
        const Image img = evalAtUv("constant", "constant", png2x2);
        const GfVec3f pIn = sampleUv(img, 0.75f, 0.75f);
        const GfVec3f pOutU = sampleUv(img, -0.3f, 0.5f);
        const GfVec3f pOutV = sampleUv(img, 0.5f, 1.3f);
        check(near3(pIn, cTR), "tex constant inside got " + fmt3(pIn) + " exp " + fmt3(cTR));
        check(near3(pOutU, cDef), "tex constant u<0 got " + fmt3(pOutU) + " exp " + fmt3(cDef));
        check(near3(pOutV, cDef), "tex constant v>1 got " + fmt3(pOutV) + " exp " + fmt3(cDef));
    }
    // 1e. Mixed: u=periodic, v=constant.
    {
        const Image img = evalAtUv("periodic", "constant", png2x2);
        const GfVec3f pWrapU = sampleUv(img, 1.25f, 0.25f);  // u wraps to 0.25 -> BL
        const GfVec3f pOutV = sampleUv(img, 0.25f, -0.3f);   // v out -> default
        check(near3(pWrapU, cBL), "tex mixed periodic/constant u>1 got " + fmt3(pWrapU) + " exp " + fmt3(cBL));
        check(near3(pOutV, cDef), "tex mixed periodic/constant v<0 got " + fmt3(pOutV) + " exp " + fmt3(cDef));
    }
    // 1f. Missing file fallback.
    {
        const Image img = evalAtUv("clamp", "clamp", ucrTempPath("does_not_exist_ucr_12345.png"));
        const GfVec3f p = centerPixel(img);
        check(near3(p, cDef), "tex missing file fallback got " + fmt3(p) + " exp " + fmt3(cDef));
    }
    // 1g. UDIM set: 1001 and 1002 present, 1003 missing -> default.
    {
        const GfVec3f c1001(0.8f, 0.2f, 0.1f), c1002(0.1f, 0.7f, 0.9f);
        std::vector<float> t1(16), t2(16);
        for (int i = 0; i < 4; ++i)
        {
            t1[i * 4 + 0] = c1001[0]; t1[i * 4 + 1] = c1001[1]; t1[i * 4 + 2] = c1001[2]; t1[i * 4 + 3] = 1.0f;
            t2[i * 4 + 0] = c1002[0]; t2[i * 4 + 1] = c1002[1]; t2[i * 4 + 2] = c1002[2]; t2[i * 4 + 3] = 1.0f;
        }
        const std::string p1001 = writeExrFloat4("udim.1001.exr", 2, 2, t1);
        writeExrFloat4("udim.1002.exr", 2, 2, t2);
        const std::string pattern = p1001.substr(0, p1001.find("1001")) + "<UDIM>.exr";

        UsdStageRefPtr stage = makeQuadStage(0.0f, 3.0f, 0.0f, 1.0f);
        UsdShadeShader surf = makeEmissiveOpenPbr(stage);
        UsdShadeShader imgNode = UsdShadeShader::Define(stage, SdfPath("/Mat/Img"));
        imgNode.CreateIdAttr().Set(TfToken("ND_image_color3"));
        imgNode.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).Set(SdfAssetPath(pattern));
        imgNode.CreateInput(TfToken("default"), SdfValueTypeNames->Color3f).Set(cDef);
        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(imgNode.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        const Image img = renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1);

        auto atU = [&](float u) {
            return pixelAt(img, quadCoordToPixel(u / 3.0f * 2.0f - 1.0f), kSize / 2);
        };
        check(near3(atU(0.5f), c1001), "udim tile 1001 got " + fmt3(atU(0.5f)) + " exp " + fmt3(c1001));
        check(near3(atU(1.5f), c1002), "udim tile 1002 got " + fmt3(atU(1.5f)) + " exp " + fmt3(c1002));
        check(near3(atU(2.5f), cDef), "udim missing tile 1003 got " + fmt3(atU(2.5f)) + " exp " + fmt3(cDef));
    }
    // 1h. Color spaces (raw vs srgb_texture on MaterialX image & UsdUVTexture), grayscale, HDR > 65504.
    {
        const uint8_t r8 = 128, g8 = 64, b8 = 192;
        const std::vector<uint8_t> solid = {r8, g8, b8, 255, r8, g8, b8, 255, r8, g8, b8, 255, r8, g8, b8, 255};
        const std::string solidPng = writePng8("solid_cs.png", 2, 2, 4, solid);
        const GfVec3f expRaw(r8 / 255.0f, g8 / 255.0f, b8 / 255.0f);
        const GfVec3f expSrgb(srgbToLinear(expRaw[0]), srgbToLinear(expRaw[1]), srgbToLinear(expRaw[2]));

        const Image imgRaw = evalAtUv("clamp", "clamp", solidPng, "raw");
        const Image imgSrgb = evalAtUv("clamp", "clamp", solidPng, "srgb_texture");
        check(near3(centerPixel(imgRaw), expRaw, 0.01f),
              "tex mtlx raw got " + fmt3(centerPixel(imgRaw)) + " exp " + fmt3(expRaw));
        check(near3(centerPixel(imgSrgb), expSrgb, 0.01f),
              "tex mtlx srgb_texture got " + fmt3(centerPixel(imgSrgb)) + " exp " + fmt3(expSrgb));
        // sRGB by its other names, the first of them OpenUSD's own.
        for (const char* name : {"srgb_rec709_scene", "srgb_rec709", "srgb", "sRGB", "srgb_display"})
        {
            const GfVec3f got = centerPixel(evalAtUv("clamp", "clamp", solidPng, name));
            check(near3(got, expSrgb, 0.01f),
                  std::string("tex mtlx ") + name + " got " + fmt3(got) + " exp " + fmt3(expSrgb));
        }

        // UsdUVTexture: sourceColorSpace raw vs sRGB, scale/bias, and UsdTransform2d rotation=90.
        auto evalUsdTex = [&](const std::string& srcCs, const GfVec4f& scale, const GfVec4f& bias) {
            UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
            UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
            UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
            surf.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
            surf.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
            surf.CreateInput(TfToken("ior"), SdfValueTypeNames->Float).Set(1.0f);
            UsdShadeShader tex = UsdShadeShader::Define(stage, SdfPath("/Mat/Tex"));
            tex.CreateIdAttr().Set(TfToken("UsdUVTexture"));
            tex.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).Set(SdfAssetPath(solidPng));
            tex.CreateInput(TfToken("sourceColorSpace"), SdfValueTypeNames->Token).Set(TfToken(srcCs));
            tex.CreateInput(TfToken("scale"), SdfValueTypeNames->Float4).Set(scale);
            tex.CreateInput(TfToken("bias"), SdfValueTypeNames->Float4).Set(bias);
            surf.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f)
                .ConnectToSource(tex.CreateOutput(TfToken("rgb"), SdfValueTypeNames->Color3f));
            mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
            UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath("/Quad"))).Bind(mat);
            return centerPixel(renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1));
        };
        const GfVec3f uRaw = evalUsdTex("raw", GfVec4f(1, 1, 1, 1), GfVec4f(0, 0, 0, 0));
        const GfVec3f uSrgb = evalUsdTex("sRGB", GfVec4f(1, 1, 1, 1), GfVec4f(0, 0, 0, 0));
        const GfVec3f uScaled = evalUsdTex("raw", GfVec4f(0.5f, 2.0f, 1.0f, 1.0f), GfVec4f(0.1f, 0.05f, 0.0f, 0.0f));
        const GfVec3f expScaled(expRaw[0] * 0.5f + 0.1f, expRaw[1] * 2.0f + 0.05f, expRaw[2]);
        check(near3(uRaw, expRaw, 0.01f), "UsdUVTexture raw got " + fmt3(uRaw) + " exp " + fmt3(expRaw));
        check(near3(uSrgb, expSrgb, 0.01f), "UsdUVTexture sRGB got " + fmt3(uSrgb) + " exp " + fmt3(expSrgb));
        check(near3(uScaled, expScaled, 0.01f), "UsdUVTexture scale/bias got " + fmt3(uScaled) + " exp " + fmt3(expScaled));

        // 1-channel grayscale PNG swizzle -> (g, g, g).
        const uint8_t gval = 153;
        const std::string grayPng = writePng8("gray.png", 2, 2, 1, {gval, gval, gval, gval});
        const GfVec3f pGray = centerPixel(evalAtUv("clamp", "clamp", grayPng, "raw"));
        const GfVec3f expGray(gval / 255.0f);
        check(near3(pGray, expGray, 0.01f), "tex grayscale swizzle got " + fmt3(pGray) + " exp " + fmt3(expGray));

        // Float32 HDR EXR with value > 65504 (must stay Rgba32Float, not overflow half).
        const GfVec3f hdr(2.5f, 0.25f, 70000.0f);
        std::vector<float> hdrData(16);
        for (int i = 0; i < 4; ++i)
        {
            hdrData[i * 4 + 0] = hdr[0]; hdrData[i * 4 + 1] = hdr[1];
            hdrData[i * 4 + 2] = hdr[2]; hdrData[i * 4 + 3] = 1.0f;
        }
        const std::string hdrExr = writeExrFloat4("hdr32.exr", 2, 2, hdrData);
        const GfVec3f pHdr = centerPixel(evalAtUv("clamp", "clamp", hdrExr));
        check(near3(pHdr, hdr, 0.01f), "tex float32 HDR > 65504 got " + fmt3(pHdr) + " exp " + fmt3(hdr));

        // UsdTransform2d rotation = +90 degrees CCW (USD spec; IMP_UsdTransform2d negates rotation
        // before calling clockwise rotate2d):
        // At UV (0.25, 0.75) [TL], CCW +90 deg maps (x, y) -> (-y, x) = (-0.75, 0.25);
        // with periodic wrap -> (0.25, 0.25) = BL!
        {
            UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
            UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
            UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
            surf.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
            surf.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
            surf.CreateInput(TfToken("ior"), SdfValueTypeNames->Float).Set(1.0f);
            UsdShadeShader st = UsdShadeShader::Define(stage, SdfPath("/Mat/St"));
            st.CreateIdAttr().Set(TfToken("UsdPrimvarReader_float2"));
            st.CreateInput(TfToken("varname"), SdfValueTypeNames->String).Set(std::string("st"));
            UsdShadeShader x2d = UsdShadeShader::Define(stage, SdfPath("/Mat/X2d"));
            x2d.CreateIdAttr().Set(TfToken("UsdTransform2d"));
            x2d.CreateInput(TfToken("in"), SdfValueTypeNames->Float2)
                .ConnectToSource(st.CreateOutput(TfToken("result"), SdfValueTypeNames->Float2));
            x2d.CreateInput(TfToken("rotation"), SdfValueTypeNames->Float).Set(90.0f);
            UsdShadeShader tex = UsdShadeShader::Define(stage, SdfPath("/Mat/Tex"));
            tex.CreateIdAttr().Set(TfToken("UsdUVTexture"));
            tex.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).Set(SdfAssetPath(png2x2));
            tex.CreateInput(TfToken("sourceColorSpace"), SdfValueTypeNames->Token).Set(TfToken("raw"));
            tex.CreateInput(TfToken("wrapS"), SdfValueTypeNames->Token).Set(TfToken("periodic"));
            tex.CreateInput(TfToken("wrapT"), SdfValueTypeNames->Token).Set(TfToken("periodic"));
            tex.CreateInput(TfToken("st"), SdfValueTypeNames->Float2)
                .ConnectToSource(x2d.CreateOutput(TfToken("result"), SdfValueTypeNames->Float2));
            surf.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f)
                .ConnectToSource(tex.CreateOutput(TfToken("rgb"), SdfValueTypeNames->Color3f));
            mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
            UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath("/Quad"))).Bind(mat);
            const Image img = renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1);
            // Sample at quad TL (u=0.25, v=0.75 -> qx=-0.5, qy=0.5).
            const GfVec3f pRot = pixelAt(img, quadCoordToPixel(-0.5f), quadCoordToPixel(0.5f));
            check(near3(pRot, cBL, 0.02f), "UsdTransform2d rot90 at TL got " + fmt3(pRot) + " exp " + fmt3(cBL));
        }
    }
}

// ================================================================================================
// 2. Coordinate spaces & transforms under non-uniform scale + rotation + translation AND mirror
// ================================================================================================
void testCoordinateSpaces(const std::string& label, const GfMatrix4d& xform)
{
    // Quad center in object space is (0, 0, 0), N_obj = (0, 0, 1), T_obj = (1, 0, 0), B_obj = (0, 1, 0).
    // Compute exact analytic world-space values using GfMatrix4d (row-vector convention: p' = p * M).
    const GfVec3d pWorldD = xform.Transform(GfVec3d(0, 0, 0));
    const GfVec3f pWorld(pWorldD);
    // Outward normal transforms by inverse-transpose of the 3x3 part.
    const GfMatrix3d m3 = xform.ExtractRotationMatrix(); // not for scale; use full 3x3 below
    (void)m3;
    const GfMatrix4d invT = xform.GetInverse().GetTranspose();
    GfVec3d nWorldD = invT.TransformDir(GfVec3d(0, 0, 1)).GetNormalized();
    // Place camera along +nWorld from pWorld so frontFacing is true.
    const GfVec3d eye = pWorldD + nWorldD * 3.0;
    const GfVec3d upHint = std::fabs(nWorldD[1]) < 0.9 ? GfVec3d(0, 1, 0) : GfVec3d(1, 0, 0);
    const GfVec3f nWorld(nWorldD);

    // Tangent from st derivatives: dp/du = xform.TransformDir((2,0,0)), projected orthogonal to nWorld.
    const GfVec3d rawT = xform.TransformDir(GfVec3d(1, 0, 0));
    const GfVec3d rawB = xform.TransformDir(GfVec3d(0, 1, 0));
    const GfVec3d tWorldD = (rawT - nWorldD * GfDot(nWorldD, rawT)).GetNormalized();
    const double handed = GfDot(GfCross(nWorldD, tWorldD), rawB) < 0.0 ? -1.0 : 1.0;
    const GfVec3d bWorldD = GfCross(nWorldD, tWorldD) * handed;
    const GfVec3f tWorld(tWorldD), bWorld(bWorldD);

    // Object-space tangent & bitangent (inverse-transformed back to object space and normalized).
    const GfMatrix4d invXform = xform.GetInverse();
    const GfVec3f tObj(invXform.TransformDir(tWorldD).GetNormalized());
    const GfVec3f bObj(invXform.TransformDir(bWorldD).GetNormalized());

    // Helper: wire any vector3 node into emission = node * 0.25 + 0.5, render, decode center pixel.
    // The camera is straight above the quad unless from says otherwise.
    auto evalVec = [&](const std::function<UsdShadeOutput(const UsdStageRefPtr&)>& buildNode,
                       const GfVec3d* from = nullptr) -> GfVec3f {
        UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f, xform);
        UsdShadeShader surf = makeEmissiveOpenPbr(stage);
        UsdShadeOutput vOut = buildNode(stage);

        UsdShadeShader mul = UsdShadeShader::Define(stage, SdfPath("/Mat/EncMul"));
        mul.CreateIdAttr().Set(TfToken("ND_multiply_vector3FA"));
        mul.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f).ConnectToSource(vOut);
        mul.CreateInput(TfToken("in2"), SdfValueTypeNames->Float).Set(0.25f);

        UsdShadeShader add = UsdShadeShader::Define(stage, SdfPath("/Mat/EncAdd"));
        add.CreateIdAttr().Set(TfToken("ND_add_vector3FA"));
        add.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f)
            .ConnectToSource(mul.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));
        add.CreateInput(TfToken("in2"), SdfValueTypeNames->Float).Set(0.5f);

        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(add.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f));

        const Image img = renderStage(stage, from ? *from : eye, pWorldD, upHint, 1);
        const GfVec3f enc = centerPixel(img);
        return (enc - GfVec3f(0.5f)) * 4.0f;
    };

    auto geomNode = [](const std::string& nd, const std::string& space) {
        return [nd, space](const UsdStageRefPtr& stage) {
            UsdShadeShader n = UsdShadeShader::Define(stage, SdfPath("/Mat/Probe"));
            n.CreateIdAttr().Set(TfToken(nd));
            n.CreateInput(TfToken("space"), SdfValueTypeNames->String).Set(space);
            return n.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f);
        };
    };

    // Position (object & world)
    const GfVec3f gotPObj = evalVec(geomNode("ND_position_vector3", "object"));
    const GfVec3f gotPWld = evalVec(geomNode("ND_position_vector3", "world"));
    check(near3(gotPObj, GfVec3f(0, 0, 0), 0.05f), label + " position(object) got " + fmt3(gotPObj));
    check(near3(gotPWld, pWorld, 0.05f), label + " position(world) got " + fmt3(gotPWld) + " exp " + fmt3(pWorld));

    // Normal (object & world)
    const GfVec3f gotNObj = evalVec(geomNode("ND_normal_vector3", "object"));
    const GfVec3f gotNWld = evalVec(geomNode("ND_normal_vector3", "world"));
    check(near3(gotNObj, GfVec3f(0, 0, 1), 0.02f), label + " normal(object) got " + fmt3(gotNObj));
    check(near3(gotNWld, nWorld, 0.02f), label + " normal(world) got " + fmt3(gotNWld) + " exp " + fmt3(nWorld));

    // Tangent & Bitangent (object & world)
    const GfVec3f gotTObj = evalVec(geomNode("ND_tangent_vector3", "object"));
    const GfVec3f gotTWld = evalVec(geomNode("ND_tangent_vector3", "world"));
    const GfVec3f gotBObj = evalVec(geomNode("ND_bitangent_vector3", "object"));
    const GfVec3f gotBWld = evalVec(geomNode("ND_bitangent_vector3", "world"));
    check(near3(gotTWld, tWorld, 0.02f), label + " tangent(world) got " + fmt3(gotTWld) + " exp " + fmt3(tWorld));
    check(near3(gotBWld, bWorld, 0.02f), label + " bitangent(world) got " + fmt3(gotBWld) + " exp " + fmt3(bWorld));
    check(near3(gotTObj, tObj, 0.02f), label + " tangent(object) got " + fmt3(gotTObj) + " exp " + fmt3(tObj));
    check(near3(gotBObj, bObj, 0.02f), label + " bitangent(object) got " + fmt3(gotBObj) + " exp " + fmt3(bObj));

    // The view direction goes from the eye to the surface, here seen from the side.
    const GfVec3d aside = pWorldD + (nWorldD + tWorldD * 0.6 - bWorldD * 0.4) * 2.0;
    const GfVec3d viewWorld = (pWorldD - aside).GetNormalized();
    const GfVec3f viewObj(invXform.TransformDir(viewWorld).GetNormalized());
    const GfVec3f gotVWld = evalVec(geomNode("ND_viewdirection_vector3", "world"), &aside);
    const GfVec3f gotVObj = evalVec(geomNode("ND_viewdirection_vector3", "object"), &aside);
    check(near3(gotVWld, GfVec3f(viewWorld), 0.02f),
          label + " viewdirection(world) got " + fmt3(gotVWld) + " exp " + fmt3(GfVec3f(viewWorld)));
    check(near3(gotVObj, viewObj, 0.02f), label + " viewdirection(object) got " + fmt3(gotVObj) + " exp " + fmt3(viewObj));
    // The facing ratio, which reads it by default.
    for (const bool invert : {false, true})
    {
        const GfVec3f got = evalVec([&](const UsdStageRefPtr& stage) {
            UsdShadeShader facing = UsdShadeShader::Define(stage, SdfPath("/Mat/Facing"));
            facing.CreateIdAttr().Set(TfToken("ND_facingratio_float"));
            facing.CreateInput(TfToken("invert"), SdfValueTypeNames->Bool).Set(invert);
            UsdShadeShader all = UsdShadeShader::Define(stage, SdfPath("/Mat/FacingAll"));
            all.CreateIdAttr().Set(TfToken("ND_combine3_vector3"));
            for (const char* in : {"in1", "in2", "in3"})
                all.CreateInput(TfToken(in), SdfValueTypeNames->Float)
                    .ConnectToSource(facing.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));
            return all.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f);
        }, &aside);
        const float ratio = float(-GfDot(viewWorld, nWorldD)), expected = invert ? 1.0f - ratio : ratio;
        check(near3(got, GfVec3f(expected), 0.02f), label + (invert ? " facingratio(inverted) got " : " facingratio got ") +
              fmt3(got) + " exp " + fmt3(GfVec3f(expected)));
    }

    // Transformpoint / transformvector / transformnormal (object <-> world)
    const GfVec3d testPt(0.3, -0.4, 0.2);
    const GfVec3d testVec(0.5, 0.2, -0.3);
    const GfVec3d testNrm = GfVec3d(0.3, -0.5, 0.8).GetNormalized();

    auto xformNode = [](const std::string& nd, const GfVec3f& v, const std::string& from, const std::string& to) {
        return [nd, v, from, to](const UsdStageRefPtr& stage) {
            UsdShadeShader n = UsdShadeShader::Define(stage, SdfPath("/Mat/Xform"));
            n.CreateIdAttr().Set(TfToken(nd));
            n.CreateInput(TfToken("in"), SdfValueTypeNames->Vector3f).Set(v);
            n.CreateInput(TfToken("fromspace"), SdfValueTypeNames->String).Set(from);
            n.CreateInput(TfToken("tospace"), SdfValueTypeNames->String).Set(to);
            return n.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f);
        };
    };

    const GfVec3f ptO2W = evalVec(xformNode("ND_transformpoint_vector3", GfVec3f(testPt), "object", "world"));
    const GfVec3f expPtO2W(xform.Transform(testPt));
    check(near3(ptO2W, expPtO2W, 0.02f), label + " transformpoint o->w got " + fmt3(ptO2W) + " exp " + fmt3(expPtO2W));

    const GfVec3f ptW2O = evalVec(xformNode("ND_transformpoint_vector3", expPtO2W, "world", "object"));
    check(near3(ptW2O, GfVec3f(testPt), 0.02f), label + " transformpoint w->o got " + fmt3(ptW2O) + " exp " + fmt3(GfVec3f(testPt)));

    const GfVec3f vecO2W = evalVec(xformNode("ND_transformvector_vector3", GfVec3f(testVec), "object", "world"));
    const GfVec3f expVecO2W(xform.TransformDir(testVec));
    check(near3(vecO2W, expVecO2W, 0.02f), label + " transformvector o->w got " + fmt3(vecO2W) + " exp " + fmt3(expVecO2W));

    const GfVec3f vecW2O = evalVec(xformNode("ND_transformvector_vector3", expVecO2W, "world", "object"));
    check(near3(vecW2O, GfVec3f(testVec), 0.02f), label + " transformvector w->o got " + fmt3(vecW2O) + " exp " + fmt3(GfVec3f(testVec)));

    const GfVec3f nrmO2W = evalVec(xformNode("ND_transformnormal_vector3", GfVec3f(testNrm), "object", "world"));
    const GfVec3f expNrmO2W(invT.TransformDir(testNrm).GetNormalized());
    check(near3(nrmO2W, expNrmO2W, 0.02f), label + " transformnormal o->w got " + fmt3(nrmO2W) + " exp " + fmt3(expNrmO2W));

    const GfVec3f nrmW2O = evalVec(xformNode("ND_transformnormal_vector3", expNrmO2W, "world", "object"));
    check(near3(nrmW2O, GfVec3f(testNrm), 0.02f), label + " transformnormal w->o got " + fmt3(nrmW2O) + " exp " + fmt3(GfVec3f(testNrm)));

    // Normalmap in tangent space on the transformed quad.
    const GfVec3f nmIn(0.7f, 0.3f, 0.85f);
    const GfVec2f nmScale(0.8f, 1.2f);
    const GfVec3f gotNm = evalVec([&](const UsdStageRefPtr& stage) {
        UsdShadeShader nm = UsdShadeShader::Define(stage, SdfPath("/Mat/Nm"));
        nm.CreateIdAttr().Set(TfToken("ND_normalmap_vector2"));
        nm.CreateInput(TfToken("in"), SdfValueTypeNames->Vector3f).Set(nmIn);
        nm.CreateInput(TfToken("scale"), SdfValueTypeNames->Float2).Set(nmScale);
        return nm.CreateOutput(TfToken("out"), SdfValueTypeNames->Vector3f);
    });
    const GfVec3f d = nmIn * 2.0f - GfVec3f(1.0f);
    const GfVec3f expNm = (tWorld * (d[0] * nmScale[0]) + bWorld * (d[1] * nmScale[1]) + nWorld * d[2]).GetNormalized();
    check(near3(gotNm, expNm, 0.02f), label + " normalmap got " + fmt3(gotNm) + " exp " + fmt3(expNm));
}

// ================================================================================================
// 3. Primvar interpolations: constant, uniform, vertex, faceVarying + missing fallback
// ================================================================================================
void testPrimvars()
{
    // 2x2 grid in [-1, 1]^2 facing +Z: 4 faces (BL=0, BR=1, TL=2, TR=3).
    auto makeGridStage = []() {
        UsdStageRefPtr stage = UsdStage::CreateInMemory();
        UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Grid"));
        mesh.CreatePointsAttr().Set(VtVec3fArray({
            {-1, -1, 0}, {0, -1, 0}, {1, -1, 0},
            {-1,  0, 0}, {0,  0, 0}, {1,  0, 0},
            {-1,  1, 0}, {0,  1, 0}, {1,  1, 0},
        }));
        mesh.CreateFaceVertexCountsAttr().Set(VtIntArray({4, 4, 4, 4}));
        mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray({
            0, 1, 4, 3,   // face 0: BL
            1, 2, 5, 4,   // face 1: BR
            3, 4, 7, 6,   // face 2: TL
            4, 5, 8, 7,   // face 3: TR
        }));
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        mesh.CreateDoubleSidedAttr().Set(true);
        UsdGeomPrimvarsAPI pv(mesh);
        pv.CreatePrimvar(TfToken("p_const"), SdfValueTypeNames->Color3f, UsdGeomTokens->constant)
            .Set(GfVec3f(0.3f, 0.6f, 0.9f));
        pv.CreatePrimvar(TfToken("p_unif"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->uniform)
            .Set(VtVec3fArray({{0.9f, 0.1f, 0.1f}, {0.1f, 0.9f, 0.1f}, {0.1f, 0.1f, 0.9f}, {0.9f, 0.9f, 0.1f}}));
        // Vertex primvar: (0.5*(x+1), 0.5*(y+1), 0.25)
        VtVec3fArray vcol;
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i)
                vcol.push_back(GfVec3f(0.5f * float(i), 0.5f * float(j), 0.25f));
        pv.CreatePrimvar(TfToken("p_vert"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->vertex).Set(vcol);
        // Face-varying with sharp seams across the center (different constant color per face's 4 corners).
        VtVec3fArray fvcol;
        const GfVec3f fvals[4] = {{0.8f, 0.2f, 0.3f}, {0.2f, 0.8f, 0.4f}, {0.3f, 0.2f, 0.8f}, {0.7f, 0.6f, 0.2f}};
        for (int f = 0; f < 4; ++f)
            for (int k = 0; k < 4; ++k)
                fvcol.push_back(fvals[f]);
        pv.CreatePrimvar(TfToken("p_fv"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->faceVarying).Set(fvcol);
        return stage;
    };

    auto evalPrimvar = [&](const std::string& name, const GfVec3f& fallback) {
        UsdStageRefPtr stage = makeGridStage();
        UsdShadeShader surf = makeEmissiveOpenPbr(stage, "/Grid");
        UsdShadeShader gp = UsdShadeShader::Define(stage, SdfPath("/Mat/Gp"));
        gp.CreateIdAttr().Set(TfToken("ND_geompropvalue_color3"));
        gp.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(name);
        gp.CreateInput(TfToken("default"), SdfValueTypeNames->Color3f).Set(fallback);
        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(gp.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        return renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1);
    };

    const int qL = quadCoordToPixel(-0.5f), qR = quadCoordToPixel(0.5f);
    const int qB = quadCoordToPixel(-0.5f), qT = quadCoordToPixel(0.5f);

    // Constant
    {
        const Image img = evalPrimvar("p_const", GfVec3f(0));
        check(near3(pixelAt(img, qL, qB), GfVec3f(0.3f, 0.6f, 0.9f)), "primvar constant BL");
        check(near3(pixelAt(img, qR, qT), GfVec3f(0.3f, 0.6f, 0.9f)), "primvar constant TR");
    }
    // Uniform
    {
        const Image img = evalPrimvar("p_unif", GfVec3f(0));
        check(near3(pixelAt(img, qL, qB), GfVec3f(0.9f, 0.1f, 0.1f)), "primvar uniform BL");
        check(near3(pixelAt(img, qR, qB), GfVec3f(0.1f, 0.9f, 0.1f)), "primvar uniform BR");
        check(near3(pixelAt(img, qL, qT), GfVec3f(0.1f, 0.1f, 0.9f)), "primvar uniform TL");
        check(near3(pixelAt(img, qR, qT), GfVec3f(0.9f, 0.9f, 0.1f)), "primvar uniform TR");
    }
    // Vertex (interpolated across each quad: at (-0.5, -0.5) -> (0.25, 0.25, 0.25); at (0.5, 0.5) -> (0.75, 0.75, 0.25))
    {
        const Image img = evalPrimvar("p_vert", GfVec3f(0));
        check(near3(patchMean(img, qL, qB), GfVec3f(0.25f, 0.25f, 0.25f), 0.03f), "primvar vertex BL");
        check(near3(patchMean(img, qR, qT), GfVec3f(0.75f, 0.75f, 0.25f), 0.03f), "primvar vertex TR");
    }
    // Face-varying
    {
        const Image img = evalPrimvar("p_fv", GfVec3f(0));
        check(near3(pixelAt(img, qL, qB), GfVec3f(0.8f, 0.2f, 0.3f)), "primvar faceVarying BL");
        check(near3(pixelAt(img, qR, qB), GfVec3f(0.2f, 0.8f, 0.4f)), "primvar faceVarying BR");
        check(near3(pixelAt(img, qL, qT), GfVec3f(0.3f, 0.2f, 0.8f)), "primvar faceVarying TL");
        check(near3(pixelAt(img, qR, qT), GfVec3f(0.7f, 0.6f, 0.2f)), "primvar faceVarying TR");
    }
    // Missing primvar fallback
    {
        const Image img = evalPrimvar("does_not_exist", GfVec3f(0.42f, 0.17f, 0.73f));
        check(near3(centerPixel(img), GfVec3f(0.42f, 0.17f, 0.73f)), "primvar missing fallback");
    }
}

// ================================================================================================
// 4. UsdPreviewSurface opacityThreshold cut-outs
// ================================================================================================
void testOpacityThreshold()
{
    auto evalCutout = [](float opacity, float threshold) {
        UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
        UsdLuxDomeLight dome = UsdLuxDomeLight::Define(stage, SdfPath("/Dome"));
        dome.CreateIntensityAttr().Set(1.0f);
        dome.CreateColorAttr().Set(GfVec3f(0.0f, 1.0f, 0.0f));  // green background

        UsdShadeMaterial mat = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
        UsdShadeShader surf = UsdShadeShader::Define(stage, SdfPath("/Mat/Surf"));
        surf.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
        surf.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
        surf.CreateInput(TfToken("ior"), SdfValueTypeNames->Float).Set(1.0f);
        surf.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(1.0f, 0.0f, 0.0f));
        surf.CreateInput(TfToken("opacity"), SdfValueTypeNames->Float).Set(opacity);
        surf.CreateInput(TfToken("opacityThreshold"), SdfValueTypeNames->Float).Set(threshold);
        mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
        UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath("/Quad"))).Bind(mat);
        return centerPixel(renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 4));
    };

    const GfVec3f cutOut = evalCutout(0.3f, 0.5f);
    const GfVec3f opaque = evalCutout(0.7f, 0.5f);
    check(near3(cutOut, GfVec3f(0.0f, 1.0f, 0.0f)), "opacityThreshold cut-out got " + fmt3(cutOut));
    check(near3(opaque, GfVec3f(1.0f, 0.0f, 0.0f)), "opacityThreshold opaque got " + fmt3(opaque));
}

// ================================================================================================
// 5. Frame/timeCode plumbing, ACEScg working color space, and hextiledimage end-to-end
// ================================================================================================
void testFrameColorSpaceAndHextile()
{
    // 5a. ND_frame_float and ND_time_float evaluated at frame = 48.0 (fps = 24 -> time = 2.0).
    {
        UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
        UsdShadeShader surf = makeEmissiveOpenPbr(stage);
        UsdShadeShader fNode = UsdShadeShader::Define(stage, SdfPath("/Mat/Frame"));
        fNode.CreateIdAttr().Set(TfToken("ND_frame_float"));
        UsdShadeShader tNode = UsdShadeShader::Define(stage, SdfPath("/Mat/Time"));
        tNode.CreateIdAttr().Set(TfToken("ND_time_float"));
        tNode.CreateInput(TfToken("fps"), SdfValueTypeNames->Float).Set(24.0f);
        UsdShadeShader comb = UsdShadeShader::Define(stage, SdfPath("/Mat/Comb"));
        comb.CreateIdAttr().Set(TfToken("ND_combine3_color3"));
        comb.CreateInput(TfToken("in1"), SdfValueTypeNames->Float)
            .ConnectToSource(fNode.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));
        comb.CreateInput(TfToken("in2"), SdfValueTypeNames->Float)
            .ConnectToSource(tNode.CreateOutput(TfToken("out"), SdfValueTypeNames->Float));
        comb.CreateInput(TfToken("in3"), SdfValueTypeNames->Float).Set(0.25f);
        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(comb.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        const GfVec3f px = centerPixel(renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1, 48.0));
        check(near3(px, GfVec3f(48.0f, 2.0f, 0.25f), 0.02f),
              "frame/time at frame 48 got " + fmt3(px) + " exp (48, 2, 0.25)");
    }

    // 5b. ACEScg (lin_ap1_scene) renderingColorSpace conversion for both sRGB textures and tagged constants.
    {
        const std::vector<uint8_t> red = {255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255};
        const std::string redPng = writePng8("aces_red.png", 2, 2, 4, red);
        // Textbook Rec.709 pure red (1, 0, 0) in ACEScg (AP1 D60-adapted): (0.6131, 0.0702, 0.0206).
        const GfVec3f expAp1(0.6131f, 0.0702f, 0.0206f);

        // Texture conversion: srgb_texture -> lin_ap1_scene.
        {
            UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
            UsdShadeShader surf = makeEmissiveOpenPbr(stage);
            UsdShadeShader img = UsdShadeShader::Define(stage, SdfPath("/Mat/Img"));
            img.CreateIdAttr().Set(TfToken("ND_image_color3"));
            UsdShadeInput fIn = img.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
            fIn.Set(SdfAssetPath(redPng));
            fIn.GetAttr().SetColorSpace(TfToken("srgb_texture"));
            surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
                .ConnectToSource(img.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
            const GfVec3f px =
                centerPixel(renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1, 0.0, "lin_ap1_scene"));
            check(near3(px, expAp1, 0.01f), "ACEScg texture got " + fmt3(px) + " exp " + fmt3(expAp1));
        }

        // Constant color conversion: colorSpace="lin_rec709_scene" -> lin_ap1_scene.
        {
            UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
            UsdShadeShader surf = makeEmissiveOpenPbr(stage);
            UsdShadeInput cIn = surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f);
            cIn.Set(GfVec3f(1.0f, 0.0f, 0.0f));
            cIn.GetAttr().SetColorSpace(TfToken("lin_rec709_scene"));
            const GfVec3f px =
                centerPixel(renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1, 0.0, "lin_ap1_scene"));
            check(near3(px, expAp1, 0.01f), "ACEScg constant color got " + fmt3(px) + " exp " + fmt3(expAp1));
        }
    }

    // 5c. ND_hextiledimage_color3 on a solid texture must reproduce the exact constant color.
    {
        const std::vector<uint8_t> solid = {102, 204, 51, 255, 102, 204, 51, 255, 102, 204, 51, 255, 102, 204, 51, 255};
        const std::string png = writePng8("hextile_solid.png", 2, 2, 4, solid);
        UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
        UsdShadeShader surf = makeEmissiveOpenPbr(stage);
        UsdShadeShader hex = UsdShadeShader::Define(stage, SdfPath("/Mat/Hex"));
        hex.CreateIdAttr().Set(TfToken("ND_hextiledimage_color3"));
        hex.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).Set(SdfAssetPath(png));
        hex.CreateInput(TfToken("tiling"), SdfValueTypeNames->Float2).Set(GfVec2f(3.0f, 3.0f));
        surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
            .ConnectToSource(hex.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
        const GfVec3f px = centerPixel(renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1));
        const GfVec3f exp(102.0f / 255.0f, 204.0f / 255.0f, 51.0f / 255.0f);
        check(near3(px, exp, 0.015f), "hextiledimage solid got " + fmt3(px) + " exp " + fmt3(exp));
    }

    // 5d. Texture mipmapping & ray differentials: a high-frequency 16x16 black/white checkerboard
    // tiled 32x via ND_tiledimage_color3 at 1 spp must filter smoothly to linear 0.5 (not alias to
    // binary 0/1, and sRGB mip downsampling must average in linear space -> 0.5, not srgb(0.5)=0.214).
    {
        std::vector<uint8_t> checker(16 * 16 * 4);
        for (int y = 0; y < 16; ++y)
            for (int x = 0; x < 16; ++x)
            {
                const uint8_t v = ((x + y) & 1) ? 255 : 0;
                const size_t i = size_t(y * 16 + x) * 4;
                checker[i + 0] = checker[i + 1] = checker[i + 2] = v;
                checker[i + 3] = 255;
            }
        const std::string checkerPng = writePng8("mip_checker16.png", 16, 16, 4, checker);
        for (const char* cs : {"raw", "srgb_texture"})
        {
            UsdStageRefPtr stage = makeQuadStage(0.0f, 1.0f, 0.0f, 1.0f);
            UsdShadeShader surf = makeEmissiveOpenPbr(stage);
            UsdShadeShader tile = UsdShadeShader::Define(stage, SdfPath("/Mat/Tile"));
            tile.CreateIdAttr().Set(TfToken("ND_tiledimage_color3"));
            UsdShadeInput fIn = tile.CreateInput(TfToken("file"), SdfValueTypeNames->Asset);
            fIn.Set(SdfAssetPath(checkerPng));
            fIn.GetAttr().SetColorSpace(TfToken(cs));
            tile.CreateInput(TfToken("uvtiling"), SdfValueTypeNames->Float2).Set(GfVec2f(32.0f, 32.0f));
            surf.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f)
                .ConnectToSource(tile.CreateOutput(TfToken("out"), SdfValueTypeNames->Color3f));
            const Image img = renderStage(stage, GfVec3d(0, 0, 5), GfVec3d(0, 0, 0), GfVec3d(0, 1, 0), 1);

            double sum = 0.0, sum2 = 0.0;
            int n = 0;
            for (int y = kSize / 2 - 12; y <= kSize / 2 + 12; ++y)
                for (int x = kSize / 2 - 12; x <= kSize / 2 + 12; ++x)
                {
                    const float v = pixelAt(img, x, y)[0];
                    sum += v;
                    sum2 += double(v) * double(v);
                    ++n;
                }
            const double mean = sum / double(n);
            const double var = sum2 / double(n) - mean * mean;
            check(std::fabs(mean - 0.5) < 0.025 && var < 0.005,
                  std::string("mipmap antialiasing (") + cs + ") mean=" + std::to_string(mean) +
                  " var=" + std::to_string(var));
        }
    }
}

}  // namespace

int main()
{
    testTextures();

    // Non-uniform scale + rotation + translation.
    const GfMatrix4d xformNonUniform =
        GfMatrix4d(1.0).SetScale(GfVec3d(2.0, 0.5, 1.5)) *
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 0, 1), 35.0)) *
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 1, 0), 20.0)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(0.4, -0.3, 0.2));
    testCoordinateSpaces("nonuniform", xformNonUniform);

    // Negative-determinant mirror + rotation.
    const GfMatrix4d xformMirror =
        GfMatrix4d(1.0).SetScale(GfVec3d(-1.5, 0.75, 1.0)) *
        GfMatrix4d(1.0).SetRotate(GfRotation(GfVec3d(0, 0, 1), 30.0)) *
        GfMatrix4d(1.0).SetTranslate(GfVec3d(-0.2, 0.3, -0.1));
    testCoordinateSpaces("mirror", xformMirror);

    testPrimvars();
    testOpacityThreshold();
    testFrameColorSpaceAndHextile();

    cleanupTempFiles();
    return failures == 0 ? 0 : 1;
}
