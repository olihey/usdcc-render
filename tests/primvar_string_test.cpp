// Strings and file names a material reads from primvars: one material on prims that each name a picture of
// their own, one that names none, and what an edit of a primvar or of the material does.
#include "platform.h"
#include "viewport.h"

#include <pxr/imaging/hio/image.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include <filesystem>

namespace {

std::vector<std::string> gPictures;

// A picture of one colour.
SdfAssetPath picture(const char* name, const GfVec3f& color)
{
    const std::string path =
        (std::filesystem::temp_directory_path() / (std::string(name) + "." + std::to_string(ucrProcessId()) + ".exr")).generic_string();
    std::vector<float> texels;
    for (int i = 0; i < 16; ++i)
        texels.insert(texels.end(), {color[0], color[1], color[2], 1.0f});
    HioImage::StorageSpec spec;
    spec.width = spec.height = 4;
    spec.format = HioFormatFloat32Vec4;
    spec.data = texels.data();
    HioImageSharedPtr image = HioImage::OpenForWriting(path);
    check(image && image->Write(spec), std::string("wrote ") + name);
    gPictures.push_back(path);
    return SdfAssetPath(path);
}

UsdShadeShader shader(const UsdStageRefPtr& stage, const char* path, const char* id)
{
    UsdShadeShader s = UsdShadeShader::Define(stage, SdfPath(path));
    s.CreateIdAttr().Set(TfToken(id));
    return s;
}

// Three walls side by side that face +Z.
UsdStageRefPtr walls()
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdLuxDomeLight::Define(stage, SdfPath("/Dome")).CreateIntensityAttr().Set(1e-6f);  // or there is a default light
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Mat"));
    for (int i = 0; i < 3; ++i)
    {
        UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Wall" + std::to_string(i)));
        const float x = float(i - 1);
        mesh.CreatePointsAttr().Set(VtVec3fArray{{x - 0.45f, -1, 0}, {x + 0.45f, -1, 0}, {x + 0.45f, 1, 0}, {x - 0.45f, 1, 0}});
        mesh.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
        mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
        UsdGeomPrimvarsAPI(mesh)
            .CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex)
            .Set(VtVec2fArray{{0, 0}, {1, 0}, {1, 1}, {0, 1}});
        UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(material);
    }
    return stage;
}

UsdGeomPrimvar name(const UsdStageRefPtr& stage, int wall, const char* primvar, const SdfValueTypeName& type)
{
    return UsdGeomPrimvarsAPI(stage->GetPrimAtPath(SdfPath("/Wall" + std::to_string(wall))))
        .CreatePrimvar(TfToken(primvar), type, UsdGeomTokens->constant);
}

// What the middle of each wall shows, of the colour and of its distance.
struct Seen
{
    GfVec3f color[3];
    float z[3];
};

Seen look(Viewport* view)
{
    const auto images = view->at(0);
    Seen seen;
    for (int i = 0; i < 3; ++i)
    {
        // At 10 away, a wall is a tenth of the distance from the next.
        const int x = int(kSize * (0.5 + (i - 1) * 0.1 * 50.0 / 20.955)), y = kSize / 2;
        const float* c = &images.at("color")[size_t(y * kSize + x) * 4];
        seen.color[i] = GfVec3f(c[0], c[1], c[2]);
        seen.z[i] = images.at("Peye")[size_t(y * kSize + x) * 4 + 2];
    }
    return seen;
}

void checkColor(const GfVec3f& got, const GfVec3f& want, const std::string& what)
{
    char text[128];
    std::snprintf(text, sizeof(text), ": (%.3f %.3f %.3f), expected (%.3f %.3f %.3f)", got[0], got[1], got[2], want[0], want[1],
                  want[2]);
    check((got - want).GetLength() < 0.01f, what + text);
}

}  // namespace

int main()
{
    const GfVec3f red(0.8f, 0.1f, 0.05f), green(0.1f, 0.6f, 0.2f), blue(0.05f, 0.2f, 0.9f);
    const SdfAssetPath reds = picture("red", red), greens = picture("green", green), blues = picture("blue", blue);

    {
        std::printf("a file name of a primvar, for the colour and for a displacement\n");
        const SdfAssetPath high = picture("high", GfVec3f(1.0f)), low = picture("low", GfVec3f(0.25f));
        UsdStageRefPtr stage = walls();
        UsdShadeShader file = shader(stage, "/Mat/File", "ND_geompropvalueuniform_filename");
        file.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("map"));
        file.CreateInput(TfToken("default"), SdfValueTypeNames->Asset).Set(blues);
        UsdShadeShader image = shader(stage, "/Mat/Image", "ND_image_color3");
        image.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).ConnectToSource(file.ConnectableAPI(), TfToken("out"));
        UsdShadeShader surface = shader(stage, "/Mat/Surface", "ND_surface_unlit");
        surface.CreateInput(TfToken("emission_color"), SdfValueTypeNames->Color3f).ConnectToSource(image.ConnectableAPI(), TfToken("out"));
        UsdShadeShader bump = shader(stage, "/Mat/Bump", "ND_geompropvalueuniform_filename");
        bump.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("bump"));
        UsdShadeShader height = shader(stage, "/Mat/Height", "ND_image_float");
        height.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).ConnectToSource(bump.ConnectableAPI(), TfToken("out"));
        UsdShadeShader moved = shader(stage, "/Mat/Moved", "ND_displacement_float");
        moved.CreateInput(TfToken("displacement"), SdfValueTypeNames->Float).ConnectToSource(height.ConnectableAPI(), TfToken("out"));
        UsdShadeMaterial material(stage->GetPrimAtPath(SdfPath("/Mat")));
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), TfToken("out"));
        material.CreateDisplacementOutput().ConnectToSource(moved.ConnectableAPI(), TfToken("out"));
        name(stage, 0, "map", SdfValueTypeNames->Asset).Set(reds);
        name(stage, 1, "map", SdfValueTypeNames->Asset).Set(greens);
        name(stage, 0, "bump", SdfValueTypeNames->Asset).Set(high);
        name(stage, 1, "bump", SdfValueTypeNames->Asset).Set(low);

        Viewport view(stage, GfVec3d(0, 0, 10), 4, {});
        Seen seen = look(&view);
        checkColor(seen.color[0], red, "the first wall's picture");
        checkColor(seen.color[1], green, "the second wall's");
        checkColor(seen.color[2], blue, "the default for the one that names none");
        const auto at = [](float got, float want) { return std::fabs(got - want) < 0.01f; };
        check(at(seen.z[0], -9.0f) && at(seen.z[1], -9.75f) && at(seen.z[2], -10.0f),
              TfStringPrintf("displaced each by its own: %.3f %.3f %.3f", seen.z[0], seen.z[1], seen.z[2]));

        name(stage, 1, "map", SdfValueTypeNames->Asset).Set(reds);
        name(stage, 1, "bump", SdfValueTypeNames->Asset).Set(high);
        seen = look(&view);
        checkColor(seen.color[1], red, "another picture for the second wall");
        check(at(seen.z[1], -9.0f), TfStringPrintf("and another displacement: %.3f", seen.z[1]));
        checkColor(seen.color[2], blue, "and the third is as it was");

        file.GetInput(TfToken("default")).Set(greens);
        seen = look(&view);
        checkColor(seen.color[0], red, "another default leaves the first wall");
        checkColor(seen.color[2], green, "and changes the third");
    }
    {
        std::printf("a string of a primvar, by UsdPrimvarReader_string\n");
        UsdStageRefPtr stage = walls();
        UsdShadeShader file = shader(stage, "/Mat/File", "UsdPrimvarReader_string");
        file.CreateInput(TfToken("varname"), SdfValueTypeNames->String).Set(std::string("map"));
        file.CreateInput(TfToken("fallback"), SdfValueTypeNames->String).Set(blues.GetAssetPath());
        UsdShadeShader st = shader(stage, "/Mat/St", "UsdPrimvarReader_float2");
        st.CreateInput(TfToken("varname"), SdfValueTypeNames->String).Set(std::string("st"));
        UsdShadeShader image = shader(stage, "/Mat/Image", "UsdUVTexture");
        image.CreateInput(TfToken("file"), SdfValueTypeNames->Asset)
            .ConnectToSource(file.CreateOutput(TfToken("result"), SdfValueTypeNames->String));
        image.CreateInput(TfToken("sourceColorSpace"), SdfValueTypeNames->Token).Set(TfToken("raw"));
        image.CreateInput(TfToken("st"), SdfValueTypeNames->Float2)
            .ConnectToSource(st.CreateOutput(TfToken("result"), SdfValueTypeNames->Float2));
        UsdShadeShader surface = shader(stage, "/Mat/Surface", "UsdPreviewSurface");
        surface.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
        surface.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f)
            .ConnectToSource(image.CreateOutput(TfToken("rgb"), SdfValueTypeNames->Float3));
        UsdShadeMaterial(stage->GetPrimAtPath(SdfPath("/Mat")))
            .CreateSurfaceOutput()
            .ConnectToSource(surface.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
        name(stage, 0, "map", SdfValueTypeNames->String).Set(reds.GetAssetPath());
        name(stage, 1, "map", SdfValueTypeNames->Token).Set(TfToken(greens.GetAssetPath()));
        Viewport view(stage, GfVec3d(0, 0, 10), 4, {});
        const Seen seen = look(&view);
        checkColor(seen.color[0], red, "the first wall's picture");
        checkColor(seen.color[1], green, "the second wall's, of a token");
        checkColor(seen.color[2], blue, "the fallback for the one that names none");
    }

    for (const std::string& path : gPictures)
    {
        std::error_code open;  // Windows keeps a file that is open
        std::filesystem::remove(path, open);
    }
    std::printf("primvar_string_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
