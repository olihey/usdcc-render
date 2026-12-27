// Volumes (docs/ARCHITECTURE.md §4.7) against what can be worked out by hand, through UsdImagingGL:
//  - light through a medium falls off as exp(-extinction * length), for each colour by itself, past
//    gaps, through placed, scaled and overlapping volumes, and towards lights, surfaces and shadows;
//  - a medium that only scatters, in light of 1 from everywhere, is 1 everywhere;
//  - what is scattered once, and what glows, is the integral over the ray;
//  - edits of fields, files and materials give what a fresh scene does, without reading the rest of the
//    scene again, and a frame whose volumes are the same as before goes on with its image.
#include "viewport.h"

#include <openvdb/openvdb.h>

#include <pxr/base/tf/diagnosticMgr.h>
#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/xformCommonAPI.h>
#include <pxr/usd/usdRender/pass.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdVol/openVDBAsset.h>
#include <pxr/usd/usdVol/volume.h>

#include "platform.h"

namespace {

// Voxels of an eighth, full between first and last in x, y and z. Between voxels a field goes over
// into the next linearly, so that a ray through n of them meets n voxels' worth of it.
struct Box
{
    openvdb::Coord first, last;
    float density;
};

std::string field(const std::string& name, const std::vector<Box>& boxes, const char* glow = nullptr)
{
    const std::string path = name + "." + std::to_string(ucrProcessId()) + ".vdb";
    auto grid = openvdb::FloatGrid::create(0.0f);
    grid->setName("density");
    auto transform = openvdb::math::Transform::createLinearTransform(0.125);
    transform->postTranslate(openvdb::Vec3d(0.0625));
    grid->setTransform(transform);
    for (const Box& box : boxes)
        grid->fill(openvdb::CoordBBox(box.first, box.last), box.density);
    openvdb::GridPtrVec grids{grid};
    if (glow)
    {
        auto other = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
        other->setName(glow);
        other->setTransform(transform->copy());
        for (const Box& box : boxes)
            other->fill(openvdb::CoordBBox(box.first, box.last), openvdb::Vec3s(0.5f, 0.25f, 0.125f));
        grids.push_back(other);
    }
    openvdb::io::File file(path);
    file.write(grids);
    file.close();
    return path;
}

// The cube from -1 to 1.
std::string cube(const std::string& name, float density = 1.0f)
{
    return field(name, {{openvdb::Coord(-8), openvdb::Coord(7), density}}, "glow");
}

UsdVolVolume volume(const UsdStageRefPtr& stage, const std::string& path, const std::string& file)
{
    UsdVolVolume v = UsdVolVolume::Define(stage, SdfPath(path));
    for (const char* name : {"density", "glow"})
    {
        UsdVolOpenVDBAsset asset = UsdVolOpenVDBAsset::Define(stage, SdfPath(path + "/" + name));
        asset.CreateFilePathAttr().Set(SdfAssetPath(file));
        asset.CreateFieldNameAttr().Set(TfToken(name));
        v.CreateFieldRelationship(TfToken(name), asset.GetPath());
    }
    return v;
}

struct Medium
{
    GfVec3f absorption{0.0f}, scattering{0.0f};
    float anisotropy = 0.0f;
    float glow = 0.0f;       // times the field glow
    bool density = true;     // times the field density
};

// A MaterialX volume material, bound to the prim.
void fill(const UsdStageRefPtr& stage, const UsdVolVolume& to, const Medium& medium)
{
    const SdfPath path = to.GetPath().GetParentPath().AppendChild(TfToken(to.GetPath().GetName() + "Medium"));
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, path);
    const auto node = [&](const char* name, const char* id) {
        UsdShadeShader shader = UsdShadeShader::Define(stage, path.AppendChild(TfToken(name)));
        shader.CreateIdAttr().Set(TfToken(id));
        return shader;
    };
    const auto out = [](UsdShadeShader shader, SdfValueTypeName type = SdfValueTypeNames->Token) {
        return shader.CreateOutput(TfToken("out"), type);
    };
    UsdShadeShader shader = node("Volume", "ND_volume");
    UsdShadeShader vdf = node("Vdf", "ND_anisotropic_vdf");
    vdf.CreateInput(TfToken("absorption"), SdfValueTypeNames->Vector3f).Set(medium.absorption);
    vdf.CreateInput(TfToken("scattering"), SdfValueTypeNames->Vector3f).Set(medium.scattering);
    vdf.CreateInput(TfToken("anisotropy"), SdfValueTypeNames->Float).Set(medium.anisotropy);
    if (medium.density)
    {
        UsdShadeShader density = node("Density", "ND_geompropvalue_float");
        density.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("density"));
        UsdShadeShader times = node("Times", "ND_multiply_vdfF");
        times.CreateInput(TfToken("in1"), SdfValueTypeNames->Token).ConnectToSource(out(vdf));
        times.CreateInput(TfToken("in2"), SdfValueTypeNames->Float).ConnectToSource(out(density, SdfValueTypeNames->Float));
        vdf = times;
    }
    shader.CreateInput(TfToken("vdf"), SdfValueTypeNames->Token).ConnectToSource(out(vdf));
    if (medium.glow > 0.0f)
    {
        UsdShadeShader glow = node("Glow", "ND_geompropvalue_color3");
        glow.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("glow"));
        UsdShadeShader scaled = node("Scaled", "ND_multiply_color3FA");
        scaled.CreateInput(TfToken("in1"), SdfValueTypeNames->Color3f).ConnectToSource(out(glow, SdfValueTypeNames->Color3f));
        scaled.CreateInput(TfToken("in2"), SdfValueTypeNames->Float).Set(medium.glow);
        UsdShadeShader edf = node("Edf", "ND_uniform_edf");
        edf.CreateInput(TfToken("color"), SdfValueTypeNames->Color3f).ConnectToSource(out(scaled, SdfValueTypeNames->Color3f));
        shader.CreateInput(TfToken("edf"), SdfValueTypeNames->Token).ConnectToSource(out(edf));
    }
    material.CreateVolumeOutput(TfToken("mtlx")).ConnectToSource(out(shader));
    UsdShadeMaterialBindingAPI::Apply(to.GetPrim()).Bind(material);
}

UsdStageRefPtr lit(float dome = 1.0f)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    if (dome > 0.0f)
        UsdLuxDomeLight::Define(stage, SdfPath("/Dome")).CreateIntensityAttr().Set(dome);
    return stage;
}

UsdGeomMesh quad(const UsdStageRefPtr& stage, const char* path, const VtVec3fArray& points, float emission)
{
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath(path));
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray{4});
    mesh.CreateFaceVertexIndicesAttr().Set(VtIntArray{0, 1, 2, 3});
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    mesh.CreateDoubleSidedAttr().Set(true);
    const SdfPath to(std::string(path) + "Material");
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, to);
    UsdShadeShader surface = UsdShadeShader::Define(stage, to.AppendChild(TfToken("Surface")));
    surface.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
    surface.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(emission > 0.0f ? 0.0f : 0.5f));
    surface.CreateInput(TfToken("roughness"), SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(emission));
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(material);
    return mesh;
}

const GfVec3d kFront(0, 0, 12);

std::map<std::string, Image> render(const UsdStageRefPtr& stage, int samples = 256, int bounces = 8,
                                    const GfVec3d& eye = kFront)
{
    Viewport viewport(stage, eye, samples);
    viewport.set("ucr:maxBounces", VtValue(bounces));
    viewport.set("ucr:clampIndirect", VtValue(0.0f));
    return viewport.at(0);
}

// The mean over the pixels within half of the middle, where rays are along the view to a few parts
// in a thousand.
GfVec3f middle(const Image& image, int half = 8, int x0 = kSize / 2, int y0 = kSize / 2)
{
    GfVec3f sum(0.0f);
    for (int y = y0 - half; y < y0 + half; ++y)
        for (int x = x0 - half; x < x0 + half; ++x)
            for (int c = 0; c < 3; ++c)
                sum[c] += image[size_t(y * kSize + x) * 4 + c];
    return sum / float(4 * half * half);
}

void expect(const GfVec3f& found, const GfVec3f& wanted, float tolerance, const std::string& what)
{
    bool ok = true;
    for (int c = 0; c < 3; ++c)
        ok = ok && std::abs(found[c] - wanted[c]) <= tolerance;
    char text[200];
    std::snprintf(text, sizeof(text), ": %.4f %.4f %.4f, by hand %.4f %.4f %.4f", found[0], found[1], found[2], wanted[0],
                  wanted[1], wanted[2]);
    check(ok, what + text);
}

GfVec3f through(const GfVec3f& extinction, float length)
{
    return GfVec3f(std::exp(-extinction[0] * length), std::exp(-extinction[1] * length), std::exp(-extinction[2] * length));
}

// Two renders of one scene may differ by this much: a frame can start with the generic pipeline while
// the specialised one still compiles, and the two round differently. Real changes are above 0.02.
constexpr float kRounding = 1e-5f;

float distance(const Image& a, const Image& b)
{
    float most = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        most = std::max(most, std::abs(a[i] - b[i]));
    return most;
}

void absorption(const std::string& file)
{
    const GfVec3f coloured(0.25f, 0.5f, 1.0f);
    {
        UsdStageRefPtr stage = lit();
        fill(stage, volume(stage, "/Cloud", file), {coloured});
        const auto images = render(stage);
        expect(middle(images.at("color")), through(coloured, 2.0f), 0.012f, "a coloured absorber");
        expect(middle(images.at("color"), 4, 8, 8), GfVec3f(1.0f), 1e-4f, "nothing beside it");
    }
    {
        // Colours that differ from voxel to voxel: absorption by one field, and everywhere else by none.
        UsdStageRefPtr stage = lit();
        fill(stage, volume(stage, "/Cloud", field("gaps", {{openvdb::Coord(-8, -8, 60), openvdb::Coord(7, 7, 63), 1.0f},
                                                           {openvdb::Coord(-8, -8, -90), openvdb::Coord(7, 7, -87), 2.0f}})),
             {coloured});
        expect(middle(render(stage).at("color"), 4), through(coloured, 0.5f + 1.0f), 0.012f, "two slabs far apart");
    }
    {
        // Density is by the world's length: half the size is half of it.
        UsdStageRefPtr stage = lit();
        UsdVolVolume v = volume(stage, "/Cloud", file);
        fill(stage, v, {coloured});
        UsdGeomXformCommonAPI(v).SetScale(GfVec3f(0.5f));
        UsdGeomXformCommonAPI(v).SetRotate(GfVec3f(0.0f, 90.0f, 0.0f));
        UsdGeomXformCommonAPI(v).SetTranslate(GfVec3d(0.0, 0.0, 3.0));
        expect(middle(render(stage).at("color"), 6), through(coloured, 1.0f), 0.012f, "placed, turned and half the size");
        // And a second one over the first.
        UsdVolVolume other = volume(stage, "/Other", file);
        fill(stage, other, {GfVec3f(0.5f, 0.0f, 0.25f)});
        expect(middle(render(stage).at("color"), 6), GfCompMult(through(coloured, 1.0f), through(GfVec3f(0.5f, 0.0f, 0.25f), 2.0f)),
               0.012f, "with another behind it");
        UsdGeomXformCommonAPI(v).SetTranslate(GfVec3d(0.0));
        expect(middle(render(stage).at("color"), 6), GfCompMult(through(coloured, 1.0f), through(GfVec3f(0.5f, 0.0f, 0.25f), 2.0f)),
               0.012f, "with another round it");
    }
    {
        UsdStageRefPtr stage = lit();
        fill(stage, volume(stage, "/Cloud", file), {coloured});
        // Rays start at the near plane, 1 before the camera.
        expect(middle(render(stage, 256, 8, GfVec3d(0, 0, 1)).at("color"), 4), through(coloured, 1.0f), 0.015f,
               "seen from inside");
    }
    {
        // No material: the density, scattering.
        UsdStageRefPtr stage = lit();
        UsdVolVolume v = volume(stage, "/Cloud", file);
        UsdGeomPrimvarsAPI(v).CreatePrimvar(TfToken("displayColor"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->constant)
            .Set(VtVec3fArray{GfVec3f(0.0f)});
        expect(middle(render(stage).at("color")), through(GfVec3f(1.0f), 2.0f), 0.012f, "black without a material");
    }
}

void surfacesAndLights(const std::string& file)
{
    const GfVec3f coloured(0.25f, 0.5f, 1.0f);
    {
        UsdStageRefPtr stage = lit(0.0f);
        fill(stage, volume(stage, "/Cloud", file), {coloured});
        quad(stage, "/Wall", {GfVec3f(-4, -4, 0), GfVec3f(4, -4, 0), GfVec3f(4, 4, 0), GfVec3f(-4, 4, 0)}, 2.0f);
        expect(middle(render(stage).at("color")), through(coloured, 1.0f) * 2.0f, 0.02f, "a glowing wall within it");
    }
    {
        UsdStageRefPtr stage = lit(0.0f);
        UsdLuxRectLight light = UsdLuxRectLight::Define(stage, SdfPath("/Light"));
        light.CreateWidthAttr().Set(4.0f);
        light.CreateHeightAttr().Set(4.0f);
        light.CreateIntensityAttr().Set(2.0f);
        // Cameras do not see lights: a mirror behind the volume shows one that is behind the camera.
        light.GetWidthAttr().Set(8.0f);
        light.GetHeightAttr().Set(8.0f);
        UsdGeomXformCommonAPI(light).SetTranslate(GfVec3d(0, 0, 14));
        quad(stage, "/Mirror", {GfVec3f(-4, -4, -2), GfVec3f(4, -4, -2), GfVec3f(4, 4, -2), GfVec3f(-4, 4, -2)}, 0.0f);
        UsdShadeShader mirror = UsdShadeShader::Get(stage, SdfPath("/MirrorMaterial/Surface"));
        mirror.CreateInput(TfToken("metallic"), SdfValueTypeNames->Float).Set(1.0f);
        mirror.GetInput(TfToken("roughness")).Set(0.0f);
        const GfVec3f bare = middle(render(stage, 64).at("color"));
        check(bare[0] > 0.5f, "a light in a mirror");
        fill(stage, volume(stage, "/Cloud", file), {coloured});
        expect(middle(render(stage, 1024).at("color")), GfCompMult(bare, through(coloured, 4.0f)), 0.01f,
               "and there and back through a volume");
    }
    for (const bool dome : {false, true})
    {
        // A floor beneath it, seen from under the volume's lower side.
        UsdStageRefPtr stage = lit(0.0f);
        if (dome)
            UsdLuxDomeLight::Define(stage, SdfPath("/Dome")).CreateIntensityAttr().Set(1.0f);
        else
        {
            UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
            sun.CreateAngleAttr().Set(0.0f);
            sun.CreateIntensityAttr().Set(3.0f);
            UsdGeomXformCommonAPI(sun).SetRotate(GfVec3f(-90.0f, 0.0f, 0.0f));
        }
        quad(stage, "/Floor", {GfVec3f(-9, -1.2f, 9), GfVec3f(9, -1.2f, 9), GfVec3f(9, -1.2f, -9), GfVec3f(-9, -1.2f, -9)}, 0.0f);
        const GfVec3d eye(0, 14, 0.001);
        const GfVec3f bare = middle(render(stage, 64, 1, eye).at("color"), 6);
        UsdVolVolume v = volume(stage, "/Cloud", file);
        fill(stage, v, {coloured});
        const GfVec3f shaded = middle(render(stage, 1024, 1, eye).at("color"), 6);
        const GfVec3f once = GfCompMult(bare, through(coloured, 2.0f));
        if (!dome)
            expect(shaded, GfCompMult(once, through(coloured, 2.0f)), 0.012f, "a floor in its shadow, through it");
        else
            check(shaded[0] < once[0] && shaded[0] > GfCompMult(once, through(coloured, 2.0f))[0] && shaded[2] < once[2],
                  "a dome's light on the floor is dimmed");
    }
}

void scattering(const std::string& file)
{
    for (const float g : {0.0f, 0.7f, -0.5f})
    {
        UsdStageRefPtr stage = lit();
        fill(stage, volume(stage, "/Cloud", file), {GfVec3f(0.0f), GfVec3f(1.0f), g});
        const Image image = render(stage, 256, 100).at("color");
        expect(middle(image), GfVec3f(1.0f), 0.015f, "a white medium in white light, anisotropy " + std::to_string(g));
        expect(middle(image, 70), GfVec3f(1.0f), 0.005f, "and its edges");
    }
    {
        UsdStageRefPtr stage = lit();
        fill(stage, volume(stage, "/Cloud", file), {GfVec3f(0.0f), GfVec3f(0.3f, 1.0f, 2.0f), 0.3f});
        expect(middle(render(stage, 512, 100).at("color")), GfVec3f(1.0f), 0.02f, "colours scattered unalike");
    }
    for (const float g : {0.0f, 0.5f})
    {
        // The sun from behind the camera: what goes back after one scattering.
        UsdStageRefPtr stage = lit(0.0f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateAngleAttr().Set(0.0f);
        sun.CreateIntensityAttr().Set(10.0f);
        sun.CreateNormalizeAttr().Set(true);
        const GfVec3f s(0.4f, 0.8f, 0.2f), a(0.1f, 0.2f, 0.8f);
        fill(stage, volume(stage, "/Cloud", file), {a, s, g});
        const double phase = (1.0 - g) / (4.0 * M_PI * (1.0 + g) * (1.0 + g));
        GfVec3f wanted;
        for (int c = 0; c < 3; ++c)
            wanted[c] = float(10.0 * phase * s[c] * (1.0 - std::exp(-4.0 * (s[c] + a[c]))) / (2.0 * (s[c] + a[c])));
        expect(middle(render(stage, 1024, 1).at("color")), wanted, 0.004f, "sunlight back after one scattering");
    }
    {
        // A local light: the same through next event estimation and by chance as with many samples.
        UsdStageRefPtr stage = lit(0.0f);
        UsdLuxRectLight light = UsdLuxRectLight::Define(stage, SdfPath("/Light"));
        light.CreateIntensityAttr().Set(20.0f);
        UsdGeomXformCommonAPI(light).SetTranslate(GfVec3d(0, 3, 0));
        UsdGeomXformCommonAPI(light).SetRotate(GfVec3f(-90.0f, 0.0f, 0.0f));
        fill(stage, volume(stage, "/Cloud", file), {GfVec3f(0.0f), GfVec3f(1.0f), 0.0f});
        const Image image = render(stage, 256, 4).at("color");
        check(middle(image, 4, kSize / 2, kSize / 2 + 8)[0] > 1.2f * middle(image, 4, kSize / 2, kSize / 2 - 8)[0],
              "brighter towards a light above");
    }
}

void glow(const std::string& file)
{
    {
        UsdStageRefPtr stage = lit(0.0f);
        UsdLuxDistantLight::Define(stage, SdfPath("/Off")).CreateIntensityAttr().Set(0.0f);
        Medium medium;
        medium.glow = 2.0f;
        fill(stage, volume(stage, "/Cloud", file), medium);
        expect(middle(render(stage, 1024).at("color")), GfVec3f(2.0f, 1.0f, 0.5f), 0.03f, "a glow that takes nothing");
        medium.absorption = GfVec3f(1.0f);
        fill(stage, UsdVolVolume::Get(stage, SdfPath("/Cloud")), medium);
        expect(middle(render(stage, 1024).at("color")), GfVec3f(1.0f, 0.5f, 0.25f) * float(1.0 - std::exp(-2.0)), 0.015f,
               "a glow that is absorbed");
    }
}

// Counts the times the whole scene is read, which the renderer says with UCR_VERBOSE.
class Reads : public TfDiagnosticMgr::Delegate
{
public:
    Reads() { TfDiagnosticMgr::GetInstance().AddDelegate(this); }
    ~Reads() override { TfDiagnosticMgr::GetInstance().RemoveDelegate(this); }
    void IssueStatus(const TfStatus& status) override { count += status.GetCommentary().find("Render: scene ") != std::string::npos; }
    void IssueWarning(const TfWarning&) override {}
    void IssueError(const TfError&) override {}
    void IssueFatalError(const TfCallContext&, const std::string&) override {}
    int count = 0;
};

// A volume over time before a wall, a card that appears later, and one that an instancer places twice.
void partialEdits(const std::string& file)
{
    const std::string denser = cube("denser", 2.0f);
    UsdStageRefPtr stage = lit();
    UsdVolVolume v = volume(stage, "/Cloud", file);
    fill(stage, v, {GfVec3f(0.5f)});
    UsdGeomXformCommonAPI(v).SetTranslate(GfVec3d(-1.5, 0, 0));
    UsdGeomXformCommonAPI(v).SetScale(GfVec3f(0.5f));
    quad(stage, "/Wall", {GfVec3f(-4, -4, -3), GfVec3f(4, -4, -3), GfVec3f(4, 4, -3), GfVec3f(-4, 4, -3)}, 0.0f);
    quad(stage, "/Card", {GfVec3f(-1, -2, 1), GfVec3f(1, -2, 1), GfVec3f(1, -1, 1), GfVec3f(-1, -1, 1)}, 0.0f);
    UsdAttribute visibility = UsdGeomImageable(stage->GetPrimAtPath(SdfPath("/Card"))).CreateVisibilityAttr();
    visibility.Set(UsdGeomTokens->invisible, 1.0);
    visibility.Set(UsdGeomTokens->inherited, 5.0);
    UsdGeomPointInstancer instancer = UsdGeomPointInstancer::Define(stage, SdfPath("/Instancer"));
    UsdVolVolume proto = volume(stage, "/Instancer/Proto", file);
    UsdGeomXformCommonAPI(proto).SetScale(GfVec3f(0.4f));
    instancer.CreatePrototypesRel().AddTarget(proto.GetPath());
    instancer.CreateProtoIndicesAttr().Set(VtIntArray{0, 0});
    instancer.CreatePositionsAttr().Set(VtVec3fArray{GfVec3f(1.5f, 1.5f, 0), GfVec3f(1.5f, -1.5f, 0)});
    UsdAttribute path = UsdVolOpenVDBAsset::Get(stage, SdfPath("/Cloud/density")).GetFilePathAttr();
    path.Set(SdfAssetPath(file), 1.0);
    path.Set(SdfAssetPath(file), 2.0);
    path.Set(SdfAssetPath(denser), 3.0);

    Viewport viewport(stage, kFront, 32);
    Image before = viewport.at(0, 1.0).at("color");
    const auto same = [&](const std::string& what, double time, bool changes, int wanted = 0) {
        int reads;
        Image after;
        {
            Reads counter;
            after = viewport.at(0, time).at("color");
            reads = counter.count;
        }
        Viewport fresh(stage, kFront, 32);
        check((distance(after, before) > 0.02f) == changes, what + (changes ? " is seen" : " changes nothing"));
        const float apart = distance(after, fresh.at(0, time).at("color"));
        check(apart <= kRounding, what + " gives what a fresh scene does (" + std::to_string(apart) + " apart)");
        check(reads == wanted, what + (wanted ? " reads the scene once" : " reads only what changed"));
        before = std::move(after);
    };
    same("a frame with the same files", 2.0, false);
    same("a frame with another file", 3.0, true);
    same("a frame where a card appears", 5.0, true, 1);
    same("a later frame with the card", 6.0, false);
    same("a frame where it is gone", 3.0, true, 1);
    same("a frame back", 1.0, true);
    instancer.GetPositionsAttr().Set(VtVec3fArray{GfVec3f(1.5f, 0.5f, 0), GfVec3f(0.2f, -1.5f, 0)});
    same("a moved instancer of volumes", 1.0, true);
    UsdGeomXformCommonAPI(v).SetTranslate(GfVec3d(-1.0, 0.5, 0));
    same("a moved volume", 1.0, true);
    fill(stage, v, {GfVec3f(2.0f, 0.5f, 0.1f)});
    before = viewport.at(0, 1.0).at("color");
    fill(stage, v, {GfVec3f(0.1f, 0.5f, 2.0f)});
    UsdLuxDomeLight::Get(stage, SdfPath("/Dome")).GetIntensityAttr().Set(0.7f);
    same("a medium and a light together", 1.0, true);
}

void edits(const std::string& file)
{
    const std::string denser = cube("denser", 2.0f);
    UsdStageRefPtr stage = lit();
    UsdVolVolume v = volume(stage, "/Cloud", file);
    fill(stage, v, {GfVec3f(0.5f)});
    Viewport viewport(stage, kFront, 64);
    const Image before = viewport.at(0).at("color");
    const auto same = [&](const std::string& what, UsdTimeCode time = UsdTimeCode::Default()) {
        const Image after = viewport.at(0, time).at("color");
        Viewport fresh(stage, kFront, 64);
        check(distance(after, before) > 0.05f, what + " is seen");
        const float apart = distance(after, fresh.at(0, time).at("color"));
        check(apart <= kRounding, what + " gives what a fresh scene does (" + std::to_string(apart) + " apart)");
    };
    fill(stage, v, {GfVec3f(1.5f)});
    same("another absorption");
    fill(stage, v, {GfVec3f(0.5f)});
    check(distance(viewport.at(0).at("color"), before) == 0.0f, "and back, the first image");
    UsdGeomXformCommonAPI(v).SetTranslate(GfVec3d(0.7, 0, 0));
    same("another place");
    UsdGeomXformCommonAPI(v).SetTranslate(GfVec3d(0.0));
    UsdAttribute path = UsdVolOpenVDBAsset::Get(stage, SdfPath("/Cloud/density")).GetFilePathAttr();
    path.Set(SdfAssetPath(denser));
    same("another file");
    path.Set(SdfAssetPath(file), 1.0);
    path.Set(SdfAssetPath(denser), 2.0);
    viewport.at(0, 1.0);
    same("another frame's file", 2.0);
    UsdGeomImageable(v).MakeInvisible();
    expect(middle(viewport.at(0, 2.0).at("color")), GfVec3f(1.0f), 1e-4f, "hidden");
    UsdGeomImageable(v).MakeVisible();
    path.Clear();
    path.Set(SdfAssetPath("nowhere.vdb"));
    expect(middle(viewport.at(0).at("color")), GfVec3f(1.0f), 1e-4f, "a missing file is nothing");
}

// A volume a render pass hides, hides from the camera or holds out (matte), over a floor it shadows.
void renderPasses(const std::string& file)
{
    const SdfPath smoke("/Smoke"), path("/Pass");
    const auto image = [&](const char* rule) {
        UsdStageRefPtr stage = lit(0.0f);
        UsdLuxDistantLight sun = UsdLuxDistantLight::Define(stage, SdfPath("/Sun"));
        sun.CreateIntensityAttr().Set(3.0f);
        sun.CreateAngleAttr().Set(1.0f);
        sun.CreateNormalizeAttr().Set(true);
        UsdGeomXformCommonAPI(sun.GetPrim()).SetRotate(GfVec3f(-60, 20, 0));
        quad(stage, "/Floor", {{-4, -1.2f, 4}, {4, -1.2f, 4}, {4, -1.2f, -4}, {-4, -1.2f, -4}}, 0.0f);
        fill(stage, volume(stage, smoke.GetString(), file), {GfVec3f(0.3f), GfVec3f(0.5f), 0.0f, 0.5f});
        UsdRenderPass pass = UsdRenderPass::Define(stage, path);
        const std::string name = rule;
        if (name == "gone")
            stage->GetPrimAtPath(smoke).SetActive(false);
        else if (name == "matte")
            UsdCollectionAPI(pass.GetPrim(), TfToken(name)).CreateIncludesRel().SetTargets({smoke});
        else if (!name.empty())
            UsdCollectionAPI(pass.GetPrim(), TfToken(name)).CreateExcludesRel().SetTargets({smoke});
        Viewport view(stage, GfVec3d(0, 3, 6), 64, {HdAovTokens->depth});
        view.pass(path);
        return view.at(0).at("color");
    };
    const Image whole = image(""), gone = image("gone"), hidden = image("renderVisibility"),
                unseen = image("cameraVisibility"), matte = image("matte");
    checkSame(hidden, gone, "a volume outside renderVisibility is not there");
    const GfVec3f in = middle(whole), without = middle(gone), behind = middle(unseen), hole = middle(matte);
    check((in - without).GetLength() > 0.02f, "the volume is in the image");
    size_t shadowed = 0, lighter = 0;
    for (size_t i = 0; i < unseen.size(); i += 4)
    {
        shadowed += unseen[i] < gone[i] - 0.1f;
        lighter += unseen[i + 3] != gone[i + 3];
    }
    check(shadowed > 200 && lighter == 0, "one outside cameraVisibility still shadows the floor, and covers nothing");
    const size_t centre = (kSize / 2 * kSize + kSize / 2) * 4;
    // exp(-0.8 * the way through it) of the paths get through; what the volume scatters and glows is out.
    check(matte[centre + 3] > 0.02f && matte[centre + 3] < 0.6f && hole[0] < behind[0] * matte[centre + 3] * 1.5f,
          "a matte volume holds out what it covers");
    double beside = 0.0;
    for (size_t i = 0; i < whole.size(); i += 4 * kSize)  // the image's left edge
        for (size_t c = 0; c < 4; ++c)
            beside = std::max(beside, std::abs(double(matte[i + c]) - whole[i + c]));
    check(beside < kRounding, "and nothing changes beside it");
}

}  // namespace

int main()
{
    openvdb::initialize();
    ucrSetEnv("UCR_VERBOSE", "1");  // before the renderer first asks
    const std::string file = cube("cube");
    absorption(file);
    surfacesAndLights(file);
    scattering(file);
    glow(file);
    edits(file);
    partialEdits(file);
    renderPasses(file);
    for (const char* name : {"cube", "denser", "gaps"})
        std::remove((std::string(name) + "." + std::to_string(ucrProcessId()) + ".vdb").c_str());
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
