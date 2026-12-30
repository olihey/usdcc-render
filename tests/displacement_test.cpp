// Displacement and refinement by size on screen (docs/ARCHITECTURE.md §4.4), through UsdImagingGL:
//  - surfaces cut by ucr:edgePixels are the ones the levels of subdivision lead to, with their hard
//    edges, seams and fronts, and follow the camera once it rests;
//  - displaced meshes are the shapes the displacement says, from values, primvars and textures, with
//    those shapes' normals, closed where texture coordinates or normals have seams;
//  - an edited displacement gives what a fresh scene does, and other edits leave the shape;
//  - a displaced mesh that deforms while the timeline plays, whose cut and displacement a viewport
//    keeps, is in every frame the one a fresh viewport shows, and a final frame's knows nothing of it;
//  - primvars of colours are in the rendering colour space, also where a mesh is displaced by one and
//    while it deforms.
#include "surfaces.h"

#include <pxr/base/tf/fileUtils.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/usd/sdf/copyUtils.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/meshLightAPI.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

#include "platform.h"

namespace {

// Binds a material whose displacement is the value given, or what connect leads into it.
UsdShadeShader displace(const UsdStageRefPtr& stage, const char* prim, float value,
                        const std::function<void(UsdShadeInput)>& connect = {})
{
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Material"));
    UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath("/Material/Surface"));
    surface.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
    UsdShadeInput amount = surface.CreateInput(TfToken("displacement"), SdfValueTypeNames->Float);
    amount.Set(value);
    if (connect)
        connect(amount);
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
    material.CreateDisplacementOutput().ConnectToSource(
        surface.CreateOutput(TfToken("displacement"), SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath(prim))).Bind(material);
    return surface;
}

// A grid of n x n quads over [-side, side] in x and z, seen from above, its points raised by height.
UsdStageRefPtr grid(int n, float side, const std::function<float(float, float)>& height = {}, bool raise = true)
{
    UsdStageRefPtr stage = UsdStage::CreateInMemory();
    UsdGeomMesh mesh = UsdGeomMesh::Define(stage, SdfPath("/Grid"));
    VtVec3fArray points;
    VtVec2fArray st;
    VtFloatArray heights;
    VtIntArray indices;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i)
        {
            const float u = float(i) / float(n), v = float(j) / float(n);
            heights.push_back(height ? height(u, v) : 0.0f);
            st.push_back(GfVec2f(u, v));
            points.push_back(GfVec3f((2 * u - 1) * side, raise ? heights.back() : 0.0f, (1 - 2 * v) * side));
            if (i < n && j < n)
                for (const int k : {0, 1, n + 2, n + 1})
                    indices.push_back(j * (n + 1) + i + k);
        }
    mesh.CreatePointsAttr().Set(points);
    mesh.CreateFaceVertexCountsAttr().Set(VtIntArray(size_t(n * n), 4));
    mesh.CreateFaceVertexIndicesAttr().Set(indices);
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
    mesh.CreateDoubleSidedAttr().Set(true);
    UsdGeomPrimvarsAPI primvars(mesh);
    primvars.CreatePrimvar(TfToken("st"), SdfValueTypeNames->TexCoord2fArray, UsdGeomTokens->vertex).Set(st);
    primvars.CreatePrimvar(TfToken("height"), SdfValueTypeNames->FloatArray, UsdGeomTokens->vertex).Set(heights);
    return stage;
}

// The displacement read from a primvar, or from a picture at st.
std::function<void(UsdShadeInput)> fromPrimvar(const UsdStageRefPtr& stage)
{
    return [stage](UsdShadeInput to) {
        UsdShadeShader reader = UsdShadeShader::Define(stage, SdfPath("/Material/Height"));
        reader.CreateIdAttr().Set(TfToken("UsdPrimvarReader_float"));
        reader.CreateInput(TfToken("varname"), SdfValueTypeNames->String).Set(std::string("height"));
        to.ConnectToSource(reader.CreateOutput(TfToken("result"), SdfValueTypeNames->Float));
    };
}

std::function<void(UsdShadeInput)> fromTexture(const UsdStageRefPtr& stage, const std::string& file, float scale)
{
    return [=](UsdShadeInput to) {
        UsdShadeShader st = UsdShadeShader::Define(stage, SdfPath("/Material/St"));
        st.CreateIdAttr().Set(TfToken("UsdPrimvarReader_float2"));
        st.CreateInput(TfToken("varname"), SdfValueTypeNames->String).Set(std::string("st"));
        UsdShadeShader image = UsdShadeShader::Define(stage, SdfPath("/Material/Image"));
        image.CreateIdAttr().Set(TfToken("UsdUVTexture"));
        image.CreateInput(TfToken("file"), SdfValueTypeNames->Asset).Set(SdfAssetPath(file));
        image.CreateInput(TfToken("sourceColorSpace"), SdfValueTypeNames->Token).Set(TfToken("raw"));
        for (const char* wrap : {"wrapS", "wrapT"})
            image.CreateInput(TfToken(wrap), SdfValueTypeNames->Token).Set(TfToken("clamp"));
        image.CreateInput(TfToken("scale"), SdfValueTypeNames->Float4).Set(GfVec4f(scale));
        image.CreateInput(TfToken("st"), SdfValueTypeNames->Float2)
            .ConnectToSource(st.CreateOutput(TfToken("result"), SdfValueTypeNames->Float2));
        to.ConnectToSource(image.CreateOutput(TfToken("r"), SdfValueTypeNames->Float));
    };
}

// A picture whose texels are value(u, v) at their centres, v up.
std::string picture(const std::string& name, int size, const std::function<float(float, float)>& value)
{
    const std::string path = name + "." + std::to_string(ucrProcessId()) + ".exr";
    std::vector<float> texels;
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
        {
            const float v = value((float(x) + 0.5f) / float(size), 1.0f - (float(y) + 0.5f) / float(size));
            texels.insert(texels.end(), {v, v, v, 1.0f});
        }
    HioImage::StorageSpec spec;
    spec.width = spec.height = size;
    spec.format = HioFormatFloat32Vec4;
    spec.data = texels.data();
    HioImageSharedPtr image = HioImage::OpenForWriting(path);
    check(image && image->Write(spec), "wrote " + path);
    return path;
}

// Pixels that show some background though the surface is whole on all sides of them.
int holes(const Frame& frame)
{
    constexpr int kApart = 3;
    int count = 0;
    const auto whole = [&](int x, int y) { return frame.at("color")[size_t(y * kSize + x) * 4 + 3] > 0.99f; };
    for (int y = kApart; y < kSize - kApart; ++y)
        for (int x = kApart; x < kSize - kApart; ++x)
        {
            bool around = !whole(x, y);
            for (const int dy : {-kApart, 0, kApart})
                for (const int dx : {-kApart, 0, kApart})
                    around = around && ((dx == 0 && dy == 0) || whole(x + dx, y + dy));
            count += around;
        }
    return count;
}

// The mean difference over the pixels whole in both, whatever face they show.
double apart(const Frame& a, const Frame& b, const std::string& aov)
{
    double sum = 0.0;
    size_t count = 0;
    for (size_t p = 0; p < kSize * kSize; ++p)
        if (a.at("color")[p * 4 + 3] > 0.99f && b.at("color")[p * 4 + 3] > 0.99f)
            for (size_t c = 0; c < 3; ++c, ++count)
                sum += std::abs(a.at(aov)[p * 4 + c] - b.at(aov)[p * 4 + c]);
    return count ? sum / double(count) : 1e9;
}

// The mean distance from the origin, the camera being where Viewport puts it.
double radius(const Frame& frame)
{
    double sum = 0.0;
    const double distance = std::sqrt(3.0 * 3.0 + 2.5 * 2.5 + 5.0 * 5.0);
    const std::vector<size_t> pixels = inside(frame);
    for (const size_t p : pixels)
    {
        const float* e = &frame.at("Peye")[p * 4];
        sum += std::sqrt(double(e[0]) * e[0] + double(e[1]) * e[1] + (e[2] + distance) * (e[2] + distance));
    }
    return sum / double(std::max<size_t>(pixels.size(), 1));
}

void same(const Frame& a, const Frame& b, double position, double normal, const std::string& what)
{
    const double p = apart(a, b, "Peye"), n = apart(a, b, "normal");
    const long pixels = std::labs(long(covered(a)) - long(covered(b)));
    check(p < position && n < normal && pixels < 40,
          what + ": " + std::to_string(p) + " away, normals " + std::to_string(n) + ", " + std::to_string(pixels) + " pixels");
}

// Gives a mesh's points other places at times 0 to last.
UsdStageRefPtr animate(const UsdStageRefPtr& stage, const char* prim, int last,
                       const std::function<GfVec3f(GfVec3f, float)>& move)
{
    const UsdAttribute points = UsdGeomMesh(stage->GetPrimAtPath(SdfPath(prim))).GetPointsAttr();
    VtVec3fArray at;
    points.Get(&at);
    for (int t = 0; t <= last; ++t)
    {
        VtVec3fArray moved(at.size());
        for (size_t i = 0; i < at.size(); ++i)
            moved[i] = move(at[i], float(t));
        points.Set(moved, UsdTimeCode(t));
    }
    return stage;
}

int reshaped(const Viewport& view)
{
    return VtDictionaryGet<int>(view.stats(), "reshapedMeshes", VtDefault = -1);
}

// Binds a MaterialX material that raises points by a part of their own x: of the shape, unlike a texture.
void raiseByPosition(const UsdStageRefPtr& stage, const char* prim)
{
    const TfToken mtlx("mtlx"), out("out");
    const auto node = [&](const char* name, const char* id) {
        UsdShadeShader shader = UsdShadeShader::Define(stage, SdfPath(std::string("/Raise/") + name));
        shader.CreateIdAttr().Set(TfToken(id));
        return shader;
    };
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Raise"));
    UsdShadeShader position = node("Position", "ND_position_vector3"), x = node("X", "ND_dotproduct_vector3"),
                   raise = node("Displacement", "ND_displacement_float"),
                   surface = node("Surface", "ND_standard_surface_surfaceshader");
    x.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f)
        .ConnectToSource(position.CreateOutput(out, SdfValueTypeNames->Vector3f));
    x.CreateInput(TfToken("in2"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.3f, 0.0f, 0.0f));
    raise.CreateInput(TfToken("displacement"), SdfValueTypeNames->Float)
        .ConnectToSource(x.CreateOutput(out, SdfValueTypeNames->Float));
    material.CreateDisplacementOutput(mtlx).ConnectToSource(raise.CreateOutput(out, SdfValueTypeNames->Token));
    material.CreateSurfaceOutput(mtlx).ConnectToSource(surface.CreateOutput(out, SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath(prim))).Bind(material);
}

// A plane with a colour of ACEScg for each point, its red rising with x. Binds a MaterialX material that
// raises points by the red and has the colour as the surface's.
UsdStageRefPtr raisedByColor()
{
    UsdStageRefPtr stage = grid(8, 1.5f);
    const UsdGeomMesh mesh(stage->GetPrimAtPath(SdfPath("/Grid")));
    VtVec3fArray points, colors;
    mesh.GetPointsAttr().Get(&points);
    for (const GfVec3f& p : points)
        colors.push_back(GfVec3f(0.5f + 0.25f * p[0], 0.1f, 0.3f));
    const UsdGeomPrimvar tint = UsdGeomPrimvarsAPI(mesh.GetPrim())
                                    .CreatePrimvar(TfToken("tint"), SdfValueTypeNames->Color3fArray, UsdGeomTokens->vertex);
    tint.Set(colors);
    tint.GetAttr().SetColorSpace(TfToken("lin_ap1_scene"));

    const TfToken mtlx("mtlx"), out("out");
    const auto node = [&](const char* name, const char* id) {
        UsdShadeShader shader = UsdShadeShader::Define(stage, SdfPath(std::string("/Tint/") + name));
        shader.CreateIdAttr().Set(TfToken(id));
        return shader;
    };
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Tint"));
    UsdShadeShader color = node("Color", "ND_geompropvalue_color3"), vector = node("Vector", "ND_convert_color3_vector3"),
                   red = node("Red", "ND_dotproduct_vector3"), raise = node("Displacement", "ND_displacement_float"),
                   surface = node("Surface", "ND_standard_surface_surfaceshader");
    color.CreateInput(TfToken("geomprop"), SdfValueTypeNames->String).Set(std::string("tint"));
    const UsdShadeOutput value = color.CreateOutput(out, SdfValueTypeNames->Color3f);
    vector.CreateInput(TfToken("in"), SdfValueTypeNames->Color3f).ConnectToSource(value);
    red.CreateInput(TfToken("in1"), SdfValueTypeNames->Vector3f)
        .ConnectToSource(vector.CreateOutput(out, SdfValueTypeNames->Vector3f));
    red.CreateInput(TfToken("in2"), SdfValueTypeNames->Vector3f).Set(GfVec3f(0.5f, 0.0f, 0.0f));
    raise.CreateInput(TfToken("displacement"), SdfValueTypeNames->Float)
        .ConnectToSource(red.CreateOutput(out, SdfValueTypeNames->Float));
    surface.CreateInput(TfToken("base_color"), SdfValueTypeNames->Color3f).ConnectToSource(value);
    material.CreateDisplacementOutput(mtlx).ConnectToSource(raise.CreateOutput(out, SdfValueTypeNames->Token));
    material.CreateSurfaceOutput(mtlx).ConnectToSource(surface.CreateOutput(out, SdfValueTypeNames->Token));
    UsdShadeMaterialBindingAPI::Apply(mesh.GetPrim()).Bind(material);
    return stage;
}

// The mean colour of the pixels a frame covers.
GfVec3d meanColor(const Frame& frame)
{
    GfVec3d sum(0.0);
    const std::vector<size_t> pixels = inside(frame);
    for (const size_t p : pixels)
        for (size_t c = 0; c < 3; ++c)
            sum[c] += frame.at("color")[p * 4 + c];
    return sum / double(std::max<size_t>(pixels.size(), 1));
}

// Plays a stage to a frame and compares it with a viewport that shows this frame first.
void played(const std::function<UsdStageRefPtr()>& stage, int last, double position, double normal, const std::string& what,
            const std::function<void(Viewport&)>& change = {})
{
    Viewport playing(stage()), fresh(stage());
    if (change)
    {
        change(playing);
        change(fresh);
    }
    for (int t = 0; t < last; ++t)
        playing.at(0, UsdTimeCode(t));
    const Frame a = playing.at(0, UsdTimeCode(last)), b = fresh.at(0, UsdTimeCode(last));
    check(reshaped(playing) == 1 && reshaped(fresh) == 0, what + ": what was known of the mesh was used (" +
          std::to_string(reshaped(playing)) + ", " + std::to_string(reshaped(fresh)) + ")");
    check(covered(a) > 1000 && holes(a) == 0, what + ": it is there, and closed");
    same(a, b, position, normal, what + ": it is the fresh one");
}

}  // namespace

int main()
{
    const TfToken smooth = UsdGeomTokens->catmullClark;
    // Refinement by size.
    {
        Viewport levels(cube(smooth)), pixels(cube(smooth));
        const Frame six = levels.at(6), cage = levels.at(0);
        pixels.set("ucr:edgePixels", VtValue(2.0f));
        const Frame fine = pixels.at(0);
        same(fine, six, 2e-3, 2e-3, "cut by pixels it is the surface of level 6");
        check(meanDifference(fine, six, "primvars:st") < 2e-3, "with its texture coordinates: " +
              std::to_string(meanDifference(fine, six, "primvars:st")));
        bool faces = true;
        for (const size_t p : inside(fine))
            faces = faces && std::abs(fine.at("elementId")[p * 4] - fine.at("primvars:face")[p * 4]) < 1e-4f;
        check(faces && holes(fine) == 0, "its faces keep their values, and it is closed: " + std::to_string(holes(fine)));
        pixels.set("ucr:edgePixels", VtValue(40.0f));
        const double coarse = meanDifference(pixels.at(0), six, "Peye");
        check(coarse > 4.0 * meanDifference(fine, six, "Peye"), "larger edges are coarser: " + std::to_string(coarse));
        pixels.set("ucr:edgePixels", VtValue(0.0f));
        checkSame(pixels.at(0), cage, "and without it is the cage again");
    }
    {
        const auto turn = [](UsdGeomMesh mesh) {
            VtIntArray indices, reversed;
            mesh.GetFaceVertexIndicesAttr().Get(&indices);
            for (size_t f = 0; f < 6; ++f)
                for (const size_t k : {0, 3, 2, 1})
                    reversed.push_back(indices[f * 4 + k]);
            mesh.GetFaceVertexIndicesAttr().Set(reversed);
            mesh.CreateOrientationAttr().Set(UsdGeomTokens->leftHanded);
        };
        Viewport left(cube(smooth, turn)), right(cube(smooth));
        left.set("ucr:edgePixels", VtValue(4.0f));
        right.set("ucr:edgePixels", VtValue(4.0f));
        same(left.at(0), right.at(0), 2e-3, 2e-3, "a left-handed cube cut by pixels is the right-handed one");
    }
    {
        // The camera goes away and comes back: the same image as before, and as a new viewport's.
        UsdStageRefPtr stage = cube(smooth);
        Viewport view(stage);
        view.set("ucr:edgePixels", VtValue(8.0f));
        const Frame before = view.at(0);
        UsdGeomXformable camera(stage->GetPrimAtPath(SdfPath("/Camera")));
        GfMatrix4d close;
        bool resets = false;
        camera.GetLocalTransformation(&close, &resets);
        camera.MakeMatrixXform().Set(GfMatrix4d(1.0).SetLookAt(GfVec3d(30, 25, 50), GfVec3d(0), GfVec3d(0, 1, 0)).GetInverse());
        view.at(0);
        camera.MakeMatrixXform().Set(close);
        checkSame(view.at(0), before, "back from far away it is as fine as before");
    }
    // Displacement.
    {
        const auto sphere = [] {
            UsdStageRefPtr s = UsdStage::CreateInMemory();
            UsdGeomSphere::Define(s, SdfPath("/Sphere")).CreateRadiusAttr().Set(1.0);
            return s;
        };
        UsdStageRefPtr stage = sphere();
        UsdShadeShader surface = displace(stage, "/Sphere", 0.3f);
        Viewport displaced(stage), original(sphere());
        const Frame first = displaced.at(0);
        const double before = radius(original.at(5)), after = radius(first);
        check(std::abs(after - before - 0.3) < 2e-3, "a sphere moved out by 0.3 is as much larger: " +
              std::to_string(before) + ", " + std::to_string(after));
        surface.GetInput(TfToken("displacement")).Set(0.0f);
        checkSame(displaced.at(2), original.at(2), "edited to nothing it is the sphere again");
        surface.GetInput(TfToken("displacement")).Set(0.3f);
        const Frame again = displaced.at(0);
        checkSame(again, first, "and edited back the larger one");
        surface.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.9f, 0.1f, 0.1f));
        const Frame red = displaced.at(0);
        checkSame(red.at("Peye"), again.at("Peye"), "a new colour leaves the shape");
        check(most(red.at("color"), again.at("color")) > 0.1, "and is seen");
    }
    const auto ramp = [](float u, float) { return u * 0.8f; };
    const auto waves = [](float u, float v) { return 0.15f * std::sin(u * 12.0f) * std::cos(v * 9.0f); };
    {
        UsdStageRefPtr stage = grid(1, 1.5f, ramp, false);
        displace(stage, "/Grid", 0.0f, fromPrimvar(stage));
        Viewport displaced(stage), raised(grid(1, 1.5f, ramp));
        same(displaced.at(0), raised.at(0), 1e-3, 1e-3, "a primvar raises a plane to a slope");
    }
    {
        const std::string file = picture("displacement_test", 256, [&](float u, float v) { return waves(u, v) + 0.5f; });
        UsdStageRefPtr stage = grid(1, 1.5f);
        displace(stage, "/Grid", 0.0f, fromTexture(stage, file, 1.0f));
        Viewport displaced(stage), raised(grid(300, 1.5f, [&](float u, float v) { return waves(u, v) + 0.5f; }));
        const Frame expected = raised.at(0);
        same(displaced.at(0), expected, 4e-3, 0.03, "a texture raises it to waves");
        displaced.set("ucr:edgePixels", VtValue(1.0f));
        same(displaced.at(0), expected, 4e-3, 0.03, "and cut by pixels too");
        TfDeleteFile(file);
    }
    {
        // Other heights on the two sides of every edge, and hard edges: no gaps.
        const std::string file = picture("displacement_seams", 64, [](float u, float v) { return u * 0.5f + v * 0.2f; });
        for (const TfToken& scheme : {UsdGeomTokens->none, smooth})
        {
            UsdStageRefPtr stage = cube(scheme);
            displace(stage, "/Cube", 0.0f, fromTexture(stage, file, 1.0f));
            Viewport view(stage);
            const Frame frame = view.at(0);
            check(holes(frame) == 0 && covered(frame) > 1000, "a cube with seams stays closed (" + scheme.GetString() + "): " +
                  std::to_string(holes(frame)) + " holes");
        }
        TfDeleteFile(file);
    }
    {
        // A cube of polygons moved out keeps flat sides and hard edges.
        UsdStageRefPtr stage = cube(UsdGeomTokens->none);
        displace(stage, "/Cube", 0.2f);
        Viewport view(stage), plain(cube(UsdGeomTokens->none));
        const Frame a = view.at(0), b = plain.at(0);
        check(covered(a) > covered(b) * 21 / 20 && holes(a) == 0, "a polygonal cube grows: " + std::to_string(covered(a)) +
              " of " + std::to_string(covered(b)) + " pixels, " + std::to_string(holes(a)) + " holes");
    }
    // Meshes that deform.
    {
        const std::string file = picture("displacement_playing", 256, [&](float u, float v) { return waves(u, v); });
        const auto bend = [](GfVec3f p, float t) {
            return GfVec3f(p[0], p[1] + 0.3f * std::sin(p[0] + 0.2f * t), p[2] + 0.02f * t);
        };
        const auto bent = [&](const TfToken& scheme, int last) {
            return [=] {
                UsdStageRefPtr stage = grid(8, 1.5f);
                UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Grid"))).GetSubdivisionSchemeAttr().Set(scheme);
                displace(stage, "/Grid", 0.0f, fromTexture(stage, file, 1.0f));
                return animate(stage, "/Grid", last, bend);
            };
        };
        played(bent(smooth, 3), 3, 1e-3, 5e-3, "a bending surface");
        played(bent(UsdGeomTokens->none, 3), 3, 1e-3, 5e-3, "one of polygons");
        // Long enough for its acceleration structure to be built again on the way.
        played(bent(smooth, 40), 40, 1e-3, 5e-3, "one that bends for long");
        played(bent(smooth, 3), 3, 1e-3, 5e-3, "one cut by pixels",
               [](Viewport& view) { view.set("ucr:edgePixels", VtValue(2.0f)); });
        const auto turned = [&] {
            UsdStageRefPtr stage = cube(UsdGeomTokens->none);
            displace(stage, "/Cube", 0.0f, fromTexture(stage, file, 1.0f));
            return animate(stage, "/Cube", 4, [](GfVec3f p, float t) {
                const float c = std::cos(0.1f * t), s = std::sin(0.1f * t);
                return GfVec3f(c * p[0] + s * p[2], p[1], c * p[2] - s * p[0]);
            });
        };
        played(turned, 4, 1e-3, 5e-3, "a turning cube with hard edges and seams");
        const auto positioned = [&] {
            UsdStageRefPtr stage = grid(4, 1.0f);
            raiseByPosition(stage, "/Grid");
            return animate(stage, "/Grid", 3, [](GfVec3f p, float t) { return p + GfVec3f(0.15f * t, 0.0f, 0.0f); });
        };
        played(positioned, 3, 1e-3, 1e-3, "one displaced by where its points are");
        {
            // One displaced by a primvar of colours, which are converted before that, and shaded with it.
            const auto tinted = [] {
                return animate(raisedByColor(), "/Grid", 3, [](GfVec3f p, float t) { return p + GfVec3f(0.05f * t, 0.0f, 0.0f); });
            };
            played(tinted, 3, 1e-3, 1e-3, "one displaced by colours of ACEScg");
            Viewport playing(tinted()), fresh(tinted());
            for (int t = 0; t < 3; ++t)
                playing.at(0, UsdTimeCode(t));
            const GfVec3d a = meanColor(playing.at(0, UsdTimeCode(3))), b = meanColor(fresh.at(0, UsdTimeCode(3)));
            check((a - b).GetLength() < 2e-3, "and it keeps its colour: " + std::to_string((a - b).GetLength()) + " off");
            // Rendered in ACEScg the red is what the primvar has, in linear Rec.709 it is larger: a plane that
            // is raised further, by what the published matrix makes of it.
            Viewport asAuthored(raisedByColor()), converted(raisedByColor());
            asAuthored.set("ucr:renderingColorSpace", VtValue(std::string("lin_ap1_scene")));
            const auto height = [](const Frame& frame) {
                const size_t p = (kSize / 2) * kSize + kSize / 2;
                const float* e = &frame.at("Peye")[p * 4];
                return std::sqrt(double(e[0]) * e[0] + double(e[1]) * e[1] + double(e[2]) * e[2]);
            };
            const double raised = height(converted.at(0)), less = height(asAuthored.at(0));
            check(less - raised > 0.02, "in linear Rec.709 the red raises it further: " + std::to_string(less - raised));
        }
        {
            // One half gets four times as long: with the cut of the first frame its waves would be too
            // coarse there, so it is cut anew.
            const auto stretched = [&] {
                UsdStageRefPtr stage = grid(2, 0.5f);
                displace(stage, "/Grid", 0.0f, fromTexture(stage, file, 1.0f));
                return animate(stage, "/Grid", 6, [](GfVec3f p, float t) {
                    return GfVec3f(p[0] > 0.0f ? p[0] * (1.0f + 0.5f * t) : p[0], p[1], p[2]);
                });
            };
            played(stretched, 6, 1e-3, 5e-3, "one that is stretched");
        }
        {
            // With the shutter open, a mesh of several shapes.
            const auto open = [&] {
                UsdStageRefPtr stage = grid(8, 1.5f);
                displace(stage, "/Grid", 0.0f, fromTexture(stage, file, 1.0f));
                UsdGeomCamera camera = UsdGeomCamera::Define(stage, SdfPath("/Camera"));
                camera.CreateShutterOpenAttr(VtValue(0.0));
                camera.CreateShutterCloseAttr(VtValue(0.5));
                return animate(stage, "/Grid", 5, [&](GfVec3f p, float t) { return bend(p, 3.0f * t); });
            };
            Viewport view(open()), fresh(open());
            for (int t = 0; t < 4; ++t)
                view.at(0, UsdTimeCode(t));
            const Frame a = view.at(0, UsdTimeCode(4)), b = fresh.at(0, UsdTimeCode(4));
            check(reshaped(view) == 1 && reshaped(fresh) == 0, "with the shutter open what was known was used");
            // Not the largest difference of a pixel: other triangles send the odd path another way.
            const auto mean = [](const Frame& x, const Frame& y) {
                double sum = 0.0;
                for (size_t i = 0; i < x.at("color").size(); ++i)
                    sum += std::abs(x.at("color")[i] - y.at("color")[i]);
                return sum / double(x.at("color").size());
            };
            fresh.set("ucr:motionBlur", VtValue(false));
            const double color = mean(a, b), still = mean(fresh.at(0, UsdTimeCode(4)), b);
            check(covered(a) > 1000 && color < 3e-4 && color < 0.1 * still && most(a.at("Peye"), b.at("Peye")) < 2e-3,
                  "and it is blurred as the fresh one: " + std::to_string(color) + ", without blur " + std::to_string(still));
        }
        {
            // Faces with other materials: made from the start in every frame, and no different.
            const auto parted = [&] {
                UsdStageRefPtr stage = bent(smooth, 3)();
                UsdGeomMesh mesh(stage->GetPrimAtPath(SdfPath("/Grid")));
                UsdGeomSubset half = UsdGeomSubset::CreateGeomSubset(mesh, TfToken("half"), UsdGeomTokens->face,
                                                                     {0, 1, 2, 3, 4, 5, 6, 7}, UsdShadeTokens->materialBind);
                UsdShadeMaterialBindingAPI::Apply(half.GetPrim())
                    .Bind(UsdShadeMaterial::Define(stage, SdfPath("/Plain")));
                return stage;
            };
            Viewport view(parted()), fresh(parted());
            for (int t = 0; t < 3; ++t)
                view.at(0, UsdTimeCode(t));
            const Frame a = view.at(0, UsdTimeCode(3));
            same(a, fresh.at(0, UsdTimeCode(3)), 1e-3, 5e-3, "a mesh with parts");
            check(reshaped(view) == 0, "which are not kept");
        }
        // Corners where three edges meet, creases of all kinds, and faces OpenSubdiv has several patches for:
        // the frames after the first evaluate them with weights that are kept.
        for (const float sharpness : {0.0f, 1.5f, 3.0f, 10.0f})
        {
            const auto creased = [&] {
                UsdStageRefPtr stage = cube(smooth, [&](UsdGeomMesh mesh) {
                    if (sharpness == 0.0f)
                        return;
                    mesh.CreateCreaseIndicesAttr().Set(VtIntArray({4, 5, 7, 6, 1, 3}));
                    mesh.CreateCreaseLengthsAttr().Set(VtIntArray({4, 2}));
                    mesh.CreateCreaseSharpnessesAttr().Set(VtFloatArray({sharpness, 0.7f * sharpness}));
                    mesh.CreateCornerIndicesAttr().Set(VtIntArray({2}));
                    mesh.CreateCornerSharpnessesAttr().Set(VtFloatArray({sharpness}));
                });
                return animate(stage, "/Cube", 3, [](GfVec3f p, float t) {
                    return GfVec3f(p[0] * (1.0f + 0.1f * t * p[1]), p[1] + 0.05f * t * p[2], p[2]);
                });
            };
            played(creased, 3, 2e-5, 5e-4, "a cube with creases of " + std::to_string(sharpness),
                   [](Viewport& view) { view.set("ucr:edgePixels", VtValue(2.0f)); });
        }
        {
            // What else is in the scene while a mesh deforms.
            const auto add = [&](const UsdStageRefPtr& stage, const char* path, const GfVec3f& at) {
                UsdStageRefPtr from = grid(4, 0.5f);
                SdfCopySpec(from->GetRootLayer(), SdfPath("/Grid"), stage->GetRootLayer(), SdfPath(path));
                UsdGeomMesh mesh(stage->GetPrimAtPath(SdfPath(path)));
                VtVec3fArray points;
                mesh.GetPointsAttr().Get(&points);
                for (GfVec3f& p : points)
                    p += at;
                mesh.GetPointsAttr().Set(points);
                return mesh;
            };
            const auto wave = [](GfVec3f p, float t) { return p + GfVec3f(0.0f, 0.2f * std::sin(3.0f * p[0] + t), 0.0f); };
            const auto glow = [](const UsdStageRefPtr& stage, const char* path) {
                UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath("/Glow"));
                UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath("/Glow/Surface"));
                surface.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
                surface.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(4.0f, 3.0f, 2.0f));
                material.CreateSurfaceOutput().ConnectToSource(
                    surface.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
                UsdShadeMaterialBindingAPI::Apply(stage->GetPrimAtPath(SdfPath(path))).Bind(material);
            };
            using Change = std::function<void(const UsdStageRefPtr&)>;
            const std::vector<std::pair<std::string, Change>> cases = {
                {"a plain mesh that deforms too", [&](const UsdStageRefPtr& s) {
                    add(s, "/Other", GfVec3f(0, 0.8f, 0));
                    animate(s, "/Other", 4, wave);
                }},
                {"one that glows", [&](const UsdStageRefPtr& s) {
                    add(s, "/Other", GfVec3f(0, 0.8f, 0));
                    animate(s, "/Other", 4, wave);
                    glow(s, "/Other");
                }},
                {"one that is a light of a set power and grows", [&](const UsdStageRefPtr& s) {
                    const UsdGeomMesh mesh = add(s, "/Other", GfVec3f(0, 0.8f, 0));
                    animate(s, "/Other", 4, [](GfVec3f p, float t) {
                        return GfVec3f(p[0] * (1.0f + 0.3f * t), p[1], p[2] * (1.0f + 0.3f * t));
                    });
                    UsdLuxLightAPI light(UsdLuxMeshLightAPI::Apply(mesh.GetPrim()).GetPrim());
                    light.CreateIntensityAttr().Set(5.0f);
                    light.CreateNormalizeAttr().Set(true);
                }},
                {"two that are the same", [&](const UsdStageRefPtr& s) {
                    for (const char* path : {"/Other", "/Another"})
                    {
                        const UsdGeomMesh mesh = add(s, path, GfVec3f(0, 0.8f, 0));
                        animate(s, path, 4, wave);
                        UsdGeomXformable(mesh).AddTranslateOp().Set(GfVec3d(path[1] == 'O' ? -0.8 : 0.8, 0, 0));
                    }
                }},
                {"two that are the same until one deforms", [&](const UsdStageRefPtr& s) {
                    for (const char* path : {"/Other", "/Another"})
                        UsdGeomXformable(add(s, path, GfVec3f(0, 0.8f, 0)))
                            .AddTranslateOp()
                            .Set(GfVec3d(path[1] == 'O' ? -0.8 : 0.8, 0, 0));
                    animate(s, "/Other", 4, [&](GfVec3f p, float t) { return t < 2.0f ? p : wave(p, t); });
                }},
                {"one that moves and deforms", [&](const UsdStageRefPtr& s) {
                    UsdAttribute at = UsdGeomXformable(add(s, "/Other", GfVec3f(0, 0.8f, 0))).AddTranslateOp().GetAttr();
                    for (int t = 0; t <= 4; ++t)
                        at.Set(GfVec3d(0.2 * t, 0.05 * t, 0), UsdTimeCode(t));
                    animate(s, "/Other", 4, wave);
                }},
                {"one that is hidden at first", [&](const UsdStageRefPtr& s) {
                    const UsdGeomMesh mesh = add(s, "/Other", GfVec3f(0, 0.8f, 0));
                    animate(s, "/Other", 4, wave);
                    mesh.CreateVisibilityAttr().Set(UsdGeomTokens->invisible, UsdTimeCode(0));
                    mesh.CreateVisibilityAttr().Set(UsdGeomTokens->inherited, UsdTimeCode(3));
                }},
                {"one instanced by points", [&](const UsdStageRefPtr& s) {
                    UsdGeomPointInstancer instancer = UsdGeomPointInstancer::Define(s, SdfPath("/Many"));
                    add(s, "/Many/Other", GfVec3f(0, 0.8f, 0));
                    animate(s, "/Many/Other", 4, wave);
                    instancer.CreatePrototypesRel().AddTarget(SdfPath("/Many/Other"));
                    instancer.CreateProtoIndicesAttr().Set(VtIntArray({0, 0, 0}));
                    instancer.CreatePositionsAttr().Set(VtVec3fArray({GfVec3f(-1, 0, 0), GfVec3f(0, 0, 0), GfVec3f(1, 0, 0)}));
                }},
            };
            for (const auto& [name, change] : cases)
            {
                const auto scene = [&, &change = change] {
                    UsdStageRefPtr stage = bent(smooth, 4)();
                    change(stage);
                    return stage;
                };
                Viewport view(scene()), fresh(scene());
                for (int t = 0; t < 4; ++t)
                    view.at(0, UsdTimeCode(t));
                const Frame a = view.at(0, UsdTimeCode(4)), b = fresh.at(0, UsdTimeCode(4));
                same(a, b, 1e-3, 5e-3, name);
                double color = 0.0;
                for (size_t i = 0; i < a.at("color").size(); ++i)
                    color += std::abs(a.at("color")[i] - b.at("color")[i]) / double(a.at("color").size());
                check(color < 2e-3 && reshaped(view) == 1, name + ": lit alike: " + std::to_string(color));
            }
        }
        {
            // Another displacement in the middle of it.
            UsdStageRefPtr stage = bent(smooth, 4)(), other = bent(smooth, 4)();
            const auto edit = [](const UsdStageRefPtr& s) {
                UsdShadeShader(s->GetPrimAtPath(SdfPath("/Material/Image"))).GetInput(TfToken("scale")).Set(GfVec4f(2.0f));
            };
            Viewport view(stage);
            for (int t = 0; t < 4; ++t)
                view.at(0, UsdTimeCode(t));
            edit(stage);
            edit(other);
            view.at(0, UsdTimeCode(3));
            Viewport fresh(other);
            same(view.at(0, UsdTimeCode(4)), fresh.at(0, UsdTimeCode(4)), 1e-3, 5e-3, "with another displacement on the way");
        }
        {
            // A final frame is the same whatever was played before it.
            Viewport view(bent(smooth, 4)()), fresh(bent(smooth, 4)());
            for (int t = 0; t < 4; ++t)
                view.at(0, UsdTimeCode(t));
            check(reshaped(view) == 1, "the viewport kept the mesh's cut");
            const std::string interactive = HdRenderSettingsTokens->enableInteractive.GetString();
            view.set(interactive.c_str(), VtValue(false));
            fresh.set(interactive.c_str(), VtValue(false));
            checkSame(view.at(0, UsdTimeCode(4)), fresh.at(0, UsdTimeCode(4)), "a final frame after playing");
            check(reshaped(view) == 0, "it was cut for itself");
        }
        TfDeleteFile(file);
    }
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
