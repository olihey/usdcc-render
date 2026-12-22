// Displacement and refinement by size on screen (docs/ARCHITECTURE.md §4.4), through UsdImagingGL:
//  - surfaces cut by ucr:edgePixels are the ones the levels of subdivision lead to, with their hard
//    edges, seams and fronts, and follow the camera once it rests;
//  - displaced meshes are the shapes the displacement says, from values, primvars and textures, with
//    those shapes' normals, closed where texture coordinates or normals have seams;
//  - an edited displacement gives what a fresh scene does, and other edits leave the shape.
#include "surfaces.h"

#include <pxr/base/tf/fileUtils.h>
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
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
