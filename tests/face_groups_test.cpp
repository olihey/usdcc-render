// Meshes whose faces have several materials, by GeomSubsets (docs/ARCHITECTURE.md §4.2), through
// UsdImagingGL:
//  - every face has the material of its subset, and those in none the mesh's own;
//  - nothing else shows it: shape, normals, texture coordinates, faces and prims are those of the mesh
//    whole, also refined, displaced, instanced and lit;
//  - faces of invisible subsets are not there, and what subsets get wrong is passed over;
//  - edits give what a fresh scene does, and copies share their meshes whatever they are bound to.
#include "surfaces.h"

#include <pxr/imaging/hd/filteringSceneIndex.h>
#include <pxr/imaging/hd/overlayContainerDataSource.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>

namespace {

const GfVec3f kRed(0.9f, 0.1f, 0.2f), kGreen(0.1f, 0.8f, 0.3f), kBlue(0.2f, 0.3f, 0.7f);
const TfTokenVector kAovs = {TfToken("primvars:st"), TfToken("primvars:face"), HdAovTokens->primId};

// A material that is seen as its color whatever the light, which it adds to the scene.
UsdShadeShader glowing(const UsdStageRefPtr& stage, const char* path, const GfVec3f& color)
{
    UsdShadeMaterial material = UsdShadeMaterial::Define(stage, SdfPath(path));
    UsdShadeShader surface = UsdShadeShader::Define(stage, SdfPath(path).AppendChild(TfToken("Surface")));
    surface.CreateIdAttr().Set(TfToken("UsdPreviewSurface"));
    surface.CreateInput(TfToken("diffuseColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
    surface.CreateInput(TfToken("useSpecularWorkflow"), SdfValueTypeNames->Int).Set(1);
    surface.CreateInput(TfToken("specularColor"), SdfValueTypeNames->Color3f).Set(GfVec3f(0.0f));
    surface.CreateInput(TfToken("emissiveColor"), SdfValueTypeNames->Color3f).Set(color);
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput(TfToken("surface"), SdfValueTypeNames->Token));
    return surface;
}

// One that only reflects.
UsdShadeShader painted(const UsdStageRefPtr& stage, const char* path, const GfVec3f& color)
{
    UsdShadeShader surface = glowing(stage, path, GfVec3f(0.0f));
    surface.GetInput(TfToken("diffuseColor")).Set(color);
    return surface;
}

void bind(const UsdPrim& prim, const char* material)
{
    UsdShadeMaterialBindingAPI::Apply(prim).Bind(UsdShadeMaterial(prim.GetStage()->GetPrimAtPath(SdfPath(material))));
}

UsdGeomSubset subset(const UsdGeomMesh& mesh, const char* name, const VtIntArray& faces, const char* material)
{
    UsdGeomSubset made = UsdGeomSubset::CreateGeomSubset(mesh, TfToken(name), UsdGeomTokens->face, faces,
                                                         TfToken("materialBind"));
    if (material)
        bind(made.GetPrim(), material);
    return made;
}

void threeMaterials(const UsdStageRefPtr& stage)
{
    glowing(stage, "/Red", kRed);
    glowing(stage, "/Green", kGreen);
    glowing(stage, "/Blue", kBlue);
}

// The cube all red, but for a green side and, at the top, a blue one. Seen are the faces 0, 2 and 4.
UsdStageRefPtr grouped(const TfToken& scheme, const std::function<void(UsdGeomMesh)>& change = {})
{
    return cube(scheme, [&](UsdGeomMesh mesh) {
        threeMaterials(mesh.GetPrim().GetStage());
        bind(mesh.GetPrim(), "/Red");
        subset(mesh, "sides", {2, 3}, "/Green");
        subset(mesh, "top", {4}, "/Blue");
        if (change)
            change(mesh);
    });
}

UsdStageRefPtr whole(const TfToken& scheme, const std::function<void(UsdGeomMesh)>& change = {})
{
    return cube(scheme, [&](UsdGeomMesh mesh) {
        threeMaterials(mesh.GetPrim().GetStage());
        bind(mesh.GetPrim(), "/Red");
        if (change)
            change(mesh);
    });
}

// Hides the prim /Cube/gone. A stage has no visibility on GeomSubsets, an application's scene index may.
class Hiding : public HdSingleInputFilteringSceneIndexBase
{
public:
    explicit Hiding(const HdSceneIndexBaseRefPtr& input) : HdSingleInputFilteringSceneIndexBase(input) {}
    HdSceneIndexPrim GetPrim(const SdfPath& path) const override
    {
        HdSceneIndexPrim prim = _GetInputSceneIndex()->GetPrim(path);
        if (path == SdfPath("/Cube/gone") && prim.dataSource)
            prim.dataSource = HdOverlayContainerDataSource::New(
                HdRetainedContainerDataSource::New(HdVisibilitySchema::GetSchemaToken(),
                                                   HdVisibilitySchema::Builder()
                                                       .SetVisibility(HdRetainedTypedSampledDataSource<bool>::New(false))
                                                       .Build()),
                prim.dataSource);
        return prim;
    }
    SdfPathVector GetChildPrimPaths(const SdfPath& path) const override
    {
        return _GetInputSceneIndex()->GetChildPrimPaths(path);
    }

protected:
    void _PrimsAdded(const HdSceneIndexBase&, const HdSceneIndexObserver::AddedPrimEntries& entries) override
    {
        _SendPrimsAdded(entries);
    }
    void _PrimsRemoved(const HdSceneIndexBase&, const HdSceneIndexObserver::RemovedPrimEntries& entries) override
    {
        _SendPrimsRemoved(entries);
    }
    void _PrimsDirtied(const HdSceneIndexBase&, const HdSceneIndexObserver::DirtiedPrimEntries& entries) override
    {
        _SendPrimsDirtied(entries);
    }
};

// Whether each of the faces 0 to 5 is seen in the color given for it, and all those named are seen.
void checkColors(const Frame& frame, const std::vector<GfVec3f>& colors, const std::vector<int>& seen,
                 const std::string& what)
{
    std::map<int, size_t> count;
    double off = 0.0;
    for (const size_t p : inside(frame))
    {
        const int face = int(frame.at("elementId")[p * 4]);
        ++count[face];
        for (size_t c = 0; c < 3; ++c)
            off = std::max(off, double(std::abs(frame.at("color")[p * 4 + c] - colors[size_t(face)][int(c)])));
    }
    bool all = true;
    for (const int face : seen)
        all = all && count[face] > 100;
    char text[64];
    std::snprintf(text, sizeof(text), " (%zu faces, colors off by %.1e)", count.size(), off);
    check(all && off < 2e-3, what + text);
}

// The AOVs of the shape, which materials have no part in.
void checkShape(const Frame& a, const Frame& b, const std::string& what)
{
    std::string where;
    for (const char* name : {"elementId", "primId", "normal", "Peye", "primvars:st", "primvars:face"})
        if (most(a.at(name), b.at(name)) > 1e-4)
            where += std::string(" ") + name + " " + std::to_string(most(a.at(name), b.at(name)));
    check(where.empty(), what + (where.empty() ? "" : ": not" + where));
}

int64_t stat(const Viewport& view, const std::string& name)
{
    return VtDictionaryGet<int64_t>(view.stats(), name, VtDefault = int64_t(-1));
}

}  // namespace

int main()
{
    HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
        "usdcc Render",
        [](const std::string&, const HdSceneIndexBaseRefPtr& input, const HdContainerDataSourceHandle&) {
            return HdSceneIndexBaseRefPtr(TfCreateRefPtr(new Hiding(input)));
        },
        nullptr, 0, HdSceneIndexPluginRegistry::InsertionOrderAtStart);
    const TfToken flat = UsdGeomTokens->none, smooth = UsdGeomTokens->catmullClark;
    const GfVec3d eye(3, 2.5, 5);
    const std::vector<GfVec3f> colors = {kRed, kRed, kGreen, kGreen, kBlue, kRed};
    const std::vector<int> seen = {0, 2, 4};
    // Polygons, subdivided ones, and those cut by their size on screen.
    for (const auto& [scheme, level, pixels] :
         {std::make_tuple(flat, 0, 0.0f), std::make_tuple(smooth, 4, 0.0f), std::make_tuple(smooth, 0, 4.0f)})
    {
        Viewport parts(grouped(scheme), eye, 4, kAovs), one(whole(scheme), eye, 4, kAovs);
        for (Viewport* view : {&parts, &one})
            view->set("ucr:edgePixels", VtValue(pixels));
        const Frame a = parts.at(level), b = one.at(level);
        const std::string name = pixels > 0.0f ? "cut by pixels" : level > 0 ? "subdivided" : "polygons";
        checkColors(a, colors, seen, name + ": each face has its material");
        checkColors(b, std::vector<GfVec3f>(6, kRed), seen, name + ": and without subsets that of the mesh");
        checkShape(a, b, name + ": the shape is that of the whole mesh");
    }
    // Lit by the dome and by itself, not flat colors: with one color for all, the image is the same.
    {
        const auto lit = [](bool parts) {
            return cube(UsdGeomTokens->catmullClark, [&](UsdGeomMesh mesh) {
                const UsdStageRefPtr stage = mesh.GetPrim().GetStage();
                for (const char* path : {"/A", "/B"})
                    painted(stage, path, kRed);
                bind(mesh.GetPrim(), "/A");
                if (parts)
                    subset(mesh, "some", {0, 3, 4}, "/B");
            });
        };
        Viewport parts(lit(true), eye, 64), one(lit(false), eye, 64);
        const double off = difference(parts.at(3), one.at(3), "color");
        check(off < 1e-3, "no border shows between materials that are alike: " + std::to_string(off));
    }
    // What is not shown, and what is wrong.
    {
        Viewport view(grouped(flat, [](UsdGeomMesh mesh) {
            mesh.CreateDoubleSidedAttr().Set(true);
            subset(mesh, "gone", {0, 4}, "/Blue");
        }));
        // Through the holes the far sides are seen from within.
        const Frame frame = view.at(0);
        bool gone = true;
        for (const size_t p : inside(frame))
            gone = gone && frame.at("elementId")[p * 4] != 0.0f && frame.at("elementId")[p * 4] != 4.0f;
        check(gone, "faces of an invisible subset are not there");
        checkColors(frame, colors, {1, 2, 3, 5}, "and what is behind them is seen");
    }
    {
        Viewport view(grouped(flat, [](UsdGeomMesh mesh) {
            const UsdStageRefPtr stage = mesh.GetPrim().GetStage();
            subset(mesh, "unbound", {0, 1}, nullptr);
            subset(mesh, "outside", {-3, 6, 1000}, "/Blue");
            subset(mesh, "whatTheMeshHas", {0, 2}, "/Red");
            UsdGeomSubset::CreateGeomSubset(mesh, TfToken("points"), UsdGeomTokens->point, {0, 1, 2, 3});
            bind(stage->GetPrimAtPath(SdfPath("/Cube/points")), "/Blue");
        }));
        checkColors(view.at(0), colors, seen, "subsets without a material, of points or of faces there are not change nothing");
    }
    {
        Viewport view(cube(flat, [](UsdGeomMesh mesh) {
            threeMaterials(mesh.GetPrim().GetStage());
            subset(mesh, "all", {0, 1, 2, 3, 4, 5}, "/Green");
        }));
        checkColors(view.at(0), std::vector<GfVec3f>(6, kGreen), seen, "one subset may have every face");
    }
    // Edits.
    {
        UsdStageRefPtr stage = grouped(flat);
        Viewport view(stage, eye, 4, kAovs);
        const Frame first = view.at(0);
        UsdGeomSubset top(stage->GetPrimAtPath(SdfPath("/Cube/top")));
        bind(top.GetPrim(), "/Green");
        checkColors(view.at(0), {kRed, kRed, kGreen, kGreen, kGreen, kRed}, seen, "a subset bound to another material");
        bind(top.GetPrim(), "/Blue");
        checkSame(view.at(0), first, "and back");
        top.GetIndicesAttr().Set(VtIntArray{0});
        checkColors(view.at(0), {kBlue, kRed, kGreen, kGreen, kRed, kRed}, seen, "given other faces");
        top.GetPrim().SetActive(false);
        checkColors(view.at(0), {kRed, kRed, kGreen, kGreen, kRed, kRed}, seen, "and removed");
        top.GetPrim().SetActive(true);
        top.GetIndicesAttr().Set(VtIntArray{4});
        checkSame(view.at(0), first, "back as it was, the image is too");
        UsdShadeInput color = UsdShadeShader(stage->GetPrimAtPath(SdfPath("/Blue/Surface"))).GetInput(TfToken("emissiveColor"));
        color.Set(kGreen);
        checkColors(view.at(0), {kRed, kRed, kGreen, kGreen, kGreen, kRed}, seen, "an edited material is seen on its faces");
        color.Set(kBlue);
        bind(stage->GetPrimAtPath(SdfPath("/Cube")), "/Blue");
        checkColors(view.at(0), {kBlue, kBlue, kGreen, kGreen, kBlue, kBlue}, seen, "the mesh bound to another material");
        bind(stage->GetPrimAtPath(SdfPath("/Cube")), "/Red");
        checkColors(view.at(0), colors, seen, "and back");
        // The prim moves, and then its points: all its parts with it.
        UsdGeomXformOp move = UsdGeomMesh(stage->GetPrimAtPath(SdfPath("/Cube"))).AddTranslateOp();
        move.Set(GfVec3d(0.4, -0.2, 0.3));
        view.at(0);
        move.Set(GfVec3d(0.5, 0.3, -0.4));
        UsdStageRefPtr fresh = grouped(flat);
        UsdGeomMesh(fresh->GetPrimAtPath(SdfPath("/Cube"))).AddTranslateOp().Set(GfVec3d(0.5, 0.3, -0.4));
        Viewport there(fresh, eye, 4, kAovs);
        checkSame(view.at(0), there.at(0), "moved, all of it is where a fresh scene has it");
        for (const UsdStageRefPtr& each : {stage, fresh})
        {
            UsdAttribute points = UsdGeomMesh(each->GetPrimAtPath(SdfPath("/Cube"))).GetPointsAttr();
            VtVec3fArray at;
            points.Get(&at);
            for (GfVec3f& p : at)
                p = GfVec3f(p[0] * 0.8f, p[1] * 1.1f, p[2] + 0.2f * p[1]);
            points.Set(at);
        }
        checkSame(view.at(0), there.at(0), "and with other points");
    }
    // Instances, moved as those of one prim are, and copies with other materials.
    {
        const auto scene = [](const GfVec3f& second) {
            UsdStageRefPtr stage = grouped(UsdGeomTokens->none);
            UsdGeomPointInstancer instancer = UsdGeomPointInstancer::Define(stage, SdfPath("/Many"));
            stage->DefinePrim(SdfPath("/Many/Cube")).GetReferences().AddInternalReference(SdfPath("/Cube"));
            stage->GetPrimAtPath(SdfPath("/Many/Cube")).SetActive(true);
            instancer.CreatePrototypesRel().AddTarget(SdfPath("/Many/Cube"));
            instancer.CreateProtoIndicesAttr().Set(VtIntArray{0, 0});
            instancer.CreatePositionsAttr().Set(VtVec3fArray{GfVec3f(-1.3f, 0, 0), second});
            instancer.CreateScalesAttr().Set(VtVec3fArray{GfVec3f(0.5f), GfVec3f(0.5f)});
            stage->GetPrimAtPath(SdfPath("/Cube")).SetActive(false);
            return stage;
        };
        UsdStageRefPtr stage = scene(GfVec3f(1, 0, 0));
        Viewport view(stage, eye, 4, kAovs), fresh(scene(GfVec3f(1.2f, 0.4f, 0)), eye, 4, kAovs);
        checkColors(view.at(0), colors, seen, "both instances have every material");
        UsdGeomPointInstancer(stage->GetPrimAtPath(SdfPath("/Many")))
            .GetPositionsAttr()
            .Set(VtVec3fArray{GfVec3f(-1.3f, 0, 0), GfVec3f(1.2f, 0.4f, 0)});
        checkSame(view.at(0), fresh.at(0), "one that moves takes all its parts");
    }
    {
        UsdStageRefPtr stage = grouped(flat);
        UsdGeomXform::Define(stage, SdfPath("/Copy")).AddTranslateOp().Set(GfVec3d(-2.5, 0, 0));
        const auto copy = [&](const char* path) {
            UsdPrim prim = stage->DefinePrim(SdfPath(path));
            prim.GetReferences().AddInternalReference(SdfPath("/Cube"));
            return prim;
        };
        copy("/Copy/Cube");
        // Relationships in a reference to a prim follow it only within that prim: these name others.
        bind(stage->GetPrimAtPath(SdfPath("/Copy/Cube")), "/Green");
        bind(stage->GetPrimAtPath(SdfPath("/Copy/Cube/sides")), "/Blue");
        bind(stage->GetPrimAtPath(SdfPath("/Copy/Cube/top")), "/Red");
        // The copy has a value of its own from the start: OpenUSD 26.11 still gives the referenced one after
        // the first that is set over it.
        UsdGeomSubset copied(stage->GetPrimAtPath(SdfPath("/Copy/Cube/top")));
        copied.GetIndicesAttr().Set(VtIntArray{4});
        Viewport view(stage, GfVec3d(4, 3.5, 7));
        view.at(0);
        const int64_t meshes = stat(view, "meshes");
        check(meshes == 3, "a copy with other materials shares the three meshes: " + std::to_string(meshes));
        copied.GetIndicesAttr().Set(VtIntArray{0});
        view.at(0);
        const int64_t apart = stat(view, "meshes");
        check(apart == 6, "and with other faces it does not: " + std::to_string(apart));
    }
    // A subset that glows lights the rest as a mesh of its own would.
    {
        const auto lamp = [](bool parts) {
            UsdStageRefPtr stage = UsdStage::CreateInMemory();
            glowing(stage, "/Lamp", GfVec3f(6.0f));
            painted(stage, "/Floor", GfVec3f(0.7f));
            const VtVec3fArray floor{{-2, -1, 2}, {2, -1, 2}, {2, -1, -2}, {-2, -1, -2}},
                light{{-1, 0, -1.5f}, {0, 0, -1.5f}, {0, 1, -1.5f}, {-1, 1, -1.5f}};
            const auto mesh = [&](const char* path, const std::vector<VtVec3fArray>& quads, const char* material) {
                UsdGeomMesh made = UsdGeomMesh::Define(stage, SdfPath(path));
                VtVec3fArray points;
                VtIntArray indices;
                for (const VtVec3fArray& quad : quads)
                    for (const GfVec3f& p : quad)
                    {
                        indices.push_back(int(points.size()));
                        points.push_back(p);
                    }
                made.CreatePointsAttr().Set(points);
                made.CreateFaceVertexIndicesAttr().Set(indices);
                made.CreateFaceVertexCountsAttr().Set(VtIntArray(quads.size(), 4));
                made.CreateSubdivisionSchemeAttr().Set(UsdGeomTokens->none);
                made.CreateDoubleSidedAttr().Set(true);
                bind(made.GetPrim(), material);
                return made;
            };
            if (parts)
                subset(mesh("/Both", {floor, light}, "/Floor"), "lamp", {1}, "/Lamp");
            else
            {
                mesh("/A", {floor}, "/Floor");
                mesh("/B", {light}, "/Lamp");
            }
            return stage;
        };
        Viewport parts(lamp(true), eye, 256, {}), apart(lamp(false), eye, 256, {});
        const Image a = parts.at(0).at("color"), b = apart.at(0).at("color");
        double sum = 0.0, off = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            sum += b[i];
            off += std::abs(a[i] - b[i]);
        }
        check(sum > 1000.0 && off < 0.01 * sum, "a subset that glows lights as a mesh does: " + std::to_string(off / sum) + " off");
    }
    // Displacement: that of each face's material, closed where one meets the other.
    {
        const auto raised = [](float all, float top) {
            return cube(UsdGeomTokens->catmullClark, [&](UsdGeomMesh mesh) {
                const UsdStageRefPtr stage = mesh.GetPrim().GetStage();
                for (const auto& [path, color, by] :
                     {std::make_tuple("/Low", kRed, all), std::make_tuple("/High", kBlue, top)})
                {
                    UsdShadeShader surface = glowing(stage, path, color);
                    surface.CreateInput(TfToken("displacement"), SdfValueTypeNames->Float).Set(by);
                    if (by != 0.0f)
                        UsdShadeMaterial(stage->GetPrimAtPath(SdfPath(path)))
                            .CreateDisplacementOutput()
                            .ConnectToSource(surface.CreateOutput(TfToken("displacement"), SdfValueTypeNames->Token));
                }
                bind(mesh.GetPrim(), "/Low");
                subset(mesh, "top", {4}, "/High");
            });
        };
        Viewport plain(raised(0.0f, 0.0f), eye, 4, kAovs), top(raised(0.0f, 0.3f), eye, 4, kAovs),
            both(raised(0.2f, 0.2f), eye, 4, kAovs);
        for (Viewport* view : {&plain, &top, &both})
            view->set("ucr:edgePixels", VtValue(4.0f));
        const Frame still = plain.at(0), up = top.at(0), out = both.at(0);
        // How far the pixels of each face are from where they were, in the direction of the eye.
        const auto moved = [&](const Frame& now, int face) {
            double sum = 0.0;
            size_t count = 0;
            for (size_t p = 0; p < kSize * kSize; ++p)
                if (still.at("elementId")[p * 4] == float(face) && now.at("elementId")[p * 4] == float(face) &&
                    now.at("color")[p * 4 + 3] > 0.99f && still.at("color")[p * 4 + 3] > 0.99f)
                {
                    sum += std::abs(double(now.at("Peye")[p * 4 + 2]) - still.at("Peye")[p * 4 + 2]);
                    ++count;
                }
            return count ? sum / double(count) : -1.0;
        };
        check(moved(up, 4) > 0.1 && moved(up, 0) >= 0.0 && moved(up, 0) < 0.02, "a subset's displacement moves its faces alone: " +
              std::to_string(moved(up, 4)) + ", the others " + std::to_string(moved(up, 0)));
        checkColors(up, {kRed, kRed, kRed, kRed, kBlue, kRed}, seen, "which keep their materials");
        int open = 0;
        for (int y = 40; y < kSize - 40; ++y)
            for (int x = 40; x < kSize - 40; ++x)
                open += up.at("color")[size_t(y * kSize + x) * 4 + 3] < 0.99f && still.at("color")[size_t(y * kSize + x) * 4 + 3] > 0.99f;
        check(open == 0, "and the surface stays closed: " + std::to_string(open) + " open pixels");
        const Frame one = [&] {
            Viewport view(cube(smooth, [](UsdGeomMesh mesh) {
                const UsdStageRefPtr stage = mesh.GetPrim().GetStage();
                UsdShadeShader surface = glowing(stage, "/Low", kRed);
                surface.CreateInput(TfToken("displacement"), SdfValueTypeNames->Float).Set(0.2f);
                UsdShadeMaterial(stage->GetPrimAtPath(SdfPath("/Low")))
                    .CreateDisplacementOutput()
                    .ConnectToSource(surface.CreateOutput(TfToken("displacement"), SdfValueTypeNames->Token));
                bind(mesh.GetPrim(), "/Low");
            }), eye, 4, kAovs);
            view.set("ucr:edgePixels", VtValue(4.0f));
            return view.at(0);
        }();
        checkShape(out, one, "materials displaced alike give the shape of one");
    }
    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
