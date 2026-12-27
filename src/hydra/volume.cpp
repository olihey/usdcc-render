#include "hydra/volume.h"

#include "kernel/material/material_eval.h"

#ifdef UCR_HAS_OPENVDB
#include <openvdb/openvdb.h>
#include <openvdb/tools/Interpolation.h>
#include <openvdb/tools/LevelSetUtil.h>
#endif

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/range3d.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/work/loops.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <optional>

PXR_NAMESPACE_OPEN_SCOPE

#ifndef UCR_HAS_OPENVDB

std::shared_ptr<const ucr::VolumeDesc> HdUcrBuildVolume(std::vector<HdUcrVolumeField> const&,
                                                       ucr::CompiledMaterial const&, std::string* why)
{
    *why = "this build has no OpenVDB";
    return nullptr;
}

#else

namespace {

constexpr int kSide = 9;  // values of a brick, with its neighbours' first
constexpr size_t kMostBrickValues = size_t(1) << 31;  // of a volume, 4 GB; more is read at half the resolution
constexpr size_t kMostCells = size_t(1) << 26;

// A field as numbers of one or three floats a voxel.
struct Field
{
    uint32_t name = 0;
    openvdb::FloatGrid::ConstPtr scalar;
    openvdb::Vec3SGrid::ConstPtr vector;
    GfMatrix4d toVolume = GfMatrix4d(1.0);  // from its voxels

    template <class Function>
    void Visit(Function const& f) const
    {
        if (scalar)
            f(*scalar);
        else
            f(*vector);
    }
};

template <class To, class From>
typename To::ConstPtr Convert(openvdb::GridBase::Ptr const& grid)
{
    if (const typename From::Ptr typed = openvdb::gridPtrCast<From>(grid))
        return typename To::ConstPtr(new To(*typed));
    return nullptr;
}

bool Read(HdUcrVolumeField const& from, Field* to, std::string* why)
{
    static std::once_flag once;
    std::call_once(once, [] { openvdb::initialize(); });
    openvdb::GridBase::Ptr grid;
    try
    {
        openvdb::io::File file(from.path);
        file.open();
        if (from.gridIndex > 0)
        {
            const openvdb::GridPtrVecPtr all = file.getGrids();
            int index = 0;
            for (openvdb::GridBase::Ptr const& candidate : *all)
                if (candidate->getName() == from.gridName && index++ == from.gridIndex)
                    grid = candidate;
        }
        else if (file.hasGrid(from.gridName))
            grid = file.readGrid(from.gridName);
    }
    catch (std::exception const& error)
    {
        *why = from.path + ": " + error.what();
        return false;
    }
    if (!grid)
    {
        *why = from.path + " has no grid " + from.gridName;
        return false;
    }
    if (!grid->transform().isLinear())
    {
        *why = from.path + ": grid " + from.gridName + " is not a box of equal voxels";
        return false;
    }
    if (const auto typed = openvdb::gridPtrCast<openvdb::FloatGrid>(grid))
    {
        // A level set is the surface of a solid, full inside.
        if (typed->getGridClass() == openvdb::GRID_LEVEL_SET)
            openvdb::tools::sdfToFogVolume(*typed);
        to->scalar = typed;
    }
    else if (const auto vectors = openvdb::gridPtrCast<openvdb::Vec3SGrid>(grid))
        to->vector = vectors;
    else if (!(to->scalar = Convert<openvdb::FloatGrid, openvdb::DoubleGrid>(grid)) &&
             !(to->scalar = Convert<openvdb::FloatGrid, openvdb::Int32Grid>(grid)) &&
             !(to->vector = Convert<openvdb::Vec3SGrid, openvdb::Vec3DGrid>(grid)) &&
             !(to->vector = Convert<openvdb::Vec3SGrid, openvdb::Vec3IGrid>(grid)))
    {
        *why = from.path + ": grid " + from.gridName + " is of type " + grid->valueType();
        return false;
    }
    // OpenVDB's matrices are for row vectors, as USD's are.
    const openvdb::Mat4R m = grid->transform().baseMap()->getAffineMap()->getMat4();
    GfMatrix4d toField;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            toField[r][c] = m(r, c);
    to->name = from.name;
    to->toVolume = toField * from.toVolume;
    return true;
}

// Reads a field's values at places of the volume's grid.
class Sampler
{
public:
    Sampler(Field const& field, GfMatrix4d const& gridToVolume)
        : _toField(gridToVolume * field.toVolume.GetInverse())
    {
        if (field.scalar)
            _scalar.emplace(field.scalar->getConstAccessor());
        else
            _vector.emplace(field.vector->getConstAccessor());
        // Where its voxels are the grid's own, they are read as they are.
        _same = true;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
            {
                const double nearest = r == 3 && c < 3 ? std::round(_toField[3][c]) : (r == c ? 1.0 : 0.0);
                _same = _same && std::abs(_toField[r][c] - nearest) < 1e-6 * (r == 3 ? 1e2 : 1.0);
            }
        _shift = openvdb::Coord(int(std::round(_toField[3][0])), int(std::round(_toField[3][1])),
                                int(std::round(_toField[3][2])));
    }

    // Four numbers, as a primvar of one or three is read.
    void Read(GfVec3i const& at, float* out)
    {
        openvdb::Vec3s value;
        if (_same)
        {
            const openvdb::Coord ijk = openvdb::Coord(at[0], at[1], at[2]) + _shift;
            value = _scalar ? openvdb::Vec3s(_scalar->getValue(ijk)) : _vector->getValue(ijk);
        }
        else
        {
            const GfVec3d p = _toField.TransformAffine(GfVec3d(at));
            const openvdb::Vec3d x(p[0], p[1], p[2]);
            value = _scalar ? openvdb::Vec3s(openvdb::tools::BoxSampler::sample(*_scalar, x))
                            : openvdb::tools::BoxSampler::sample(*_vector, x);
        }
        out[0] = value.x();
        out[1] = _scalar ? 0.0f : value.y();
        out[2] = _scalar ? 0.0f : value.z();
        out[3] = 0.0f;
    }

private:
    GfMatrix4d _toField;
    bool _same = false;
    openvdb::Coord _shift;
    std::optional<openvdb::FloatGrid::ConstAccessor> _scalar;
    std::optional<openvdb::Vec3SGrid::ConstAccessor> _vector;
};

// A voxel for the program. World space is the volume's own, as instances share it.
struct VoxelEnv
{
    std::vector<Field> const* fields = nullptr;
    std::vector<Sampler> samplers;
    GfVec3i at;
    GfVec3f p;

    bool texture(uint32_t, float, float, uint32_t, uint32_t, float*, float = 0.0f) { return false; }
    bool primvar(uint32_t id, float* out)
    {
        for (size_t i = 0; i < fields->size(); ++i)
            if ((*fields)[i].name == id)
            {
                samplers[i].Read(at, out);
                return true;
            }
        return false;
    }
    void position(uint32_t, float* out)
    {
        std::copy_n(p.data(), 3, out);
        out[3] = 0.0f;
    }
    void normal(uint32_t, float* out) { out[0] = out[1] = out[3] = 0.0f, out[2] = 1.0f; }
    void tangent(uint32_t, float* out) { out[1] = out[2] = out[3] = 0.0f, out[0] = 1.0f; }
    void bitangent(uint32_t, float* out) { out[0] = out[2] = out[3] = 0.0f, out[1] = 1.0f; }
    void viewDirection(uint32_t, float* out) { out[0] = out[1] = out[3] = 0.0f, out[2] = -1.0f; }
    float time() { return 0.0f; }
    void transform(uint32_t, uint32_t, uint32_t, float*) {}
};

struct Voxel
{
    GfVec3f extinction, scattering, emission;
    float anisotropy;
};

float Max(GfVec3f const& v)
{
    return std::max({v[0], v[1], v[2]});
}

// Whether a is as much of each colour as of, times some number.
bool Proportional(GfVec3f const& a, GfVec3f const& of)
{
    const float most = Max(a);
    for (int c = 0; c < 3; ++c)
        if (std::abs(a[c] - of[c] * most) > 2e-3f * most)
            return false;
    return true;
}

uint16_t Half(float v)
{
    return GfHalf(std::clamp(v, 0.0f, 65504.0f)).bits();
}

}  // namespace

std::shared_ptr<const ucr::VolumeDesc> HdUcrBuildVolume(std::vector<HdUcrVolumeField> const& sources,
                                                       ucr::CompiledMaterial const& program, std::string* why)
{
    // The fields the program reads, as the others need not be loaded.
    std::vector<Field> fields;
    for (HdUcrVolumeField const& source : sources)
    {
        const bool read = std::any_of(program.code.begin(), program.code.end(), [&](UcrInstr const& i) {
            return ucr_instr_opcode(i) == UCR_OP_PRIMVAR && i.imm == source.name;
        });
        Field field;
        if (read && Read(source, &field, why))
            fields.push_back(std::move(field));
    }
    if (fields.empty())
    {
        if (why->empty())
            *why = "its material reads none of its fields";
        return nullptr;
    }

    // The grid is that of the field with the smallest voxels, round all of them.
    const auto voxel = [](Field const& f) { return std::abs(f.toVolume.GetDeterminant3()); };
    const Field& finest = *std::min_element(fields.begin(), fields.end(),
                                            [&](Field const& a, Field const& b) { return voxel(a) < voxel(b); });
    if (!(voxel(finest) > 0.0))
    {
        *why = "its voxels have no size";
        return nullptr;
    }
    auto volume = std::make_shared<ucr::VolumeDesc>();
    GfMatrix4d gridToVolume;
    std::vector<GfVec3i> filled;  // the bricks with anything in them
    for (int step = 1;; step *= 2)
    {
        // Where something is, in voxels of the grid, a piece at a time.
        const GfMatrix4d base = GfMatrix4d(1.0).SetScale(double(step)) * finest.toVolume;
        std::vector<GfRange3d> pieces;
        for (Field const& field : fields)
        {
            const GfMatrix4d toBase = field.toVolume * base.GetInverse();
            const auto add = [&](openvdb::CoordBBox const& box) {
                GfRange3d range;
                for (int c = 0; c < 8; ++c)
                    range.UnionWith(toBase.TransformAffine(GfVec3d(c & 1 ? box.max().x() : box.min().x(),
                                                                  c & 2 ? box.max().y() : box.min().y(),
                                                                  c & 4 ? box.max().z() : box.min().z())));
                pieces.push_back(range);
            };
            field.Visit([&](auto const& grid) {
                for (auto leaf = grid.tree().cbeginLeaf(); leaf; ++leaf)
                    if (!leaf->isEmpty())
                    {
                        openvdb::CoordBBox box;
                        leaf->evalActiveBoundingBox(box);
                        add(box);
                    }
                auto tile = grid.cbeginValueOn();
                tile.setMaxDepth(decltype(tile)::LEAF_DEPTH - 1);
                for (; tile; ++tile)
                    add(tile.getBoundingBox());
            });
        }
        // From a voxel with something in it the medium fades out to the next one.
        GfRange3d all;
        for (GfRange3d const& piece : pieces)
            all.UnionWith(piece);
        if (all.IsEmpty())
        {
            *why = "its fields are empty";
            return nullptr;
        }
        const auto brickOf = [](double x) { return int64_t(std::floor(x / 8.0)); };
        int64_t first[3];
        size_t cells = 1;
        for (int c = 0; c < 3; ++c)
        {
            first[c] = brickOf(std::floor(all.GetMin()[c] + 1e-6) - 1.0);
            const int64_t size = brickOf(std::ceil(all.GetMax()[c] - 1e-6)) - first[c] + 1;
            volume->bricks[c] = uint32_t(std::clamp<int64_t>(size, 1, 1 << 20));
            cells = cells > kMostCells ? cells : cells * volume->bricks[c];
        }
        if (cells > kMostCells)
            continue;
        std::vector<uint8_t> has(cells, 0);
        for (GfRange3d const& piece : pieces)
        {
            int64_t lo[3], hi[3];
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = std::max<int64_t>(brickOf(std::floor(piece.GetMin()[c] + 1e-6) - 1.0) - first[c], 0);
                hi[c] = std::min<int64_t>(brickOf(std::ceil(piece.GetMax()[c] - 1e-6)) - first[c], volume->bricks[c] - 1);
            }
            for (int64_t z = lo[2]; z <= hi[2]; ++z)
                for (int64_t y = lo[1]; y <= hi[1]; ++y)
                    for (int64_t x = lo[0]; x <= hi[0]; ++x)
                        has[size_t(x + volume->bricks[0] * (y + volume->bricks[1] * z))] = 1;
        }
        if (size_t(std::count(has.begin(), has.end(), 1)) * UCR_VOLUME_BRICK_VALUES > kMostBrickValues)
            continue;
        if (step > 1)
            *why = TfStringPrintf("read at 1/%d of its resolution", step);
        filled.clear();
        for (size_t i = 0; i < cells; ++i)
            if (has[i])
                filled.emplace_back(int(i % volume->bricks[0]), int(i / volume->bricks[0] % volume->bricks[1]),
                                    int(i / volume->bricks[0] / volume->bricks[1]));
        gridToVolume = GfMatrix4d(1.0).SetTranslate(GfVec3d(first[0] * 8.0, first[1] * 8.0, first[2] * 8.0)) * base;
        break;
    }
    std::copy_n(gridToVolume.data(), 16, volume->gridToVolume);

    const auto environment = [&] {
        VoxelEnv env;
        env.fields = &fields;
        for (Field const& field : fields)
            env.samplers.emplace_back(field, gridToVolume);
        return env;
    };
    const auto evaluate = [&](VoxelEnv& env, GfVec3i const& at) {
        env.at = at;
        env.p = GfVec3f(gridToVolume.TransformAffine(GfVec3d(at)));
        float slots[UCR_SLOT_STORAGE];
        std::copy_n(program.slots, UCR_SLOT_STORAGE, slots);
        ucr_material_run(program.code.data(), uint32_t(program.code.size()), program.constants.data(), slots, env);
        const auto colour = [&](int slot) {
            GfVec3f v;
            for (int c = 0; c < 3; ++c)
                v[c] = slots[slot + c] > 0.0f && std::isfinite(slots[slot + c]) ? slots[slot + c] : 0.0f;
            return v;
        };
        Voxel voxel;
        voxel.scattering = colour(UCR_VOLUME_SLOT_SCATTERING);
        voxel.extinction = colour(UCR_VOLUME_SLOT_ABSORPTION) + voxel.scattering;
        voxel.emission = colour(UCR_VOLUME_SLOT_EMISSION);
        voxel.anisotropy = slots[UCR_VOLUME_SLOT_ANISOTROPY];
        return voxel;
    };
    const auto each = [](GfVec3i const& brick, auto const& visit) {
        size_t i = 0;
        for (int z = 0; z < kSide; ++z)
            for (int y = 0; y < kSide; ++y)
                for (int x = 0; x < kSide; ++x)
                    visit(i++, brick * 8 + GfVec3i(x, y, z));
    };

    // What the colours are like where the medium is thickest: most are the same everywhere but for
    // how much there is, which then is all that has to be kept for each voxel.
    std::vector<Voxel> thickest(filled.size()), brightest(filled.size());
    WorkParallelForN(filled.size(), [&](size_t begin, size_t end) {
        VoxelEnv env = environment();
        for (size_t b = begin; b < end; ++b)
        {
            thickest[b] = brightest[b] = Voxel{GfVec3f(0.0f), GfVec3f(0.0f), GfVec3f(0.0f), 0.0f};
            each(filled[b], [&](size_t, GfVec3i const& at) {
                const Voxel v = evaluate(env, at);
                if (Max(v.extinction) > Max(thickest[b].extinction))
                    thickest[b] = v;
                if (Max(v.emission) > Max(brightest[b].emission))
                    brightest[b] = v;
            });
        }
    });
    Voxel thick{GfVec3f(0.0f), GfVec3f(0.0f), GfVec3f(0.0f), 0.0f}, bright = thick;
    std::vector<GfVec3i> kept;
    for (size_t b = 0; b < filled.size(); ++b)
    {
        if (Max(thickest[b].extinction) > Max(thick.extinction))
            thick = thickest[b];
        if (Max(brightest[b].emission) > Max(bright.emission))
            bright = brightest[b];
        if (Max(thickest[b].extinction) > 0.0f || Max(brightest[b].emission) > 0.0f)
            kept.push_back(filled[b]);
    }
    if (kept.empty())
    {
        *why = "it has no density";
        return nullptr;
    }
    const GfVec3f extinction = Max(thick.extinction) > 0.0f ? thick.extinction / Max(thick.extinction) : GfVec3f(1.0f);
    const GfVec3f emission = Max(bright.emission) > 0.0f ? bright.emission / Max(bright.emission) : GfVec3f(0.0f);
    GfVec3f albedo(0.0f);
    for (int c = 0; c < 3; ++c)
        albedo[c] = thick.extinction[c] > 0.0f ? thick.scattering[c] / thick.extinction[c] : 0.0f;
    std::atomic<bool> oneExtinction{true}, oneAlbedo{true}, oneEmission{true};
    WorkParallelForN(kept.size(), [&](size_t begin, size_t end) {
        VoxelEnv env = environment();
        for (size_t b = begin; b < end; ++b)
            each(kept[b], [&](size_t, GfVec3i const& at) {
                const Voxel v = evaluate(env, at);
                if (!Proportional(v.extinction, extinction))
                    oneExtinction = false;
                for (int c = 0; c < 3; ++c)
                    if (std::abs(v.scattering[c] - v.extinction[c] * albedo[c]) > 2e-3f * Max(v.extinction))
                        oneAlbedo = false;
                if (!Proportional(v.emission, emission))
                    oneEmission = false;
            });
    });
    volume->extinctionChannels = oneExtinction ? 1 : 3;
    volume->scatteringChannels = oneAlbedo ? 0 : 3;
    volume->emissionChannels = !(Max(emission) > 0.0f) ? 0 : oneEmission ? 1 : 3;
    volume->anisotropy = std::clamp(thick.anisotropy, -0.99f, 0.99f);
    std::copy_n(extinction.data(), 3, volume->extinction);
    std::copy_n(albedo.data(), 3, volume->albedo);
    std::copy_n(emission.data(), 3, volume->emission);
    volume->brickCount = kept.size();
    if (!volume->allocate())
    {
        *why = "there is no memory for it";
        return nullptr;
    }

    const size_t cells = size_t(volume->bricks[0]) * volume->bricks[1] * volume->bricks[2];
    std::fill_n(volume->index, cells, UCR_VOLUME_EMPTY);
    std::fill_n(volume->majorants, cells, 0.0f);
    // Media that glow without taking light out of a ray have to be looked at too: about four times
    // a brick, of a voxel's size in the volume's space.
    const float glance = float(0.5 / std::cbrt(std::abs(gridToVolume.GetDeterminant3())));
    WorkParallelForN(kept.size(), [&](size_t begin, size_t end) {
        VoxelEnv env = environment();
        for (size_t b = begin; b < end; ++b)
        {
            uint16_t* out = volume->data + b * volume->channels() * UCR_VOLUME_BRICK_VALUES;
            float most = 0.0f;
            bool glows = false;
            each(kept[b], [&](size_t i, GfVec3i const& at) {
                const Voxel v = evaluate(env, at);
                uint16_t* to = out + i;
                const auto put = [&](float value) {
                    *to = Half(value);
                    to += UCR_VOLUME_BRICK_VALUES;
                    return ucr_half(*(to - UCR_VOLUME_BRICK_VALUES));
                };
                if (volume->extinctionChannels == 1)
                    most = std::max(most, put(Max(v.extinction)));
                else
                    for (int c = 0; c < 3; ++c)
                        most = std::max(most, put(v.extinction[c]));
                if (volume->scatteringChannels == 3)
                    for (int c = 0; c < 3; ++c)
                        put(v.scattering[c]);
                if (volume->emissionChannels == 1)
                    put(Max(v.emission));
                else if (volume->emissionChannels == 3)
                    for (int c = 0; c < 3; ++c)
                        put(v.emission[c]);
                glows = glows || Max(v.emission) > 0.0f;
            });
            const size_t cell = size_t(kept[b][0]) + volume->bricks[0] * (size_t(kept[b][1]) + size_t(volume->bricks[1]) * size_t(kept[b][2]));
            volume->index[cell] = uint32_t(b);
            volume->majorants[cell] = glows ? std::max(most, glance) : most;
        }
    });
    return volume;
}

#endif

PXR_NAMESPACE_CLOSE_SCOPE
