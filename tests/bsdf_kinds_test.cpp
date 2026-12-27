// The fast BSDF for kinds of material the CPU has none of its own for, against the reference
// (bsdf_against_reference.h): the OptiX device compiles whatever kinds a scene's materials are. And the
// list of those it makes of a scene (device/scene_tables.h): a part that is lost there is lost in the image.
#define UCR_BSDF_KINDS 8
#define UCR_BSDF_KIND_0 UCR_PART_THIN_FILM
#define UCR_BSDF_KIND_1 (UCR_PART_TRANSLUCENCY | UCR_PART_THIN_WALLED)
#define UCR_BSDF_KIND_2 (UCR_PART_TRANSLUCENCY | UCR_PART_DISPERSION)
#define UCR_BSDF_KIND_3 UCR_PART_FUZZ
#define UCR_BSDF_KIND_4 (UCR_PART_FUZZ | UCR_PART_METAL)
#define UCR_BSDF_KIND_5 (UCR_PART_COAT | UCR_PART_FUZZ)
#define UCR_BSDF_KIND_6 (UCR_PART_COAT | UCR_PART_TRANSLUCENCY | UCR_PART_THIN_FILM)
#define UCR_BSDF_KIND_7 UCR_PART_ALL
#include "bsdf_against_reference.h"
#include "device/scene_tables.h"

#include <cstdio>

namespace {

// A material with parts, flagged as the material compiler does.
UcrMaterialGpu materialWith(uint32_t parts)
{
    UcrMaterialGpu m{};
    const uint32_t features = ((parts & UCR_PART_DISPERSION) != 0u ? UCR_FEATURE_DISPERSION : 0u) |
                              ((parts & UCR_PART_TRANSLUCENCY) != 0u ? UCR_FEATURE_TRANSLUCENCY : 0u) |
                              ((parts & UCR_PART_METAL) != 0u ? UCR_FEATURE_METALLIC : 0u);
    m.flags = features << UCR_MATERIAL_FEATURE_SHIFT;
    m.flags |= (parts & UCR_PART_COAT) != 0u ? UCR_MATERIAL_HAS_COAT : 0u;
    m.flags |= (parts & UCR_PART_FUZZ) != 0u ? UCR_MATERIAL_HAS_FUZZ : 0u;
    m.flags |= (parts & UCR_PART_THIN_FILM) != 0u ? UCR_MATERIAL_HAS_THIN_FILM : 0u;
    m.flags |= (parts & UCR_PART_THIN_WALLED) != 0u ? UCR_MATERIAL_THIN_WALLED : 0u;
    return m;
}

// Lists of scenes with up to 40 materials: 1 to 8 kinds without a gap between them, at most one that is
// not large, and one with every part of each material. Many large ones are called.
int wrongLists()
{
    int wrong = 0;
    Rng rng;
    for (int scene = 0; scene < 20000; ++scene)
    {
        std::vector<UcrMaterialGpu> materials;
        std::vector<uint32_t> parts;
        const uint32_t count = rng.nextU32() % 41u;
        const uint32_t allowed = rng.nextU32() & UCR_PART_ALL;
        for (uint32_t i = 0; i < count; ++i)
        {
            parts.push_back(rng.nextU32() & allowed);
            materials.push_back(materialWith(parts.back()));
        }
        UcrMaterialGpu hair{};
        hair.flags = UCR_MATERIAL_HAIR;
        materials.push_back(hair);

        const uint64_t kinds = ucr::bsdfKinds(materials);
        int plain = 0, large = 0;
        bool good = kinds != 0u && ucr::bsdfKindsCover(kinds, kinds);
        for (uint64_t k = kinds; k != 0u; k >>= 8)
        {
            good = good && (k & 0x80u) != 0u;
            ((k & UCR_PARTS_LARGE) == 0u ? plain : large) += 1;
        }
        for (const uint32_t p : parts)
            good = good && ucr::bsdfKindsCover(kinds, 0x80u | p);
        good = good && ucr::bsdfKindsCalled(kinds) == (large > 6);
        wrong += good && plain <= 1 ? 0 : 1;
    }
    // And a list does not cover what it lacks.
    return wrong + (ucr::bsdfKindsCover(0x80u | UCR_PART_COAT, 0x80u | UCR_PART_METAL) ? 1 : 0);
}

}  // namespace

int main()
{
    const int wrong = wrongLists();
    std::printf("%d lists of kinds are wrong\n", wrong);
    bool good = wrong == 0;
    for (const bool smooth : {false, true})
    {
        std::vector<OpenPBR_ResolvedInputs> materials;
        Rng rng;
        for (int i = 0; i < 4000; ++i)
            materials.push_back(smooth ? smoothInputs(rng) : randomInputs(rng));
        const BsdfComparison all = compareWithReference(materials);
        std::printf("%s: %zu comparisons, %zu differ%s%s, the others by %.3g at most; %s\n",
                    smooth ? "smooth materials" : "materials", all.compared, all.different,
                    all.first.empty() ? "" : ", first the ", all.first.c_str(), all.worst, all.rounding().c_str());
        good = good && all.different == 0 && all.rounds();
    }
    return good ? 0 : 1;
}
