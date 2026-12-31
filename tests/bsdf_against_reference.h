// The fast BSDF against the reference (kernel/closure/bsdf.h), for the kinds of material that the
// file including this has it compiled for: bsdf_test.cpp the kinds the CPU has, bsdf_kinds_test.cpp
// others that a scene can ask the OptiX device for.
//
// The fast one is the reference's formulas without the parts and lobes a material lacks, and those
// add nothing. So its values, pdfs and samples have to be the reference's but for the last bits (a
// layer that is not there is a multiplication less), and where they are not, it has gone its own
// way: after a change to it, or after an update of the reference that it has not followed.
//
// A sample is held to more than to be near the reference's: its direction is the reference's, and its
// density and its weight are of the reference's pdf and value of that direction. The reference's own
// sample has them another way (kernel/closure/openpbr_fast_sample.h), and where a lobe is as narrow as
// a mirror's, or is seen from its very edge, differs from its own pdf and value by rounding. How often,
// and that it adds up to nothing, is checked apart.
#pragma once

#include "kernel/closure/bsdf.h"

// The reference again for each kind, with OpenPBR's own switches (OPENPBR_GET_SPECIALIZATION_CONSTANT)
// as the kind has them. A switch that is on for nothing is not without effect: light refracted without
// dispersion then goes through the code for three wavelengths, whose rounding is another where a
// lobe is narrow, and a lobe that reflects nothing has no density without translucency's code.
#define UCR_PARTS_WITHOUT_SWITCH (UCR_PART_THIN_FILM | UCR_PART_THIN_WALLED)
#define UCR_BSDF_KIND ucr_reference_0
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_0 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#if UCR_BSDF_KINDS > 1
#define UCR_BSDF_KIND ucr_reference_1
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_1 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif
#if UCR_BSDF_KINDS > 2
#define UCR_BSDF_KIND ucr_reference_2
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_2 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif
#if UCR_BSDF_KINDS > 3
#define UCR_BSDF_KIND ucr_reference_3
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_3 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif
#if UCR_BSDF_KINDS > 4
#define UCR_BSDF_KIND ucr_reference_4
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_4 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif
#if UCR_BSDF_KINDS > 5
#define UCR_BSDF_KIND ucr_reference_5
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_5 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif
#if UCR_BSDF_KINDS > 6
#define UCR_BSDF_KIND ucr_reference_6
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_6 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif
#if UCR_BSDF_KINDS > 7
#define UCR_BSDF_KIND ucr_reference_7
#define UCR_BSDF_KIND_PARTS (UCR_BSDF_KIND_7 | UCR_PARTS_WITHOUT_SWITCH)
#include "bsdf_reference_kind.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// Deterministic PCG32 for Monte Carlo BSDF checks.
struct Rng
{
    uint64_t state = 0x853c49e6748fea9bull;
    uint32_t nextU32()
    {
        uint64_t old = state;
        state = old * 6364136223846793005ull + 1442695040888963407ull;
        uint32_t xorshifted = uint32_t(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = uint32_t(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    }
    float next() { return float(nextU32() >> 8) * (1.0f / 16777216.0f); }
    // Draws in a fixed order: the order in which arguments are evaluated is the compiler's choice,
    // and the tests should see the same numbers everywhere.
    vec3 next3()
    {
        const float a = next(), b = next(), c = next();
        return vec3(a, b, c);
    }
};

vec3 uniformSphere(float u0, float u1)
{
    const float z = 1.0f - 2.0f * u0;
    const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = 2.0f * 3.14159265358979323846f * u1;
    return vec3(r * std::cos(phi), r * std::sin(phi), z);
}

// A material with every part there, gone or between, a third of the time each.
OpenPBR_ResolvedInputs randomInputs(Rng& rng)
{
    auto weight = [&rng] {
        const float pick = rng.next(), value = rng.next();
        return pick < 0.34f ? 0.0f : (pick < 0.67f ? 1.0f : value);
    };
    auto colour = [&rng] {
        const float pick = rng.next();
        const vec3 value = rng.next3();
        return pick < 0.1f ? vec3(0.0f) : (pick < 0.3f ? vec3(1.0f) : value);
    };
    auto sometimes = [&rng](float most) {
        const float pick = rng.next(), value = rng.next();
        return pick < 0.5f ? 0.0f : value * most;
    };
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();
    in.base_weight = weight();
    in.base_color = colour();
    in.base_diffuse_roughness = rng.next();
    in.base_metalness = weight();
    in.subsurface_weight = weight();
    in.subsurface_color = colour();
    in.subsurface_radius = 0.05f + rng.next();
    in.subsurface_scatter_anisotropy = rng.next() * 1.6f - 0.8f;
    in.specular_weight = weight();
    in.specular_color = colour();
    in.specular_roughness = rng.next();
    in.specular_roughness_anisotropy = sometimes(1.0f);
    in.specular_ior = 1.05f + 1.5f * rng.next();
    in.coat_weight = weight();
    in.coat_color = colour();
    in.coat_roughness = rng.next();
    in.coat_roughness_anisotropy = sometimes(1.0f);
    in.coat_ior = 1.2f + rng.next();
    in.coat_darkening = rng.next();
    in.fuzz_weight = weight();
    in.fuzz_color = colour();
    in.fuzz_roughness = rng.next();
    in.transmission_weight = weight();
    in.transmission_color = colour();
    in.transmission_depth = sometimes(2.0f);
    const float scatters = rng.next();
    const vec3 scatter = rng.next3();
    in.transmission_scatter = scatters < 0.5f ? vec3(0.0f) : scatter;
    in.transmission_scatter_anisotropy = rng.next() * 1.6f - 0.8f;
    in.transmission_dispersion_scale = sometimes(1.0f);
    in.transmission_dispersion_abbe_number = 10.0f + 50.0f * rng.next();
    in.thin_film_weight = weight();
    in.thin_film_thickness = rng.next();
    in.thin_film_ior = 1.2f + rng.next();
    in.emission_luminance = sometimes(5.0f);
    in.emission_color = colour();
    in.geometry_opacity = 1.0f;
    in.geometry_thin_walled = rng.next() < 0.3f;
    in.geometry_basis = openpbr_make_basis(vec3(0, 0, 1), vec3(1, 0, 0), 1.0f);
    in.geometry_coat_basis = in.geometry_basis;
    return in;
}

// The same as narrow as lobes come: smooth, and half of them stretched. A quarter is glass that spreads
// colours far apart: a direction is then of one colour's lobe and not of the others'.
OpenPBR_ResolvedInputs smoothInputs(Rng& rng)
{
    OpenPBR_ResolvedInputs in = randomInputs(rng);
    auto narrow = [&rng] {
        const float pick = rng.next(), value = rng.next();
        return pick < 0.2f ? 0.0f : 0.1f * value * value;
    };
    in.specular_roughness = narrow();
    in.coat_roughness = narrow();
    const float pick = rng.next(), abbe = rng.next(), ior = rng.next();
    if (pick < 0.25f)
    {
        in.transmission_weight = in.transmission_dispersion_scale = in.specular_weight = 1.0f;
        in.base_metalness = 0.0f;
        in.transmission_dispersion_abbe_number = 10.0f + 10.0f * abbe;
        in.specular_ior = 1.4f + 0.4f * ior;
    }
    return in;
}

// The slots of a material with inputs (kernel/material/material_types.h); its frames are the query's.
void writeSlots(const OpenPBR_ResolvedInputs& in, float* s)
{
    std::fill(s, s + UCR_SLOT_STORAGE, 0.0f);
    auto three = [s](int slot, const vec3& v) {
        s[slot] = v.x;
        s[slot + 1] = v.y;
        s[slot + 2] = v.z;
    };
    s[UCR_SLOT_BASE_WEIGHT] = in.base_weight;
    three(UCR_SLOT_BASE_COLOR, in.base_color);
    s[UCR_SLOT_BASE_DIFFUSE_ROUGHNESS] = in.base_diffuse_roughness;
    s[UCR_SLOT_BASE_METALNESS] = in.base_metalness;
    s[UCR_SLOT_SUBSURFACE_WEIGHT] = in.subsurface_weight;
    three(UCR_SLOT_SUBSURFACE_COLOR, in.subsurface_color);
    s[UCR_SLOT_SUBSURFACE_RADIUS] = in.subsurface_radius;
    three(UCR_SLOT_SUBSURFACE_RADIUS_SCALE, in.subsurface_radius_scale);
    s[UCR_SLOT_SUBSURFACE_SCATTER_ANISOTROPY] = in.subsurface_scatter_anisotropy;
    s[UCR_SLOT_SPECULAR_WEIGHT] = in.specular_weight;
    three(UCR_SLOT_SPECULAR_COLOR, in.specular_color);
    s[UCR_SLOT_SPECULAR_ROUGHNESS] = in.specular_roughness;
    s[UCR_SLOT_SPECULAR_ROUGHNESS_ANISOTROPY] = in.specular_roughness_anisotropy;
    s[UCR_SLOT_SPECULAR_IOR] = in.specular_ior;
    s[UCR_SLOT_COAT_WEIGHT] = in.coat_weight;
    three(UCR_SLOT_COAT_COLOR, in.coat_color);
    s[UCR_SLOT_COAT_ROUGHNESS] = in.coat_roughness;
    s[UCR_SLOT_COAT_ROUGHNESS_ANISOTROPY] = in.coat_roughness_anisotropy;
    s[UCR_SLOT_COAT_IOR] = in.coat_ior;
    s[UCR_SLOT_COAT_DARKENING] = in.coat_darkening;
    s[UCR_SLOT_FUZZ_WEIGHT] = in.fuzz_weight;
    three(UCR_SLOT_FUZZ_COLOR, in.fuzz_color);
    s[UCR_SLOT_FUZZ_ROUGHNESS] = in.fuzz_roughness;
    s[UCR_SLOT_TRANSMISSION_WEIGHT] = in.transmission_weight;
    three(UCR_SLOT_TRANSMISSION_COLOR, in.transmission_color);
    s[UCR_SLOT_TRANSMISSION_DEPTH] = in.transmission_depth;
    three(UCR_SLOT_TRANSMISSION_SCATTER, in.transmission_scatter);
    s[UCR_SLOT_TRANSMISSION_SCATTER_ANISOTROPY] = in.transmission_scatter_anisotropy;
    s[UCR_SLOT_TRANSMISSION_DISPERSION_SCALE] = in.transmission_dispersion_scale;
    s[UCR_SLOT_TRANSMISSION_DISPERSION_ABBE_NUMBER] = in.transmission_dispersion_abbe_number;
    s[UCR_SLOT_THIN_FILM_WEIGHT] = in.thin_film_weight;
    s[UCR_SLOT_THIN_FILM_THICKNESS] = in.thin_film_thickness;
    s[UCR_SLOT_THIN_FILM_IOR] = in.thin_film_ior;
    s[UCR_SLOT_EMISSION_LUMINANCE] = in.emission_luminance;
    three(UCR_SLOT_EMISSION_COLOR, in.emission_color);
    s[UCR_SLOT_GEOMETRY_OPACITY] = in.geometry_opacity;
    s[UCR_SLOT_GEOMETRY_THIN_WALLED] = in.geometry_thin_walled ? 1.0f : 0.0f;
}

// A hit on a surface facing z seen from wo, by a path with nothing special about it.
UcrClosureQuery makeQuery(const vec3& wo)
{
    UcrClosureQuery query;
    query.wo = wo;
    query.n = query.coatN = vec3(0, 0, 1);
    query.t = query.coatT = vec3(1, 0, 0);
    query.handed = 1.0f;
    query.minRoughness = 0.0f;
    query.throughput = vec3(1.0f);
    query.rgbWavelengths = OpenPBR_BaseRgbWavelengths_nm;
    query.toLight = vec3(0, 0, 1);
    query.lightDiffuse = query.lightSpecular = 1.0f;
    query.u = vec3(0.0f);
    query.wanted = 0u;
    query.exteriorIor = OpenPBR_VacuumIor;
    return query;
}

// The material without the parts that a kind has not.
OpenPBR_ResolvedInputs restrictTo(OpenPBR_ResolvedInputs in, uint32_t parts)
{
    if ((parts & UCR_PART_COAT) == 0u)
        in.coat_weight = 0.0f;
    if ((parts & UCR_PART_FUZZ) == 0u)
        in.fuzz_weight = 0.0f;
    if ((parts & UCR_PART_TRANSLUCENCY) == 0u)
        in.transmission_weight = in.subsurface_weight = 0.0f;
    if ((parts & UCR_PART_DISPERSION) == 0u)
        in.transmission_dispersion_scale = 0.0f;
    if ((parts & UCR_PART_METAL) == 0u)
        in.base_metalness = 0.0f;
    if ((parts & UCR_PART_THIN_FILM) == 0u)
        in.thin_film_weight = 0.0f;
    if ((parts & UCR_PART_THIN_WALLED) == 0u)
        in.geometry_thin_walled = false;
    return in;
}

struct BsdfKind
{
    uint32_t parts;
    void (*closure)(const float*, UcrClosureQuery, UcrClosureResult&);
    void (*reference)(const float*, UcrClosureQuery, UcrClosureResult&);  // with the kind's switches
};

std::vector<BsdfKind> bsdfKindsHere()
{
    return {
        {UCR_BSDF_KIND_0, ucr_kind_0::ucr_closure, ucr_reference_0::ucr_closure},
#if UCR_BSDF_KINDS > 1
        {UCR_BSDF_KIND_1, ucr_kind_1::ucr_closure, ucr_reference_1::ucr_closure},
#endif
#if UCR_BSDF_KINDS > 2
        {UCR_BSDF_KIND_2, ucr_kind_2::ucr_closure, ucr_reference_2::ucr_closure},
#endif
#if UCR_BSDF_KINDS > 3
        {UCR_BSDF_KIND_3, ucr_kind_3::ucr_closure, ucr_reference_3::ucr_closure},
#endif
#if UCR_BSDF_KINDS > 4
        {UCR_BSDF_KIND_4, ucr_kind_4::ucr_closure, ucr_reference_4::ucr_closure},
#endif
#if UCR_BSDF_KINDS > 5
        {UCR_BSDF_KIND_5, ucr_kind_5::ucr_closure, ucr_reference_5::ucr_closure},
#endif
#if UCR_BSDF_KINDS > 6
        {UCR_BSDF_KIND_6, ucr_kind_6::ucr_closure, ucr_reference_6::ucr_closure},
#endif
#if UCR_BSDF_KINDS > 7
        {UCR_BSDF_KIND_7, ucr_kind_7::ucr_closure, ucr_reference_7::ucr_closure},
#endif
    };
}

struct BsdfComparison
{
    size_t compared = 0, different = 0;
    size_t samples = 0, oneSided = 0;  // samples both have, and those only one has, of no density by the other
    size_t roundedApart = 0;  // samples whose weights are 1% apart: the reference's sample from its own value and pdf
    size_t lost = 0;          // directions whose density has lost the lobe that they are of
    double weights = 0.0, weightsTried = 0.0;  // the sums of the weights, times the path's throughput
    // Rounding is rare, and favours neither: what is not rounding is in different.
    bool rounds() const
    {
        return roundedApart * 200 <= samples && oneSided * 1000 <= samples && lost * 1000 <= samples &&
               std::fabs(weightsTried - weights) <= 0.002 * weights;
    }
    std::string rounding() const
    {
        return std::to_string(samples) + " samples, " + std::to_string(oneSided) + " more of one alone, " +
               std::to_string(roundedApart) + " with weights 1% apart, " + std::to_string(lost) +
               " of a density without the lobe, the sums of the weights apart by " +
               std::to_string(1e6 * (weightsTried / weights - 1.0)) + "e-6";
    }
    double worst = 0.0;  // relative, of what is not taken for different
    std::string first;
};

// Each kind on each material as far as it has the parts, against the reference with the same switches:
// everything a path is told. And the kind that a hit with those slots goes to, against the reference
// with every switch on: what the surface emits, what is behind it and the BSDF's value.
BsdfComparison compareWithReference(const std::vector<OpenPBR_ResolvedInputs>& materials)
{
    const int kViews = 3, kDirections = 12;
    BsdfComparison all;
    Rng rng;
    std::string where;
    auto differs = [&](const std::string& what) {
        if (all.different++ == 0)
            all.first = what + where;
    };
    double tolerance = 0.0;
    auto same = [&](float a, float b) {
        if (a == b || (a != a && b != b))
            return true;
        const double error = std::fabs(double(a) - double(b)) / std::max({std::fabs(double(a)), std::fabs(double(b)), 1e-6});
        if (error <= tolerance)
            all.worst = std::max(all.worst, error);
        return error <= tolerance;
    };
    auto sameVec = [&](const vec3& a, const vec3& b) { return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z); };
    auto sameValue = [&](const OpenPBR_DiffuseSpecular& a, const OpenPBR_DiffuseSpecular& b) {
        return sameVec(a.diffuse, b.diffuse) && sameVec(a.specular, b.specular);
    };
    auto black = [](const OpenPBR_DiffuseSpecular& f) {
        const vec3 sum = openpbr_get_sum_of_diffuse_specular(f);
        return sum.x == 0.0f && sum.y == 0.0f && sum.z == 0.0f;
    };
    auto comparePlace = [&](const UcrClosureResult& reference, const UcrClosureResult& tried, const char* which) {
        ++all.compared;
        if (!sameVec(reference.emission, tried.emission))
            differs(std::string(which) + "emission");
        if (!sameVec(reference.volume.extinction_coefficient, tried.volume.extinction_coefficient) ||
            !sameVec(reference.volume.albedo, tried.volume.albedo) ||
            !same(reference.volume.anisotropy, tried.volume.anisotropy))
            differs(std::string(which) + "volume");
        if (!sameValue(reference.light, tried.light))
            differs(std::string(which) + "value");
    };

    const std::vector<BsdfKind> kinds = bsdfKindsHere();
    for (size_t m = 0; m < materials.size(); ++m)
    {
        const BsdfKind& kind = kinds[m % kinds.size()];
        float slots[UCR_SLOT_STORAGE];
        writeSlots(restrictTo(materials[m], kind.parts), slots);
        where = " of material " + std::to_string(m) + " in kind " + std::to_string(m % kinds.size());
        for (int v = 0; v < kViews; ++v)
        {
            // From anywhere, the back too, with the throughput and the wavelengths of some path.
            const float v0 = rng.next(), v1 = rng.next();
            UcrClosureQuery query = makeQuery(uniformSphere(v0, v1));
            query.throughput = v == 0 ? vec3(1.0f) : rng.next3();
            if (v == 2)
            {
                // Of one colour, as behind dispersive glass, with nothing or next to nothing left of the others.
                const vec3 left = query.throughput * ((m / kinds.size()) % 2 == 0 ? 0.0f : 1e-3f);
                const int colour = int(m / kinds.size() / 2 % 3);
                query.throughput = vec3(colour == 0 ? 3.0f : left.x, colour == 1 ? 3.0f : left.y, colour == 2 ? 3.0f : left.z);
            }
            const vec3 shift = rng.next3();
            if (v == 2)
                query.rgbWavelengths = OpenPBR_BaseRgbWavelengths_nm + (shift - vec3(0.5f)) * 60.0f;
            query.lightDiffuse = v == 1 ? 0.5f : 1.0f;
            for (int d = 0; d < kDirections; ++d)
            {
                const float d0 = rng.next(), d1 = rng.next();
                query.toLight = uniformSphere(d0, d1);
                query.u = rng.next3();
                query.wanted = UCR_CLOSURE_LIGHT | UCR_CLOSURE_LIGHT_PDF | UCR_CLOSURE_SAMPLE;
                UcrClosureResult reference, tried;
                kind.reference(slots, query, reference);
                kind.closure(slots, query, tried);
                tolerance = 2e-5;
                comparePlace(reference, tried, "");
                if (!same(reference.lightPdf, tried.lightPdf))
                    differs("pdf");
                // A surface that is all black still has a sample, of a lobe that is not there: without
                // weight in both, which ends the path wherever it points.
                const UcrClosureResult sample = tried;
                if (!(black(reference.scattered) && black(sample.scattered)))
                {
                    // The direction and the lobe are the reference's, but for those towards which it says
                    // itself that nothing is scattered: at a narrow lobe's edge.
                    if (reference.pdf > 0.0f && sample.pdf > 0.0f &&
                        (reference.lobe != sample.lobe || !sameVec(reference.wi, sample.wi)))
                        differs("sample's direction");
                    if ((reference.pdf > 0.0f) != (sample.pdf > 0.0f))
                    {
                        query.wanted = UCR_CLOSURE_TOWARDS_U;
                        query.u = reference.pdf > 0.0f ? reference.wi : sample.wi;
                        UcrClosureResult towards;
                        kind.reference(slots, query, towards);
                        ++all.oneSided;
                        if (reference.pdf <= 0.0f || towards.pdf > 0.0f)
                            differs("sample's being there");
                    }
                    // The weight: the reference's sample has it of the microfacet it drew, ours of the direction.
                    if (reference.pdf > 0.0f && sample.pdf > 0.0f)
                    {
                        const vec3 a = openpbr_get_sum_of_diffuse_specular(reference.scattered) * query.throughput;
                        const vec3 b = openpbr_get_sum_of_diffuse_specular(sample.scattered) * query.throughput;
                        ++all.samples;
                        all.weights += double(a.x) + double(a.y) + double(a.z);
                        all.weightsTried += double(b.x) + double(b.y) + double(b.z);
                        const double error = std::fabs(double(a.x) - b.x) + std::fabs(double(a.y) - b.y) +
                                             std::fabs(double(a.z) - b.z);
                        all.roundedApart += error > 0.01 * (double(a.x) + double(a.y) + double(a.z)) ? 1 : 0;
                    }
                }
                if (reference.pdf > 0.0f)
                {
                    // Towards the sample, which finds the narrow lobes.
                    query.wanted = UCR_CLOSURE_TOWARDS_U;
                    query.u = reference.wi;
                    kind.reference(slots, query, reference);
                    kind.closure(slots, query, tried);
                    if (!sameValue(reference.scattered, tried.scattered) ||
                        (!black(reference.scattered) && !same(reference.pdf, tried.pdf)))
                        differs("value towards a sample");
                    // And the sample's own density and value are those, not nearly: but where that density
                    // has lost the lobe (UCR_FAST_MOST_WEIGHT), and would make it weigh a million.
                    // By what the path has of each colour: one it has nothing of may weigh anything.
                    const vec3 value = openpbr_get_sum_of_diffuse_specular(reference.scattered) * query.throughput;
                    const float weight = std::max({value.x, value.y, value.z}) /
                                         std::max({query.throughput.x, query.throughput.y, query.throughput.z});
                    if (weight > 100.0f * reference.pdf)
                        ++all.lost;
                    else if (sample.pdf > 0.0f && !black(reference.scattered) &&
                        (!same(reference.pdf, sample.pdf) ||
                         !sameValue(reference.scattered, openpbr_scale_diffuse_specular(sample.scattered, sample.pdf))))
                        differs("sample's density");
                }

                query.wanted = UCR_CLOSURE_LIGHT;
                ucr_closure_at(false, slots, query, reference);
                ucr_closure_at(true, slots, query, tried);
                tolerance = 1e-3;
                comparePlace(reference, tried, "chosen kind's ");
            }
        }
    }
    return all;
}

}  // namespace
