// The light path expression compiler, AOV names and Cryptomatte's hash, without a scene.
#include "core/aov.h"
#include "core/lpe.h"
#include "output/cryptomatte.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    if (!ok)
    {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

const std::vector<std::string> kGroups = {"key", "fill"};

// Whether the expression matches a path: its events, and what it ends at.
bool matches(const std::string& expression, const std::vector<uint32_t>& events, uint32_t end)
{
    std::vector<std::string> errors;
    const ucr::LpeSet set = ucr::compileLpes({"C<VS>O", expression}, kGroups, &errors);
    check(errors.size() <= 1 && set.start.size() == 2, "compiles: " + expression);
    uint32_t state = set.start[1];
    for (const uint32_t event : events)
        state = set.next[state * UCR_LPE_EVENTS + event];
    return (set.accept[state] & end) != 0;
}

bool fails(const std::string& expression)
{
    std::vector<std::string> errors;
    const ucr::LpeSet set = ucr::compileLpes({expression}, {}, &errors);
    return errors.size() == 1 && set.start.size() == 1 && set.start[0] == 0;
}

}  // namespace

int main()
{
    constexpr uint32_t RD = UCR_LPE_REFLECT_DIFFUSE, RG = UCR_LPE_REFLECT_GLOSSY, RS = UCR_LPE_REFLECT_SPECULAR,
                       TD = UCR_LPE_TRANSMIT_DIFFUSE, TS = UCR_LPE_TRANSMIT_SPECULAR, V = UCR_LPE_VOLUME;
    const uint32_t O = UCR_LPE_END_EMISSION, L = UCR_LPE_END_LIGHT(0), key = UCR_LPE_END_LIGHT(1),
                   fillDome = UCR_LPE_END_DOME(2), B = UCR_LPE_END_DOME(0);
    const struct
    {
        const char* expression;
        std::vector<uint32_t> events;
        uint32_t end;
        bool match;
    } cases[] = {
        {"C.*[LO]", {}, O, true},
        {"C.*[LO]", {RD, TS, V, RG}, B, true},
        {"C<RD>L", {RD}, L, true},
        {"C<RD>L", {RD}, O, false},
        {"C<RD>L", {RG}, L, false},
        {"C<RD>L", {RD, RD}, L, false},
        {"C<RD>L", {RD}, key, true},
        {"C<.D>L", {TD}, B, true},
        {"CD+L", {RD, TD, RD}, L, true},
        {"CD+L", {}, L, false},
        {"CD.+L", {RD}, L, false},
        {"C<R[GS]>.*L", {RS, RD}, L, true},
        {"C<R[^D]>.*L", {RG}, L, true},
        {"C<R[^D]>.*L", {RD}, L, false},
        {"C[^D]*L", {RG, TS}, L, true},
        {"C[^D]*L", {RG, RD}, L, false},
        {"CDS+L|CO", {RD, RS, TS}, L, true},
        {"CDS+L|CO", {}, O, true},
        {"C(DG){2}L", {RD, RG, RD, RG}, L, true},
        {"C(DG){2}L", {RD, RG}, L, false},
        {"CD{1,3}L", {RD, RD, RD}, L, true},
        {"CD{1,3}L", {RD, RD, RD, RD}, L, false},
        {"CV.*L", {V, RD}, L, true},
        {"C.*B", {RD}, B, true},
        {"C.*B", {RD}, L, false},
        {"C.*<L.'key'>", {RD}, key, true},
        {"C.*<L.'key'>", {RD}, L, false},
        {"C.*<L.'fill'>", {RD}, fillDome, true},
        {"C.*<L.'nobody'>", {RD}, key, false},
    };
    for (const auto& c : cases)
        check(matches(c.expression, c.events, c.end) == c.match, std::string(c.expression) + (c.match ? " matches" : " does not match"));

    for (const char* text : {"", "L", "C<RD", "C[LO", "CQL", "C(D L", "CD{", "CD{3,1}L", "C<RX>L", "C**)", "CD<R.'key'>L",
                             "C((((((((((D{60}){60}){60}){60}L"})
        check(fails(text), std::string("is refused: ") + text);

    // Known answers of MurmurHash3_x86_32 with seed 0, and of the specification's own example.
    check(ucr::cryptoHash("hello") == 0x248bfa47u, "hash of hello");
    check(ucr::cryptoHash("hello, world") == 0x149bbb7fu, "hash of hello, world");
    check(ucr::cryptoHash("The quick brown fox jumps over the lazy dog") == 0x2e4ff723u, "hash of a sentence");
    for (int i = 0; i < 100000; ++i)
    {
        const uint32_t exponent = ucr::cryptoHash("name" + std::to_string(i)) >> 23 & 255u;
        if (exponent == 0u || exponent == 255u)
        {
            check(false, "a hash is an ordinary float");
            break;
        }
    }
    const auto metadata = ucr::cryptoMetadata("cryptoObject", {{0x0123abcdu, "/a \"b\""}});
    check(metadata.size() == 4, "four attributes a layer");
    for (const auto& [name, value] : metadata)
        if (name.size() > 9 && name.compare(name.size() - 9, 9, "/manifest") == 0)
            check(value == "{\"/a \\\"b\\\"\":\"0123abcd\"}", "manifest: " + value);

    using Kind = ucr::AovName::Kind;
    check(ucr::parseAovName("cryptoMaterial02").kind == Kind::Crypto && ucr::parseAovName("cryptoMaterial02").rank == 4 &&
              ucr::parseAovName("cryptoMaterial02").layer == 1, "cryptoMaterial02");
    check(ucr::parseAovName("cryptoMaterial09").kind == Kind::None, "there is no cryptoMaterial09");
    check(ucr::parseAovName("lpe:CD").text == "CD" && ucr::parseAovName("primvars:st").text == "st", "prefixes");
    check(ucr::parseAovName("lpe:").kind == Kind::None && ucr::parseAovName("motion").kind == Kind::None, "unknown names");

    std::printf(failures ? "%d checks failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
