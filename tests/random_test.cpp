// The Sobol sequence of kernel/util/random.h against OpenQMC's, which it stands in for: every index
// of the four dimensions, and draws of one to four dimensions with many seeds.
#include "kernel/util/random.h"

#include <cstdio>

namespace {

long long failures = 0;

template <int D>
void everyIndex()
{
    long long differ = 0;
    for (uint32_t i = 0; i < 65536u; ++i)
        differ += ucr_sobol_reversed_index<D>(i) != oqmc::sobolReversedIndex(uint16_t(i), D);
    std::printf("%s dimension %d: %lld of 65536 indices differ\n", differ ? "FAIL" : "ok  ", D, differ);
    failures += differ;
}

template <int N>
void draws()
{
    long long differ = 0;
    uint32_t seed = 1u;
    for (uint32_t k = 0; k < 1000000u; ++k)
    {
        seed = seed * 747796405u + 2891336453u;
        const uint32_t index = k % 3u == 0u ? k : seed >> 11u;  // sample numbers, and any
        uint32_t ours[N], theirs[N];
        ucr_scrambled_sobol<N>(index, seed, ours);
        oqmc::shuffledScrambledSobol<N>(index, seed, theirs);
        bool same = true;
        for (int d = 0; d < N; ++d)
            same = same && ours[d] == theirs[d];
        differ += !same;
    }
    std::printf("%s draws of %d: %lld of 1000000 differ\n", differ ? "FAIL" : "ok  ", N, differ);
    failures += differ;
}

}  // namespace

int main()
{
    everyIndex<0>();
    everyIndex<1>();
    everyIndex<2>();
    everyIndex<3>();
    draws<1>();
    draws<2>();
    draws<3>();
    draws<4>();
    return failures ? 1 : 0;
}
