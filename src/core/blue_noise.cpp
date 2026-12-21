#include "core/blue_noise.h"

#include <vector>

namespace ucr {
namespace {

constexpr uint32_t kSobolKeys[kSobolBlueNoiseSize] = {
#include "third_party/oqmc/oqmc/data/sobol/keys.txt"
};

constexpr uint32_t kSobolRanks[kSobolBlueNoiseSize] = {
#include "third_party/oqmc/oqmc/data/sobol/ranks.txt"
};

// On the heap: half a megabyte is half of a thread's stack on Windows.
std::vector<uint32_t> buildInterleaved()
{
    std::vector<uint32_t> table(kSobolBlueNoiseWords);
    for (size_t i = 0; i < kSobolBlueNoiseSize; ++i)
    {
        table[i * 2u + 0u] = kSobolKeys[i];
        table[i * 2u + 1u] = kSobolRanks[i];
    }
    return table;
}

}  // namespace

const uint32_t* sobolBlueNoiseTable()
{
    static const auto kTable = buildInterleaved();
    return kTable.data();
}

}  // namespace ucr
