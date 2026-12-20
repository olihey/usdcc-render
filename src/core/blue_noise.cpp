#include "core/blue_noise.h"

namespace ucr {
namespace {

alignas(64) constexpr uint32_t kSobolBlueNoise[kSobolBlueNoiseWords] = {
#include "third_party/oqmc/oqmc/data/sobol/keys.txt"
#include "third_party/oqmc/oqmc/data/sobol/ranks.txt"
};

}  // namespace

const uint32_t* sobolBlueNoiseTable()
{
    return kSobolBlueNoise;
}

}  // namespace ucr
