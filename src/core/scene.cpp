#include "core/scene.h"

#include <mutex>
#include <unordered_map>

namespace ucr {

UcrMaterialGpu defaultMaterial()
{
    UcrMaterialGpu m{};
    ucr_material_set_defaults(m.slots);
    for (int c = 0; c < 3; ++c)
        m.slots[UCR_SLOT_BASE_COLOR + c] = 0.18f;
    m.slots[UCR_SLOT_SPECULAR_ROUGHNESS] = 0.5f;
    return m;
}

uint32_t primvarNameId(const std::string& name)
{
    static std::mutex mutex;
    static std::unordered_map<std::string, uint32_t> ids = {{"st", UCR_PRIMVAR_ST}};
    std::lock_guard<std::mutex> lock(mutex);
    auto found = ids.find(name);
    if (found != ids.end())
        return found->second;
    const uint32_t id = uint32_t(ids.size());
    ids.emplace(name, id);
    return id;
}

}  // namespace ucr
