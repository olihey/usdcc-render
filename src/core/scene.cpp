#include "core/scene.h"

namespace ucr {

UcrMaterialGpu defaultMaterial()
{
    UcrMaterialGpu m{};
    m.baseColor[0] = m.baseColor[1] = m.baseColor[2] = 0.18f;
    m.metallic = 0.0f;
    m.specularColor[0] = m.specularColor[1] = m.specularColor[2] = 0.0f;
    m.roughness = 0.5f;
    m.ior = 1.5f;
    m.opacity = 1.0f;
    m.clearcoatRoughness = 0.01f;
    return m;
}

}  // namespace ucr
