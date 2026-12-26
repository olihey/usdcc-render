#include "hydra/rendererPlugin.h"

#include "hydra/renderDelegate.h"

#include <pxr/imaging/hd/rendererPluginRegistry.h>

#include <string>

#if UCR_CPU_AVX2 && defined(_MSC_VER)
#include <intrin.h>
#endif

PXR_NAMESPACE_OPEN_SCOPE

#if UCR_CPU_AVX2
namespace {

// Whether the CPU has AVX2 and the system keeps its registers.
bool HasAvx2()
{
#if defined(_MSC_VER)
    int leaf[4];
    __cpuid(leaf, 0);
    if (leaf[0] < 7)
        return false;
    __cpuid(leaf, 1);
    const int needed = (1 << 27) | (1 << 28);  // OSXSAVE, AVX
    if ((leaf[2] & needed) != needed || (_xgetbv(0) & 6) != 6)
        return false;
    __cpuidex(leaf, 7, 0);
    return (leaf[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

}  // namespace
#endif

TF_REGISTRY_FUNCTION(TfType)
{
    HdRendererPluginRegistry::Define<HdUcrRendererPlugin>();
}

HdRenderDelegate* HdUcrRendererPlugin::CreateRenderDelegate()
{
    return new HdUcrRenderDelegate();
}

HdRenderDelegate* HdUcrRendererPlugin::CreateRenderDelegate(HdRenderSettingsMap const& settingsMap)
{
    return new HdUcrRenderDelegate(settingsMap);
}

void HdUcrRendererPlugin::DeleteRenderDelegate(HdRenderDelegate* renderDelegate)
{
    delete renderDelegate;
}

bool HdUcrRendererPlugin::IsSupported(HdRendererCreateArgsSchema const&,
                                      [[maybe_unused]] std::string* reasonWhyNot) const
{
#if UCR_CPU_AVX2
    if (!HasAvx2())
    {
        if (reasonWhyNot)
            *reasonWhyNot = "this build of usdcc Render needs a CPU with AVX2 (UCR_CPU_AVX2)";
        return false;
    }
#endif
    return true;
}

PXR_NAMESPACE_CLOSE_SCOPE
