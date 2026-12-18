// The CPU backend: the shared kernel headers compiled as C++, run over rows with TBB. It becomes
// the reference the GPU backends are tested against once it traces rays (milestone M7, with
// Embree); until then it fills the film with the dome colour.
#pragma once

#include "device/device.h"

#include <vector>

namespace ucr {

class CpuDevice final : public Device
{
public:
    Backend backend() const override { return Backend::Cpu; }
    std::string description() const override;

    void setScene(std::shared_ptr<const SceneDesc> scene) override { _scene = std::move(scene); }
    bool render(const FrameRequest& request) override;
    FilmView film() const override;

private:
    std::shared_ptr<const SceneDesc> _scene;
    int _width = 0;
    int _height = 0;
    std::vector<float> _color;
    std::vector<float> _depth;
    std::vector<int32_t> _primId;
    std::vector<int32_t> _ids;  // instanceId and elementId, all -1
};

}  // namespace ucr
