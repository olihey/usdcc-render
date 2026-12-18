// The CPU backend: the shared kernel headers compiled as C++, run over rows with TBB. It is the
// reference the GPU backends are tested against.
#pragma once

#include "device/device.h"

#include <vector>

namespace ucr {

class CpuDevice final : public Device
{
public:
    Backend backend() const override { return Backend::Cpu; }
    std::string description() const override;

    bool render(const FrameRequest& request) override;
    FilmView film() const override;

private:
    int _width = 0;
    int _height = 0;
    std::vector<float> _color;
    std::vector<float> _depth;
    std::vector<int32_t> _primId;
};

}  // namespace ucr
