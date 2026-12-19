#include "hydra/renderBuffer.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/work/loops.h>

#include <algorithm>
#include <cmath>
#include <cstring>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

void StoreComponent(uint8_t* dst, HdFormat componentFormat, float value)
{
    switch (componentFormat)
    {
    case HdFormatFloat32:
        std::memcpy(dst, &value, sizeof(float));
        break;
    case HdFormatFloat16:
    {
        const GfHalf half(value);
        std::memcpy(dst, &half, sizeof(GfHalf));
        break;
    }
    case HdFormatUNorm8:
        *dst = uint8_t(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        break;
    case HdFormatSNorm8:
        *reinterpret_cast<int8_t*>(dst) = int8_t(std::lround(std::clamp(value, -1.0f, 1.0f) * 127.0f));
        break;
    case HdFormatInt32:
    {
        const int32_t i = int32_t(value);
        std::memcpy(dst, &i, sizeof(int32_t));
        break;
    }
    default:
        break;
    }
}

}  // namespace

HdUcrRenderBuffer::HdUcrRenderBuffer(SdfPath const& id)
    : HdRenderBuffer(id)
{
}

HdUcrRenderBuffer::~HdUcrRenderBuffer() = default;

bool HdUcrRenderBuffer::Allocate(GfVec3i const& dimensions, HdFormat format, bool multiSampled)
{
    _Deallocate();
    if (dimensions[2] != 1)
    {
        TF_WARN("usdcc Render: render buffer %s asks for depth %d; only 2D buffers are supported",
                GetId().GetText(), dimensions[2]);
        return false;
    }
    _width = unsigned(std::max(dimensions[0], 0));
    _height = unsigned(std::max(dimensions[1], 0));
    _format = format;
    _multiSampled = multiSampled;
    _data.assign(size_t(_width) * _height * HdDataSizeOfFormat(format), 0);
    return true;
}

void HdUcrRenderBuffer::SetPending(std::function<void()> write)
{
    std::lock_guard<std::mutex> lock(_pendingMutex);
    _pending = std::move(write);
}

void HdUcrRenderBuffer::_WritePending()
{
    std::lock_guard<std::mutex> lock(_pendingMutex);
    if (_pending)
        _pending();
    _pending = nullptr;
}

void HdUcrRenderBuffer::_Deallocate()
{
    SetPending(nullptr);
    _width = 0;
    _height = 0;
    _format = HdFormatInvalid;
    _multiSampled = false;
    _data.clear();
    _data.shrink_to_fit();
    _converged.store(false);
}

void* HdUcrRenderBuffer::Map()
{
    _WritePending();
    ++_mappers;
    return _data.data();
}

void HdUcrRenderBuffer::Unmap()
{
    --_mappers;
}

bool HdUcrRenderBuffer::_Contains(GfRect2i const& region) const
{
    return !region.IsEmpty() && region.GetMinX() >= 0 && region.GetMinY() >= 0 &&
           region.GetMaxX() < int(_width) && region.GetMaxY() < int(_height);
}

void HdUcrRenderBuffer::WriteFloats(const float* source, GfRect2i const& region, int components)
{
    if (!source || !_Contains(region))
        return;
    const HdFormat componentFormat = HdGetComponentFormat(_format);
    const size_t componentCount = HdGetComponentCount(_format);
    const size_t componentSize = HdDataSizeOfFormat(componentFormat);
    const size_t pixelSize = componentCount * componentSize;
    const size_t width = size_t(region.GetWidth());

    // By rows, on all cores: this runs every frame.
    WorkParallelForN(size_t(region.GetHeight()), [&](size_t begin, size_t end) {
        for (size_t row = begin; row < end; ++row)
        {
            const float* from = source + row * width * size_t(components);
            uint8_t* to = _data.data() +
                          ((size_t(region.GetMinY()) + row) * _width + size_t(region.GetMinX())) * pixelSize;
            if (componentFormat == HdFormatFloat32 && componentCount == size_t(components))
            {
                std::memcpy(to, from, width * pixelSize);
                continue;
            }
            for (size_t x = 0; x < width; ++x, from += components, to += pixelSize)
                for (size_t c = 0; c < componentCount; ++c)
                {
                    const float value = c < size_t(components) ? from[c] : (c == 3 ? 1.0f : 0.0f);
                    StoreComponent(to + c * componentSize, componentFormat, value);
                }
        }
    });
}

void HdUcrRenderBuffer::WriteInts(const int32_t* source, GfRect2i const& region)
{
    if (!source || !_Contains(region))
        return;
    if (HdGetComponentFormat(_format) != HdFormatInt32)
    {
        TF_WARN("usdcc Render: id buffer %s is not Int32", GetId().GetText());
        return;
    }
    const size_t componentCount = HdGetComponentCount(_format);
    const size_t width = size_t(region.GetWidth());
    for (size_t row = 0; row < size_t(region.GetHeight()); ++row)
    {
        int32_t* to = reinterpret_cast<int32_t*>(_data.data()) +
                      ((size_t(region.GetMinY()) + row) * _width + size_t(region.GetMinX())) * componentCount;
        for (size_t x = 0; x < width; ++x)
            for (size_t c = 0; c < componentCount; ++c)
                to[x * componentCount + c] = c == 0 ? source[row * width + x] : 0;
    }
}

void HdUcrRenderBuffer::Fill(VtValue const& value)
{
    float components[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (value.IsHolding<float>())
        components[0] = value.UncheckedGet<float>();
    else if (value.IsHolding<double>())
        components[0] = float(value.UncheckedGet<double>());
    else if (value.IsHolding<int>())
        components[0] = float(value.UncheckedGet<int>());
    else if (value.IsHolding<GfVec3f>())
    {
        const GfVec3f v = value.UncheckedGet<GfVec3f>();
        components[0] = v[0];
        components[1] = v[1];
        components[2] = v[2];
    }
    else if (value.IsHolding<GfVec4f>())
    {
        const GfVec4f v = value.UncheckedGet<GfVec4f>();
        for (int c = 0; c < 4; ++c)
            components[c] = v[c];
    }

    const HdFormat componentFormat = HdGetComponentFormat(_format);
    const size_t componentCount = HdGetComponentCount(_format);
    const size_t componentSize = HdDataSizeOfFormat(componentFormat);
    const size_t pixelSize = componentCount * componentSize;
    if (pixelSize == 0 || _data.empty())
        return;

    // One pixel is converted, then copied to the rest.
    std::vector<uint8_t> pixel(pixelSize);
    for (size_t c = 0; c < componentCount && c < 4; ++c)
        StoreComponent(pixel.data() + c * componentSize, componentFormat, components[c]);
    for (size_t offset = 0; offset < _data.size(); offset += pixelSize)
        std::memcpy(_data.data() + offset, pixel.data(), pixelSize);
}

PXR_NAMESPACE_CLOSE_SCOPE
