// An AOV buffer in host memory. M1 replaces the color buffer's storage with a Metal texture
// handed to Hydra through GetResource() (docs/ARCHITECTURE.md §2, item 6).
#pragma once

#include <pxr/pxr.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/imaging/hd/renderBuffer.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

class HdUcrRenderBuffer final : public HdRenderBuffer
{
public:
    explicit HdUcrRenderBuffer(SdfPath const& id);
    ~HdUcrRenderBuffer() override;

    bool Allocate(GfVec3i const& dimensions, HdFormat format, bool multiSampled) override;

    unsigned int GetWidth() const override { return _width; }
    unsigned int GetHeight() const override { return _height; }
    unsigned int GetDepth() const override { return 1; }
    HdFormat GetFormat() const override { return _format; }
    bool IsMultiSampled() const override { return _multiSampled; }

    void* Map() override;
    void Unmap() override;
    bool IsMapped() const override { return _mappers.load() > 0; }

    void Resolve() override { _WritePending(); }
    bool IsConverged() const override { return _converged.load(); }
    void SetConverged(bool converged) { _converged.store(converged); }

    // Writes a region's pixels of components floats each, converted to the buffer's format.
    // Missing channels become 0, or 1 for alpha. The region (rows as the buffer's, from the
    // bottom) must lie inside the buffer; the pixels around it stay. With a block above 1 the
    // source is an image of the region's size over block, rounded up, and each of its pixels fills
    // a block of that many pixels across and high.
    // behind: an image of the region's size, premultiplied RGBA, that shows where a source of four
    // components has an alpha below 1 (a camera's back plates).
    void WriteFloats(const float* source, GfRect2i const& region, int components, int block = 1,
                     const float* behind = nullptr);
    void WriteInts(const int32_t* source, GfRect2i const& region, int block = 1);
    // Fills every pixel with a Hydra clear value (float, int, GfVec3f or GfVec4f).
    void Fill(VtValue const& value);

    // Leaves write() for when the buffer is read: most frames on the way to a finished image
    // never are. A later one, or an empty one, replaces it; what it reads has to be there until
    // then.
    void SetPending(std::function<void()> write);

private:
    void _Deallocate() override;
    void _WritePending();
    bool _Contains(GfRect2i const& region) const;

    unsigned int _width = 0;
    unsigned int _height = 0;
    HdFormat _format = HdFormatInvalid;
    bool _multiSampled = false;
    std::vector<uint8_t> _data;
    std::mutex _pendingMutex;
    std::function<void()> _pending;
    std::atomic<int> _mappers{0};
    std::atomic<bool> _converged{false};
};

PXR_NAMESPACE_CLOSE_SCOPE
