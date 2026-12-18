#include "device/cpu/cpu_device.h"

#include "kernel/film/film_fill.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <thread>

namespace ucr {

std::string CpuDevice::description() const
{
    return "CPU, " + std::to_string(std::thread::hardware_concurrency()) + " threads";
}

bool CpuDevice::render(const FrameRequest& request)
{
    if (request.width <= 0 || request.height <= 0)
        return false;

    if (request.width != _width || request.height != _height)
    {
        _width = request.width;
        _height = request.height;
        const size_t pixels = size_t(_width) * size_t(_height);
        _color.assign(pixels * 4, 0.0f);
        _depth.assign(pixels, UCR_FILM_CLEAR_DEPTH);
        _primId.assign(pixels, UCR_FILM_CLEAR_ID);
        _ids.assign(pixels, UCR_FILM_CLEAR_ID);
    }

    UcrFilmFillParams params{};
    // Until the CPU backend traces (M7), every pixel is a camera ray that misses.
    const bool domeSeen = _scene && request.domeVisibleToCamera && !_scene->domeIsDefault;
    for (int c = 0; c < 3; ++c)
        params.color[c] = domeSeen ? _scene->domeRadiance[c] : 0.0f;
    params.color[3] = domeSeen ? 1.0f : 0.0f;
    params.width = uint32_t(_width);
    params.height = uint32_t(_height);

    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, params.height),
                      [&](const tbb::blocked_range<uint32_t>& rows) {
                          for (uint32_t y = rows.begin(); y != rows.end(); ++y)
                              for (uint32_t x = 0; x < params.width; ++x)
                                  ucr_film_fill_pixel(params, x, y, _color.data(), _depth.data(),
                                                      _primId.data());
                      });
    return true;
}

FilmView CpuDevice::film() const
{
    FilmView view;
    view.width = _width;
    view.height = _height;
    view.color = _color.data();
    view.depth = _depth.data();
    view.primId = _primId.data();
    view.instanceId = _ids.data();
    view.elementId = _ids.data();
    return view;
}

}  // namespace ucr
