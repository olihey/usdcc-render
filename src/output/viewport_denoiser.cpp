#include "output/viewport_denoiser.h"

#include <utility>

namespace ucr {

ViewportDenoiser::ViewportDenoiser(std::string directory)
    : _directory(std::move(directory)), _thread([this] { run(); })
{
}

ViewportDenoiser::~ViewportDenoiser()
{
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _quit = true;
    }
    _changed.notify_all();
    _thread.join();
}

ViewportDenoiser::State ViewportDenoiser::state() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _state;
}

std::string ViewportDenoiser::why() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _why;
}

std::string ViewportDenoiser::description() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _description;
}

double ViewportDenoiser::milliseconds() const
{
    std::lock_guard<std::mutex> lock(_mutex);
    return _ms;
}

bool ViewportDenoiser::idle(std::chrono::milliseconds wait)
{
    std::unique_lock<std::mutex> lock(_mutex);
    const auto settled = [this] { return _state != State::Starting && !_busy; };
    return wait.count() > 0 ? _changed.wait_for(lock, wait, settled) : settled();
}

void ViewportDenoiser::fail(const std::string& why)
{
    std::lock_guard<std::mutex> lock(_mutex);
    _state = State::Failed;
    _why = why;
}

const Denoiser::Images* ViewportDenoiser::begin(int width, int height)
{
    std::string why;
    const Denoiser::Images before = _images;
    if (!_denoiser->images(width, height, &_images, &why))
    {
        fail(why);
        return nullptr;
    }
    if (_images.width != before.width || _images.height != before.height)
        _shown = nullptr;  // it was in the memory of the old size
    return &_images;
}

void ViewportDenoiser::submit(uint64_t image, Denoiser::Care care)
{
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _image = image;
        _care = care;
        _busy = true;
        _fresh = false;
    }
    _changed.notify_all();
}

const float* ViewportDenoiser::take(uint64_t image)
{
    std::lock_guard<std::mutex> lock(_mutex);
    if (!_busy && _fresh)
    {
        _shown = _denoiser->takeImage();
        _shownImage = _done;
        _fresh = false;
    }
    return _shownImage == image ? _shown : nullptr;
}

void ViewportDenoiser::run()
{
    std::string why;
    std::unique_ptr<Denoiser> denoiser = Denoiser::create(_directory, &why);
    std::unique_lock<std::mutex> lock(_mutex);
    _state = denoiser ? State::Ready : State::Failed;
    _why = why;
    if (denoiser)
        _description = denoiser->description();
    _denoiser = std::move(denoiser);
    _changed.notify_all();
    while (_denoiser)
    {
        _changed.wait(lock, [this] { return _quit || _busy; });
        if (_quit)
            break;
        const Denoiser::Care care = _care;
        lock.unlock();
        _denoiser->prepareImages(care);
        const auto start = std::chrono::steady_clock::now();
        const bool ok = _denoiser->denoiseImages(care, &why);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        lock.lock();
        _busy = false;
        _ms = ms;
        if (ok)
        {
            _fresh = true;
            _done = _image;
        }
        else
        {
            _state = State::Failed;
            _why = why;
        }
        _changed.notify_all();
    }
}

}  // namespace ucr
