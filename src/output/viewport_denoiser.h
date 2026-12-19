// Denoises an image while it still converges (docs/ARCHITECTURE.md §11.5): on a thread of its own,
// one image at a time, so that no frame waits for it. Its denoiser is made there too, as loading one
// takes longer than a frame.
#pragma once

#include "output/denoiser.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace ucr {

class ViewportDenoiser
{
public:
    enum class State
    {
        Starting,
        Ready,
        Failed,  // why() says what is wrong; it stays so
    };

    // directory as for Denoiser::create().
    explicit ViewportDenoiser(std::string directory);
    // Waits for the image being denoised.
    ~ViewportDenoiser();

    State state() const;
    std::string why() const;
    // What denoises, once Ready.
    std::string description() const;

    // Whether the next image can be handed over, waiting up to so long for it.
    bool idle(std::chrono::milliseconds wait = std::chrono::milliseconds(0));

    // Where the next image goes, four floats a pixel each; only while idle and Ready. Null when there is
    // no memory for it (and then Failed).
    const Denoiser::Images* begin(int width, int height);
    // Denoises it; image is the caller's name for it.
    void submit(uint64_t image, Denoiser::Care care);

    // The last image that came out of submit(), until the one after it has been taken: RGBA. Null
    // when it was another than the one asked for.
    const float* take(uint64_t image);
    // How long that one took.
    double milliseconds() const;

private:
    void run();
    void fail(const std::string& why);

    mutable std::mutex _mutex;
    std::condition_variable _changed;
    std::string _directory;
    std::string _why;
    std::string _description;
    State _state = State::Starting;
    bool _busy = false, _quit = false;
    Denoiser::Care _care = Denoiser::Care::Quick;
    bool _fresh = false;  // an image nobody took yet
    uint64_t _image = 0, _done = 0;
    double _ms = 0.0;
    std::unique_ptr<Denoiser> _denoiser;  // the worker's while _busy, the caller's otherwise
    Denoiser::Images _images;
    const float* _shown = nullptr;
    uint64_t _shownImage = 0;
    std::thread _thread;
};

}  // namespace ucr
