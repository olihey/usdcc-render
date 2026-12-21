#include "output/denoiser.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <utility>
#include <vector>

namespace ucr {
namespace {

// The part of OIDN 2's C API used here, declared as oidn.h has it; the 2.x releases keep it.
using Object = void*;
constexpr int kFormatFloat3 = 3;
constexpr int kQualityBalanced = 5;
constexpr int kQualityHigh = 6;
constexpr int kDeviceTypeCpu = 1;
constexpr int kDeviceTypeMetal = 5;
constexpr int kStorageHost = 1;

struct Api
{
    Object (*newDevice)(int type);
    void (*commitDevice)(Object device);
    void (*releaseDevice)(Object device);
    int (*getDeviceInt)(Object device, const char* name);
    int (*getDeviceError)(Object device, const char** message);
    Object (*newBuffer)(Object device, size_t size);
    Object (*newBufferWithStorage)(Object device, size_t size, int storage);
    void (*releaseBuffer)(Object buffer);
    void* (*getBufferData)(Object buffer);
    void (*writeBuffer)(Object buffer, size_t offset, size_t size, const void* from);
    void (*readBuffer)(Object buffer, size_t offset, size_t size, void* to);
    Object (*newFilter)(Object device, const char* type);
    void (*releaseFilter)(Object filter);
    void (*setFilterImage)(Object filter, const char* name, Object buffer, int format, size_t width, size_t height,
                           size_t offset, size_t pixelStride, size_t rowStride);
    void (*setFilterBool)(Object filter, const char* name, bool value);
    void (*setFilterInt)(Object filter, const char* name, int value);
    void (*commitFilter)(Object filter);
    void (*executeFilter)(Object filter);
};

// A library by its path or name, and a function of it.
void* openLibrary(const std::string& path)
{
#ifdef _WIN32
    // With a path, the library's own folder is searched for what it needs: OIDN's core and devices.
    const std::filesystem::path file = std::filesystem::u8path(path);
    if (!file.has_parent_path())
        return LoadLibraryW(file.c_str());
    return LoadLibraryExW(std::filesystem::absolute(file).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
#else
    return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void* librarySymbol(void* library, const char* name)
{
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

template <class F>
bool load(void* library, const char* name, F* function)
{
    *function = reinterpret_cast<F>(librarySymbol(library, name));
    return *function != nullptr;
}

bool load(void* library, Api* api)
{
    return load(library, "oidnNewDevice", &api->newDevice) && load(library, "oidnCommitDevice", &api->commitDevice) &&
           load(library, "oidnReleaseDevice", &api->releaseDevice) &&
           load(library, "oidnGetDeviceInt", &api->getDeviceInt) &&
           load(library, "oidnGetDeviceError", &api->getDeviceError) &&
           load(library, "oidnNewBuffer", &api->newBuffer) &&
           load(library, "oidnNewBufferWithStorage", &api->newBufferWithStorage) &&
           load(library, "oidnReleaseBuffer", &api->releaseBuffer) &&
           load(library, "oidnGetBufferData", &api->getBufferData) &&
           load(library, "oidnWriteBuffer", &api->writeBuffer) && load(library, "oidnReadBuffer", &api->readBuffer) &&
           load(library, "oidnNewFilter", &api->newFilter) && load(library, "oidnReleaseFilter", &api->releaseFilter) &&
           load(library, "oidnSetFilterImage", &api->setFilterImage) &&
           load(library, "oidnSetFilterBool", &api->setFilterBool) &&
           load(library, "oidnSetFilterInt", &api->setFilterInt) &&
           load(library, "oidnCommitFilter", &api->commitFilter) &&
           load(library, "oidnExecuteFilter", &api->executeFilter);
}

class OidnDenoiser final : public Denoiser
{
public:
    OidnDenoiser(const Api& api, Object device) : _api(api), _device(device) {}
    ~OidnDenoiser() override
    {
        releaseBuffers();
        releaseImages();
        _api.releaseDevice(_device);
    }

    std::string description() const override
    {
        const int version = _api.getDeviceInt(_device, "version");
        return "Open Image Denoise " + std::to_string(version / 10000) + "." + std::to_string(version / 100 % 100) +
               "." + std::to_string(version % 100);
    }

    bool setGuides(int width, int height, const float* albedo, const float* normal, std::string* why) override
    {
        const size_t bytes = size_t(width) * size_t(height) * kPixel;
        if (width != _width || height != _height || !_color)
        {
            releaseBuffers();
            _width = width;
            _height = height;
            _color = newHostBuffer(bytes);
            _albedo = newHostBuffer(bytes);
            _normal = newHostBuffer(bytes);
            if (!_color || !_albedo || !_normal ||
                !makeFinalFilter(&_albedoFilter, "albedo", _albedo, false, why) ||
                !makeFinalFilter(&_normalFilter, "normal", _normal, false, why) ||
                !makeFinalFilter(&_colorFilter, "color", _color, true, why))
            {
                failed(why);
                releaseBuffers();
                return false;
            }
        }
        const size_t floats = size_t(width) * size_t(height) * 4;
        if (float* dst = static_cast<float*>(_api.getBufferData(_albedo)))
            std::copy(albedo, albedo + floats, dst);
        else
            _api.writeBuffer(_albedo, 0, bytes, albedo);
        if (float* dst = static_cast<float*>(_api.getBufferData(_normal)))
            std::copy(normal, normal + floats, dst);
        else
            _api.writeBuffer(_normal, 0, bytes, normal);
        // The guides are averages of the same samples: denoised first, they keep more detail.
        // Persistent committed filters avoid recompiling the network graph on every pass.
        _api.executeFilter(_albedoFilter);
        if (failed(why))
            return false;
        _api.executeFilter(_normalFilter);
        return !failed(why);
    }

    bool denoise(float* rgba, std::string* why) override
    {
        if (!_color || !_colorFilter)
            return false;
        const size_t pixels = size_t(_width) * size_t(_height);
        if (float* mapped = static_cast<float*>(_api.getBufferData(_color)))
        {
            std::copy(rgba, rgba + pixels * 4, mapped);
            _api.executeFilter(_colorFilter);
            if (failed(why))
                return false;
            for (size_t p = 0; p < pixels; ++p)
                for (size_t c = 0; c < 3; ++c)
                    rgba[p * 4 + c] = mapped[p * 4 + c];
            return true;
        }
        _api.writeBuffer(_color, 0, pixels * kPixel, rgba);
        _api.executeFilter(_colorFilter);
        if (failed(why))
            return false;
        std::vector<float> out(pixels * 4);
        _api.readBuffer(_color, 0, pixels * kPixel, out.data());
        for (size_t p = 0; p < pixels; ++p)
            for (size_t c = 0; c < 3; ++c)
                rgba[p * 4 + c] = out[p * 4 + c];
        return true;
    }

    bool images(int width, int height, Images* images, std::string* why) override
    {
        if (width != _images.width || height != _images.height)
        {
            releaseImages();
            const size_t bytes = size_t(width) * size_t(height) * kPixel;
            // The renderer writes the images and the viewport reads them while the denoiser runs.
            for (Object& buffer : _imageBuffers)
            {
                buffer = newHostBuffer(bytes);
                if (failed(why) || !buffer || !_api.getBufferData(buffer))
                {
                    if (why && why->empty())
                        *why = "no memory the CPU can write for the images";
                    releaseImages();
                    return false;
                }
            }
            _images.width = width;
            _images.height = height;
            _images.color = data(0);
            _images.albedo = data(1);
            _images.normal = data(2);
        }
        _images.output = data(kOutput + _next);
        *images = _images;
        return true;
    }

    void prepareImages(Care care) override
    {
        const int first = int(care) * kFilters;
        if (_filters[first + 2])
            return;
        const bool cleaned = care != Care::Quick;
        const int quality = care == Care::Finished ? kQualityHigh : kQualityBalanced;
        const auto make = [&](const char* name, int in, int out) {
            const Object filter = _api.newFilter(_device, "RT");
            if (!filter)
                return filter;
            const auto set = [&](const char* input, Object buffer) {
                _api.setFilterImage(filter, input, buffer, kFormatFloat3, size_t(_images.width),
                                    size_t(_images.height), 0, kPixel, kPixel * size_t(_images.width));
            };
            set(name, _imageBuffers[in]);
            set("output", _imageBuffers[out]);
            if (in == 0)
            {
                set("albedo", _imageBuffers[1]);
                set("normal", _imageBuffers[2]);
                _api.setFilterBool(filter, "hdr", true);
                _api.setFilterBool(filter, "cleanAux", cleaned);
            }
            _api.setFilterInt(filter, "quality", quality);
            _api.commitFilter(filter);
            return filter;
        };
        if (cleaned)
        {
            _filters[first] = make("albedo", 1, 1);
            _filters[first + 1] = make("normal", 2, 2);
        }
        _filters[first + 2] = make("color", 0, kOutput);
        _filters[first + 3] = make("color", 0, kOutput + 1);
    }

    bool denoiseImages(Care care, std::string* why) override
    {
        prepareImages(care);
        const int first = int(care) * kFilters;
        for (const Object filter : {_filters[first], _filters[first + 1], _filters[first + 2 + _next]})
            if (filter)
                _api.executeFilter(filter);
        return !failed(why);
    }

    const float* takeImage() override
    {
        const float* image = data(kOutput + _next);
        _next = 1 - _next;
        return image;
    }

private:
    static constexpr int kFilters = 4;  // of each Care: albedo, normal, colour to either output
    static constexpr int kOutput = 3;   // the first of two outputs: one is shown while the other is written

    // A buffer the CPU may write and read at any time. OIDN's CUDA, HIP and SYCL devices give
    // managed memory, which on Windows the CPU must not touch while the GPU works (another thread may
    // be rendering on it), so theirs are pinned memory of the host; the CPU's and Metal's buffers are
    // the host's already.
    Object newHostBuffer(size_t bytes) const
    {
        const int type = _api.getDeviceInt(_device, "type");
        return type == kDeviceTypeCpu || type == kDeviceTypeMetal ? _api.newBuffer(_device, bytes)
                                                                   : _api.newBufferWithStorage(_device, bytes, kStorageHost);
    }

    float* data(int buffer) const { return static_cast<float*>(_api.getBufferData(_imageBuffers[buffer])); }

    void releaseImages()
    {
        for (Object& filter : _filters)
            if (filter)
                _api.releaseFilter(std::exchange(filter, nullptr));
        for (Object& buffer : _imageBuffers)
            if (buffer)
                _api.releaseBuffer(std::exchange(buffer, nullptr));
        _images = {};
        _next = 0;
    }

    static constexpr size_t kPixel = 4 * sizeof(float);

    bool makeFinalFilter(Object* out, const char* name, Object image, bool isColor, std::string* why)
    {
        Object filter = _api.newFilter(_device, "RT");
        if (!filter)
        {
            failed(why);
            return false;
        }
        const auto set = [&](const char* input, Object buffer) {
            _api.setFilterImage(filter, input, buffer, kFormatFloat3, size_t(_width), size_t(_height), 0, kPixel,
                                kPixel * size_t(_width));
        };
        set(name, image);
        set("output", image);
        if (isColor)
        {
            set("albedo", _albedo);
            set("normal", _normal);
            _api.setFilterBool(filter, "hdr", true);
            _api.setFilterBool(filter, "cleanAux", true);
        }
        _api.setFilterInt(filter, "quality", kQualityHigh);
        _api.commitFilter(filter);
        if (failed(why))
        {
            _api.releaseFilter(filter);
            return false;
        }
        *out = filter;
        return true;
    }

    // True, with why, when the device has an error to tell of.
    bool failed(std::string* why)
    {
        const char* message = nullptr;
        if (_api.getDeviceError(_device, &message) == 0)
            return false;
        if (why)
            *why = message ? message : "unknown error";
        return true;
    }

    void releaseBuffers()
    {
        for (Object* filter : {&_albedoFilter, &_normalFilter, &_colorFilter})
            if (*filter)
                _api.releaseFilter(std::exchange(*filter, nullptr));
        for (Object* buffer : {&_color, &_albedo, &_normal})
            if (*buffer)
                _api.releaseBuffer(std::exchange(*buffer, nullptr));
    }

    Api _api;
    Object _device;
    Object _color = nullptr, _albedo = nullptr, _normal = nullptr;
    Object _albedoFilter = nullptr, _normalFilter = nullptr, _colorFilter = nullptr;
    int _width = 0, _height = 0;
    Images _images;
    Object _imageBuffers[5] = {};  // colour, albedo, normal, two outputs
    Object _filters[3 * kFilters] = {};  // kept, as to prepare one costs more than to run it
    int _next = 0;                 // the output written next
};

}  // namespace

std::unique_ptr<Denoiser> Denoiser::create(const std::string& directory, std::string* why)
{
#if defined(_WIN32)
    const std::string file = "OpenImageDenoise.dll";
#elif defined(__APPLE__)
    const std::string file = "libOpenImageDenoise.dylib";
#else
    const std::string file = "libOpenImageDenoise.so.2";
#endif
    std::vector<std::string> candidates;
    if (const char* named = std::getenv("UCR_OIDN_LIBRARY"))
        candidates.push_back(named);
    if (!directory.empty())
    {
        candidates.push_back(directory + "/" + file);
        candidates.push_back((std::filesystem::path(directory).parent_path() / "lib" / file).string());
        candidates.push_back((std::filesystem::path(directory).parent_path() / "bin" / file).string());
    }
#ifdef UCR_OIDN_LIBRARY_PATH
    candidates.push_back(UCR_OIDN_LIBRARY_PATH);
#endif
    candidates.push_back(file);
#ifdef __APPLE__
    // Common local installs when neither UCR_OIDN_LIBRARY nor a bundled copy beside hdUcr is present.
    candidates.push_back("/opt/homebrew/lib/" + file);
    candidates.push_back("/usr/local/lib/" + file);
    candidates.push_back("/Applications/Blender.app/Contents/Resources/lib/" + file);
#endif

    void* library = nullptr;
#ifdef _WIN32
    // One the process has loaded already (usdcc's Cycles pack ships its own in bin/): Windows binds
    // the libraries another one needs to those of the same name in the process, so ours would run
    // on that one's core, of another version.
    library = GetModuleHandleW(L"OpenImageDenoise.dll");
#endif
    for (const std::string& candidate : candidates)
        if (!library && !candidate.empty())
            library = openLibrary(candidate);
    Api api{};
    if (!library || !load(library, &api))
    {
        if (why)
            *why = library ? "this Open Image Denoise is not a 2.x release"
                           : "Open Image Denoise was not found (UCR_OIDN_LIBRARY names its library)";
        return nullptr;
    }
    // The library stays loaded: its devices keep threads of their own.
    Object device = api.newDevice(0);
    if (device)
        api.commitDevice(device);
    const char* message = nullptr;
    if (!device || api.getDeviceError(device, &message) != 0)
    {
        if (why)
            *why = std::string("Open Image Denoise: ") + (message ? message : "no device");
        if (device)
            api.releaseDevice(device);
        return nullptr;
    }
    return std::make_unique<OidnDenoiser>(api, device);
}

}  // namespace ucr
