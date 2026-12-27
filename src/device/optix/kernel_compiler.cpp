#include "device/optix/kernel_compiler.h"

#include <nvrtc.h>
#include <optix.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ucr::optix {
namespace {

namespace fs = std::filesystem;

// In the sources' folder: the kernels, NVRTC's options as the build had them, one a line, and where
// the machine that built them has OptiX's headers, the toolkit's and NVRTC (optix=, cuda=, nvrtc=),
// which is not installed with them.
constexpr const char* kSource = "device/optix/kernels.cu";
constexpr const char* kOptionsFile = "nvrtc_options.txt";
constexpr const char* kLocalFile = "nvrtc_local.txt";
// What kernels.cu includes for a scene's materials (material_programs.h): given to NVRTC, no file.
constexpr const char* kPrograms = "device/optix/scene_programs.h";
constexpr const char* kNvrtcFolder = "nvrtc";  // beside kernels/, where an install has NVRTC
// As many compiled kernels are kept, the ones last used.
constexpr size_t kKept = 64;

std::string environment(const char* name)
{
    const char* value = std::getenv(name);
    return value ? value : "";
}

bool readFile(const fs::path& path, std::vector<char>* bytes)
{
    std::ifstream file(path, std::ios::binary);
    bytes->assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return file.good() || file.eof();
}

std::vector<std::string> readLines(const fs::path& path)
{
    std::vector<std::string> lines;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);)
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
            line.pop_back();
        if (!line.empty())
            lines.push_back(line);
    }
    return lines;
}

// OPTIX_VERSION of the optix.h in a folder, 0 without one.
int optixVersion(const std::string& folder)
{
    if (folder.empty())
        return 0;
    for (const std::string& line : readLines(fs::path(folder) / "optix.h"))
    {
        int version = 0;
        if (std::sscanf(line.c_str(), "#define OPTIX_VERSION %d", &version) == 1)
            return version;
    }
    return 0;
}

// The NVRTC in a folder, the newest where there are several.
std::string nvrtcIn(const std::string& folder)
{
    std::string found;
    std::error_code error;
    if (folder.empty())
        return found;
    for (const fs::directory_entry& entry : fs::directory_iterator(folder, error))
    {
        const std::string name = entry.path().filename().string();
#ifdef _WIN32
        // nvrtc64_120_0.dll; the .alt.dll beside it is the same compiler with another C++ runtime.
        const bool is = name.rfind("nvrtc64_", 0) == 0 && entry.path().extension() == ".dll" &&
                        name.find(".alt.") == std::string::npos;
#else
        const bool is = name.rfind("libnvrtc.so", 0) == 0;
#endif
        if (is && entry.path().string() > found)
            found = entry.path().string();
    }
    return found;
}

std::string cacheFolder()
{
    std::string folder = environment("UCR_KERNEL_CACHE");
    if (!folder.empty())
        return folder;
#ifdef _WIN32
    folder = environment("LOCALAPPDATA");
#else
    folder = environment("XDG_CACHE_HOME");
    if (folder.empty() && !environment("HOME").empty())
        folder = environment("HOME") + "/.cache";
#endif
    return folder.empty() ? folder : folder + "/usdcc-render/kernels";
}

uint64_t hash(uint64_t h, const void* data, size_t size)
{
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i)
        h = (h ^ bytes[i]) * 0x100000001b3ull;  // FNV-1a
    return h;
}

uint64_t hash(uint64_t h, const std::string& text)
{
    return hash(h, text.c_str(), text.size() + 1);
}

// NVRTC, loaded when the first kernels are compiled and kept: it comes with the CUDA toolkit, not
// with the driver, and most machines that render have none.
struct Nvrtc
{
    decltype(&nvrtcGetErrorString) getErrorString = nullptr;
    decltype(&nvrtcCreateProgram) createProgram = nullptr;
    decltype(&nvrtcDestroyProgram) destroyProgram = nullptr;
    decltype(&nvrtcCompileProgram) compileProgram = nullptr;
    decltype(&nvrtcGetProgramLogSize) getProgramLogSize = nullptr;
    decltype(&nvrtcGetProgramLog) getProgramLog = nullptr;
    decltype(&nvrtcGetPTXSize) getPTXSize = nullptr;
    decltype(&nvrtcGetPTX) getPTX = nullptr;
    std::string why;
};

Nvrtc loadNvrtc(const std::string& library)
{
    Nvrtc api;
    const fs::path folder = fs::path(library).parent_path();
    // NVRTC loads its builtins by name, which is looked for on the library path and not beside
    // NVRTC; loaded from there first, they are found (cmake/nvrtc_compile.py).
    std::error_code error;
    for (const fs::directory_entry& entry : fs::directory_iterator(folder, error))
    {
        const std::string name = entry.path().filename().string();
#ifdef _WIN32
        if (name.rfind("nvrtc-builtins64_", 0) == 0 && entry.path().extension() == ".dll" &&
            name.find(".alt.") == std::string::npos)
            LoadLibraryW(entry.path().c_str());
#else
        if (name.rfind("libnvrtc-builtins.so.", 0) == 0)
            dlopen(entry.path().c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }
#ifdef _WIN32
    const HMODULE module = LoadLibraryW(fs::path(library).c_str());
    const auto find = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(module, name)); };
#else
    void* const module = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    const auto find = [&](const char* name) { return dlsym(module, name); };
#endif
    if (!module)
    {
        api.why = "NVRTC (" + library + ") does not load";
        return api;
    }
#define UCR_NVRTC_FIND(member, name)                                \
    api.member = reinterpret_cast<decltype(api.member)>(find(#name)); \
    if (!api.member)                                                \
        api.why = "NVRTC (" + library + ") has no " #name;
    UCR_NVRTC_FIND(getErrorString, nvrtcGetErrorString)
    UCR_NVRTC_FIND(createProgram, nvrtcCreateProgram)
    UCR_NVRTC_FIND(destroyProgram, nvrtcDestroyProgram)
    UCR_NVRTC_FIND(compileProgram, nvrtcCompileProgram)
    UCR_NVRTC_FIND(getProgramLogSize, nvrtcGetProgramLogSize)
    UCR_NVRTC_FIND(getProgramLog, nvrtcGetProgramLog)
    UCR_NVRTC_FIND(getPTXSize, nvrtcGetPTXSize)
    UCR_NVRTC_FIND(getPTX, nvrtcGetPTX)
#undef UCR_NVRTC_FIND
    return api;
}

// The first library asked for is the process's: every device has the same.
const Nvrtc* nvrtc(const std::string& library, std::string* why)
{
    static std::mutex mutex;
    static std::unique_ptr<Nvrtc> api;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!api)
        api = std::make_unique<Nvrtc>(loadNvrtc(library));
    if (api->why.empty())
        return api.get();
    *why = api->why;
    return nullptr;
}

// Removes all but the kernels last used from the cache.
void prune(const fs::path& folder)
{
    std::error_code error;
    std::vector<std::pair<fs::file_time_type, fs::path>> kept;
    for (const fs::directory_entry& entry : fs::directory_iterator(folder, error))
        if (entry.path().extension() == ".ptx")
            kept.emplace_back(entry.last_write_time(error), entry.path());
    if (kept.size() <= kKept)
        return;
    std::sort(kept.begin(), kept.end());
    for (size_t i = 0; i + kKept < kept.size(); ++i)
        fs::remove(kept[i].second, error);
}

}  // namespace

bool KernelCompiler::find(const std::string& kernelDirectory, std::string* why)
{
    const fs::path sources = fs::path(kernelDirectory) / "kernels";
    std::error_code error;
    if (!fs::is_regular_file(sources / kSource, error))
    {
        *why = "the kernels' sources are not in " + sources.string();
        return false;
    }
    _sources = sources.string();
    _options = readLines(sources / kOptionsFile);
    if (_options.empty())
    {
        *why = std::string("the kernels' sources have no ") + kOptionsFile;
        return false;
    }
    std::map<std::string, std::string> local;
    for (const std::string& line : readLines(sources / kLocalFile))
        if (const size_t equals = line.find('='); equals != std::string::npos)
            local[line.substr(0, equals)] = line.substr(equals + 1);
    const auto under = [](const std::string& root, const char* folder) {
        return root.empty() ? root : root + "/" + folder;
    };

    // What the kernels for every scene were built with first, then what the machine says it has.
    for (const std::string& folder :
         {local["optix"], under(environment("UCR_OPTIX_ROOT"), "include"), under(environment("OPTIX_ROOT"), "include")})
        if (_optix.empty() && optixVersion(folder) == OPTIX_VERSION)
            _optix = folder;
    if (_optix.empty())
    {
        *why = "the headers of OptiX " + std::to_string(OPTIX_VERSION / 10000) + "." +
               std::to_string(OPTIX_VERSION / 100 % 100) + " are not on this machine (OPTIX_ROOT)";
        return false;
    }
    // NVRTC: the one named, the one installed with the plugin, then a CUDA toolkit's.
    const std::string toolkit = environment("CUDA_PATH");
    for (const std::string& library :
         {local["nvrtc"], environment("UCR_NVRTC_LIBRARY"), nvrtcIn(kernelDirectory + "/" + kNvrtcFolder),
          nvrtcIn(under(toolkit, "bin")), nvrtcIn(under(toolkit, "bin/x64")), nvrtcIn(under(toolkit, "lib64")),
          nvrtcIn("/usr/local/cuda/lib64")})
        if (_library.empty() && !library.empty() && fs::is_regular_file(library, error))
            _library = library;
    if (_library.empty())
    {
        *why = "NVRTC is not with the plugin nor on this machine (CUDA_PATH, UCR_NVRTC_LIBRARY)";
        return false;
    }
    _cache = cacheFolder();
    return true;
}

bool KernelCompiler::compile(uint64_t features, uint64_t kinds, bool called, const std::string& programs, bool reorder,
                             std::vector<char>* ptx, bool* cached, std::string* why)
{
    const fs::path sources(_sources);
    std::error_code error;
    if (_key.empty())
    {
        // Everything the PTX depends on that can change: the sources and options, the compiler, and
        // the OptiX the headers are of.
        std::vector<std::string> files;
        for (const fs::directory_entry& entry : fs::recursive_directory_iterator(sources, error))
            if (entry.is_regular_file(error) && entry.path().filename() != kLocalFile)
                files.push_back(fs::relative(entry.path(), sources, error).generic_string());
        std::sort(files.begin(), files.end());
        uint64_t h = 0xcbf29ce484222325ull;
        std::vector<char> bytes;
        for (const std::string& file : files)
        {
            readFile(sources / file, &bytes);
            h = hash(hash(h, file), bytes.data(), bytes.size());
        }
        h = hash(h, fs::path(_library).filename().string());
        h = hash(h, std::to_string(fs::file_size(_library, error)));
        h = hash(h, std::to_string(OPTIX_VERSION));
        char key[17];
        std::snprintf(key, sizeof(key), "%016llx", static_cast<unsigned long long>(h));
        _key = key;
    }
    char name[96];
    char materials[24] = "";
    if (!programs.empty())
        std::snprintf(materials, sizeof(materials), "_%016llx",
                      static_cast<unsigned long long>(hash(0xcbf29ce484222325ull, programs)));
    std::snprintf(name, sizeof(name), "%s_%09llx_%llx%s%s%s.ptx", _key.c_str(),
                  static_cast<unsigned long long>(features),
                  static_cast<unsigned long long>(kinds), called ? "" : "_inlined", materials, reorder ? "_reorder" : "");
    const fs::path kept = _cache.empty() ? fs::path() : fs::path(_cache) / name;
    if (!kept.empty() && readFile(kept, ptx) && !ptx->empty())
    {
        *cached = true;
        fs::last_write_time(kept, fs::file_time_type::clock::now(), error);
        return true;
    }
    *cached = false;

    const Nvrtc* api = nvrtc(_library, why);
    if (!api)
        return false;
    std::vector<char> text;
    if (!readFile(sources / kSource, &text) || text.empty())
    {
        *why = "the kernels' sources are not in " + _sources;
        return false;
    }
    text.push_back('\0');
    std::vector<std::string> options = _options;
    char define[48];
    std::snprintf(define, sizeof(define), "-DUCR_OPTIX_FEATURES=0x%llxull",
                  static_cast<unsigned long long>(features));
    options.push_back(define);
    int count = 0;
    for (uint64_t k = kinds; k != 0; k >>= 8)
    {
        std::snprintf(define, sizeof(define), "-DUCR_BSDF_KIND_%d=0x%xu", count++, uint32_t(k) & 0x7fu);
        options.push_back(define);
    }
    if (count > 0)
    {
        options.push_back("-DUCR_BSDF_KINDS=" + std::to_string(count));
        options.push_back(called ? "-DUCR_CLOSURES_CALLED=1" : "-DUCR_CLOSURES_CALLED=0");
    }
    if (!programs.empty())
        options.push_back("-DUCR_SCENE_PROGRAMS");  // the materials' own code (material_programs.h)
    options.push_back("-DUCR_CUDA_FORCE_INLINE");
    options.push_back("-DUCR_CUDA_CALLS");  // but the functions that are better called (kernel/compat/cuda.h)
    if (reorder)
        options.push_back("-DUCR_OPTIX_REORDER");  // threads are reordered after a trace (kernels.cu)
    // The stand-ins for the standard headers first, then the sources, then OptiX and CUDA
    // (cmake/UcrCuda.cmake).
    for (const std::string& folder : {(sources / "kernel/compat/cuda_std").string(), _sources, _optix})
        options.push_back("-I" + folder);
    std::vector<const char*> arguments;
    for (const std::string& option : options)
        arguments.push_back(option.c_str());

    nvrtcProgram program = nullptr;
    const char* const header = programs.c_str();
    const char* const headerName = kPrograms;
    nvrtcResult result = programs.empty() ? api->createProgram(&program, text.data(), kSource, 0, nullptr, nullptr)
                                          : api->createProgram(&program, text.data(), kSource, 1, &header, &headerName);
    if (result != NVRTC_SUCCESS)
    {
        *why = std::string("nvrtcCreateProgram: ") + api->getErrorString(result);
        return false;
    }
    result = api->compileProgram(program, int(arguments.size()), arguments.data());
    size_t size = 0;
    if (result != NVRTC_SUCCESS)
    {
        std::string log;
        if (api->getProgramLogSize(program, &size) == NVRTC_SUCCESS && size > 1)
        {
            log.resize(size);
            api->getProgramLog(program, log.data());
            log.resize(std::min({log.find('\0'), log.size(), size_t(2000)}));
        }
        *why = std::string("NVRTC: ") + api->getErrorString(result) + (log.empty() ? "" : "\n" + log);
        api->destroyProgram(&program);
        return false;
    }
    // With the zero that ends it, as the kernels built with the plugin have it.
    const bool got = api->getPTXSize(program, &size) == NVRTC_SUCCESS && size > 1;
    if (got)
    {
        ptx->resize(size);
        api->getPTX(program, ptx->data());
    }
    api->destroyProgram(&program);
    if (!got)
    {
        *why = "NVRTC made no PTX";
        return false;
    }

    if (!kept.empty())
    {
        // Whole or not at all: another process may be writing or reading the same kernels.
        fs::create_directories(kept.parent_path(), error);
        fs::path partial = kept;
        partial += "." + std::to_string(std::random_device{}()) + ".tmp";
        std::ofstream file(partial, std::ios::binary);
        file.write(ptx->data(), std::streamsize(ptx->size()));
        file.close();
        if (file.good())
            fs::rename(partial, kept, error);
        if (!file.good() || error)
            fs::remove(partial, error);
        prune(kept.parent_path());
    }
    return true;
}

}  // namespace ucr::optix
