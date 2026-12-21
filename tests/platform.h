// What the tests use of the operating system, under one set of names.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

#ifdef _WIN32
#include <process.h>
inline int ucrProcessId()
{
    return _getpid();
}
inline void ucrSetEnv(const char* name, const char* value)
{
    _putenv_s(name, value);
}
#else
#include <unistd.h>
inline int ucrProcessId()
{
    return int(getpid());
}
inline void ucrSetEnv(const char* name, const char* value)
{
    setenv(name, value, 1);
}
#endif

// Where the tests run and what compiled them, for files they leave behind.
inline std::string ucrPlatformName()
{
#if defined(_WIN32)
    std::string os = "windows";
#elif defined(__APPLE__)
    std::string os = "macos";
#else
    std::string os = "linux";
#endif
#if defined(_M_ARM64) || defined(__aarch64__)
    os += "-arm64";
#else
    os += "-x64";
#endif
#if defined(_MSC_VER) && !defined(__clang__)
    return os + ", MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
    return os + ", clang " + std::to_string(__clang_major__);
#else
    return os + ", gcc " + std::to_string(__GNUC__);
#endif
}

// A path in the system's folder for temporary files, with forward slashes as USD writes them.
inline std::string ucrTempPath(const std::string& name)
{
    return (std::filesystem::temp_directory_path() / name).generic_string();
}
