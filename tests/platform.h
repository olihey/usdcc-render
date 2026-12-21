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

// A path in the system's folder for temporary files, with forward slashes as USD writes them.
inline std::string ucrTempPath(const std::string& name)
{
    return (std::filesystem::temp_directory_path() / name).generic_string();
}
