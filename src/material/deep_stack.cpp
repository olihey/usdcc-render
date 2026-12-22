#include "material/deep_stack.h"

#ifdef _WIN32
#include <windows.h>

#include <exception>
#elif defined(__linux__)
#include <pthread.h>

#include <exception>
#endif

namespace ucr {

#if defined(_WIN32) || defined(__linux__)
namespace {

// Address space only: pages are committed as the stack grows.
constexpr size_t kStackBytes = size_t(64) << 20;

struct Call
{
    const std::function<bool()>* work;
    bool result = false;
    std::exception_ptr thrown;
};

void runCall(Call* call)
{
    try
    {
        call->result = (*call->work)();
    }
    catch (...)
    {
        call->thrown = std::current_exception();
    }
}

#ifdef _WIN32
DWORD WINAPI run(void* argument)
{
    runCall(static_cast<Call*>(argument));
    return 0;
}

// Runs the call on a thread of its own and waits for it; false if there is no thread to be had.
bool runOnThread(Call* call)
{
    const HANDLE thread = CreateThread(nullptr, kStackBytes, run, call, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (!thread)
        return false;
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return true;
}
#else
void* run(void* argument)
{
    runCall(static_cast<Call*>(argument));
    return nullptr;
}

bool runOnThread(Call* call)
{
    pthread_attr_t attributes;
    if (pthread_attr_init(&attributes) != 0)
        return false;
    pthread_t thread;
    const bool started = pthread_attr_setstacksize(&attributes, kStackBytes) == 0 &&
                         pthread_create(&thread, &attributes, run, call) == 0;
    pthread_attr_destroy(&attributes);
    if (started)
        pthread_join(thread, nullptr);
    return started;
}
#endif

}  // namespace

bool runOnDeepStack(const std::function<bool()>& work)
{
    Call call{&work};
    if (!runOnThread(&call))
        return work();
    if (call.thrown)
        std::rethrow_exception(call.thrown);
    return call.result;
}
#else
bool runOnDeepStack(const std::function<bool()>& work)
{
    return work();
}
#endif

}  // namespace ucr
