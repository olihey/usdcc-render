#include "material/deep_stack.h"

#ifdef _WIN32
#include <windows.h>

#include <exception>
#endif

namespace ucr {

#ifdef _WIN32
namespace {

struct Call
{
    const std::function<bool()>* work;
    bool result = false;
    std::exception_ptr thrown;
};

DWORD WINAPI run(void* argument)
{
    Call* call = static_cast<Call*>(argument);
    try
    {
        call->result = (*call->work)();
    }
    catch (...)
    {
        call->thrown = std::current_exception();
    }
    return 0;
}

}  // namespace

bool runOnDeepStack(const std::function<bool()>& work)
{
    Call call{&work};
    // Address space only: pages are committed as the stack grows.
    const SIZE_T reserve = SIZE_T(64) << 20;
    const HANDLE thread = CreateThread(nullptr, reserve, run, &call, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (!thread)
        return work();
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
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
