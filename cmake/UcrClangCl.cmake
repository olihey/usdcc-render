# Compiling single files of an MSVC build with clang-cl, whose objects MSVC's linker takes (src/CMakeLists.txt).
#
#   UCR_CPU_CLANG      whether to (ON; for x64)
#   UCR_CLANG_CL       clang-cl.exe, looked for in the Visual Studio of the build and in LLVM's own install
#   UCR_CPU_CLANG_CL   set where there is one that works with this Visual Studio

option(UCR_CPU_CLANG "Compile the CPU backend's kernels with clang-cl where there is one beside MSVC" ON)
set(UCR_CPU_CLANG_CL "")
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR NOT _x64 OR NOT UCR_CPU_CLANG)
    return()
endif()

# cl.exe is in VC/Tools/MSVC/<version>/bin/Hostx64/x64.
get_filename_component(_cl_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
find_program(UCR_CLANG_CL clang-cl
    HINTS "${_cl_dir}/../../../../../Llvm/x64/bin"
    PATHS "$ENV{ProgramW6432}/LLVM/bin" "$ENV{ProgramFiles}/LLVM/bin"
    DOC "clang-cl, for the CPU backend's kernels")
if(NOT UCR_CLANG_CL)
    message(STATUS "usdcc-render: no clang-cl: MSVC compiles the CPU backend, which then renders 1.1 to 1.4 "
                   "times as long (UCR_CLANG_CL)")
    return()
endif()

# What the file is compiled with. No multiply and add are fused, as in the rest of the build: options that
# clang-cl has no name of its own for go through /clang:.
set(_clang_options --target=x86_64-pc-windows-msvc /nologo /std:c++17 /EHsc /utf-8 /permissive- /Zc:__cplusplus
    /clang:-ffp-contract=off /clang:-fno-math-errno)
if(UCR_CPU_AVX2)
    list(APPEND _clang_options -mavx2 -mf16c)
endif()

# Visual Studio's library refuses a clang older than it knows, so try: again when either one changes.
set(_clang_pair "${UCR_CLANG_CL} ${CMAKE_CXX_COMPILER_VERSION} ${_clang_options}")
if(NOT _clang_pair STREQUAL "${_UCR_CLANG_CL_TRIED}")
    set(_try "${CMAKE_BINARY_DIR}/CMakeFiles/ucr_clang_cl")
    file(WRITE "${_try}.cpp" "#include <immintrin.h>\n#include <atomic>\n#include <memory>\n#include <mutex>\n#include <vector>\n"
                             "int tried() { return int(std::vector<int>(3).size()); }\n")
    execute_process(COMMAND "${UCR_CLANG_CL}" ${_clang_options} /c "/Fo${_try}.obj" "${_try}.cpp"
                    RESULT_VARIABLE _failed OUTPUT_VARIABLE _said ERROR_VARIABLE _said)
    set(_UCR_CLANG_CL_TRIED "${_clang_pair}" CACHE INTERNAL "")
    set(_UCR_CLANG_CL_FAILED "${_failed}" CACHE INTERNAL "")
    if(_failed)
        string(SUBSTRING "${_said}" 0 600 _said)
        message(STATUS "usdcc-render: ${UCR_CLANG_CL} does not compile here:\n${_said}")
    endif()
endif()
if(_UCR_CLANG_CL_FAILED)
    message(STATUS "usdcc-render: MSVC compiles the CPU backend, as ${UCR_CLANG_CL} cannot")
    return()
endif()
message(STATUS "usdcc-render: the CPU backend's kernels are compiled by ${UCR_CLANG_CL}")
set(UCR_CPU_CLANG_CL "${UCR_CLANG_CL}")

# Has clang-cl compile a source of an MSVC target, with the target's includes and definitions and the
# source's own definitions.
function(ucr_compile_with_clang_cl target source)
    get_filename_component(_path "${source}" ABSOLUTE)
    get_filename_component(_name "${source}" NAME_WE)
    set(_object "${CMAKE_CURRENT_BINARY_DIR}/clang/${_name}.obj")
    get_property(_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_multi)
        set(_object "${CMAKE_CURRENT_BINARY_DIR}/clang/$<CONFIG>/${_name}.obj")
    endif()
    get_source_file_property(_defines "${source}" COMPILE_DEFINITIONS)
    if(NOT _defines)
        set(_defines "")
    endif()
    set(_includes "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>")
    set(_target_defines "$<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>")
    add_custom_command(
        OUTPUT "${_object}"
        COMMAND "${UCR_CPU_CLANG_CL}" ${_clang_options}
                "$<IF:$<CONFIG:Debug>,/Od;/MDd,/O2;/MD;/DNDEBUG>" "$<$<CONFIG:Debug,RelWithDebInfo>:/Z7>"
                "$<$<BOOL:${_target_defines}>:-D$<JOIN:${_target_defines},;-D>>" "$<$<BOOL:${_defines}>:-D$<JOIN:${_defines},;-D>>"
                "$<$<BOOL:${_includes}>:-I$<JOIN:${_includes},;-I>>"
                "/clang:-MD" "/clang:-MF${_object}.d" /c "/Fo${_object}" "${_path}"
        DEPENDS "${_path}" "${UCR_CPU_CLANG_CL}"
        DEPFILE "${_object}.d"
        COMMENT "Compiling ${source} with clang-cl"
        COMMAND_EXPAND_LISTS
        VERBATIM
    )
    # The source stays in the target for IDEs, and the object is linked in its place.
    set_source_files_properties("${source}" PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(${target} PRIVATE "${_object}")
endfunction()
